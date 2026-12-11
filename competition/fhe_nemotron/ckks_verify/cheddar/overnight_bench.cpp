// Times the pieces the overnight levers change, on one GPU, with the verifier's session setup:
//
//   overnight_bench --params bootparam_40_l18_stc_first_h192.json --out bench.json [--reps 10]
//
// - bootstrap: Boot and BootReal (cheddar/patches/overnight.patch), eagerly and as a CUDA Graph, their errors on a real
//   probe, and Boot's stages (StC, scale-up, ModUpToMax, CtS, the conjugate add, one EvalMod) one by one;
// - sparse bootstrap: Boot and BootReal of an n-periodic probe as an n-slot ciphertext, n = 4096, 8192, 16384;
// - CoeffToSlot: each phase's shape and time (bench_cts);
// - encoding: a giant step's diagonals (32 and 64 at two levels) through the JIT path's pieces: scatter, the FFT one
//   message at a time or as one batched plan, residues, and Cheddar's NTT one polynomial at a time or as one NTTBatch;
//   the batched words against the one-at-a-time words, and PAccum of the batch with as many ciphertexts.
// Every time is the median of --reps synchronized calls (CUDA events for the encode pieces).
#include <heongpu/heongpu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>

#include "core/CudaGraph.h"

using json = nlohmann::json;
using Vec = std::vector<double>;
using heongpu::Ct;
using heongpu::word;

namespace
{

double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

double median_ms(int reps, const std::function<void()>& f)
{
    std::vector<double> t;
    for (int i = 0; i < reps; i++)
    {
        cudaDeviceSynchronize();
        const double t0 = now_ms();
        f();
        cudaDeviceSynchronize();
        t.push_back(now_ms() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// event_ms: the median device time of f's work on the session stream.
double event_ms(int reps, const std::function<void()>& f)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> t;
    for (int i = 0; i < reps; i++)
    {
        cudaDeviceSynchronize();
        cudaEventRecord(a, cheddar::gpu::stream());
        f();
        cudaEventRecord(b, cheddar::gpu::stream());
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        t.push_back(ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// enqueue_ms: the median host time to issue f's work (the device is idle when each call starts).
double enqueue_ms(int reps, const std::function<void()>& f)
{
    std::vector<double> t;
    for (int i = 0; i < reps; i++)
    {
        cudaDeviceSynchronize();
        const double t0 = now_ms();
        f();
        t.push_back(now_ms() - t0);
    }
    cudaDeviceSynchronize();
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

double max_err(const Vec& got, const Vec& want)
{
    double e = 0;
    for (size_t i = 0; i < want.size(); i++)
        e = std::max(e, std::abs(got[i] - want[i]));
    return e;
}

double rms_err(const Vec& got, const Vec& want)
{
    double s = 0;
    for (size_t i = 0; i < want.size(); i++)
        s += (got[i] - want[i]) * (got[i] - want[i]);
    return std::sqrt(s / want.size());
}

using BootFn = std::function<void(Ct&, const Ct&)>;

json time_boot(heongpu::detail::Backend& b, const std::shared_ptr<const Ct>& c_in, const Vec& want, int reps,
               const BootFn& boot)
{
    json r;
    Ct out;
    for (int i = 0; i < 2; i++)
        boot(out, *c_in);
    r["ms"] = median_ms(reps, [&] { boot(out, *c_in); });
    const Vec d = b.decrypt(out);
    r["max_abs_error"] = max_err(d, want);
    r["rms_error"] = rms_err(d, want);
    try
    {
        Ct g_out;
        b.ctx->Copy(g_out, out);
        cheddar::gpu::Graph graph;
        graph.Capture([&] {
            Ct tmp;
            boot(tmp, *c_in);
            b.ctx->Copy(g_out, tmp);
        });
        graph.Launch();
        cudaDeviceSynchronize();
        r["graph_ms"] = median_ms(reps, [&] { graph.Launch(); });
        r["graph_max_abs_error"] = max_err(b.decrypt(g_out), want);
    }
    catch (const std::exception& e)
    {
        r["graph_error"] = e.what();
    }
    return r;
}

json bench_boot(heongpu::detail::Backend& b, int reps)
{
    json r;
    auto& ctx = *b.ctx;
    const auto& evk = b.ui->GetEvkMap();
    const int in = b.in_level;
    Vec probe(b.slots);
    for (int i = 0; i < b.slots; i++)
        probe[i] = 0.8 * std::sin(0.37 * i);
    auto c_in = b.at(b.encrypt(probe), in);

    r["boot"] = time_boot(b, c_in, probe, reps, [&](Ct& o, const Ct& c) { ctx.Boot(o, c, evk); });
    r["boot_real"] = time_boot(b, c_in, probe, reps, [&](Ct& o, const Ct& c) { ctx.BootReal(o, c, evk); });
    {
        Ct x, y;
        ctx.Boot(x, *c_in, evk);
        ctx.BootReal(y, *c_in, evk);
        r["boot_real_vs_boot_max_abs_difference"] = max_err(b.decrypt(y), b.decrypt(x));
    }

    // Boot's stages for a full-slot StC-first bootstrap, each on the previous stage's output.
    json st;
    const int n = b.slots;
    Ct s_stc, s_up, s_mod, s_cts, s_conj, s_em;
    st["stc_ms"] = median_ms(reps, [&] { ctx.SlotToCoeff(s_stc, n, *c_in, evk, false); });
    st["scaleup_ms"] = median_ms(reps, [&] { ctx.MultUnsafe(s_up, s_stc, ctx.ScaleUpConst(), -1); });
    st["modup_to_max_ms"] = median_ms(reps, [&] { ctx.ModUpToMax(s_mod, s_up, evk); });
    st["cts_ms"] = median_ms(reps, [&] { ctx.CoeffToSlot(s_cts, n, s_mod, evk, false); });
    s_cts.SetScale(ctx.EvalModStartScale());
    st["conj_add_ms"] = median_ms(reps, [&] { ctx.HConjAdd(s_conj, s_cts, s_cts, evk.GetConjugationKey()); });
    st["evalmod_ms"] = median_ms(reps, [&] { ctx.EvaluateMod(s_em, s_conj, evk.GetMultiplicationKey()); });
    st["levels"] = {{"input", in},
                    {"after_stc", b.level(s_stc)},
                    {"after_modup", b.level(s_mod)},
                    {"after_cts", b.level(s_cts)},
                    {"after_evalmod", b.level(s_em)}};
    r["stages_full_slots"] = st;

    // Sparse slots: an n-periodic probe bootstrapped as an n-slot ciphertext.
    json sp = json::array();
    for (int ns : {4096, 8192, 16384})
    {
        json e;
        e["slots"] = ns;
        try
        {
            const double t0 = now_ms();
            ctx.PrepareEvalSpecialFFT(ns);
            cheddar::EvkRequest req;
            ctx.AddRequiredRotations(req, ns);
            b.ui->PrepareRotationKey(req);
            cudaDeviceSynchronize();
            e["prepare_ms"] = now_ms() - t0;
            Vec per(b.slots);
            for (int i = 0; i < b.slots; i++)
                per[i] = 0.8 * std::sin(0.37 * (i % ns));
            auto c = std::make_shared<Ct>();
            ctx.Copy(*c, *b.at(b.encrypt(per), in));
            c->SetNumSlots(ns);
            e["boot"] = time_boot(b, c, per, reps, [&](Ct& o, const Ct& x) { ctx.Boot(o, x, evk); });
            e["boot_real"] = time_boot(b, c, per, reps, [&](Ct& o, const Ct& x) { ctx.BootReal(o, x, evk); });
            Ct s1, s2;
            e["stc_ms"] = median_ms(reps, [&] { ctx.SlotToCoeff(s1, ns, *c, evk, false); });
            ctx.MultUnsafe(s2, s1, ctx.ScaleUpConst(), -1);
            ctx.ModUpToMax(s1, s2, evk);
            s1.SetNumSlots(b.slots);
            e["trace_ms"] = median_ms(reps, [&] { ctx.Trace(s2, ns, b.slots / ns, s1, evk); });
            s2.SetNumSlots(ns);
            e["cts_ms"] = median_ms(reps, [&] { ctx.CoeffToSlot(s1, ns, s2, evk, false); });
        }
        catch (const std::exception& ex)
        {
            e["error"] = ex.what();
        }
        std::cerr << "[sparse] " << e.dump() << std::endl;
        sp.push_back(e);
    }
    r["sparse"] = sp;
    return r;
}

// bench_overlap: ten real bootstraps (graph) on the session stream, ten 64-diagonal batched encodes at level lvl on a
// second (non-blocking) stream, and both issued together: whether encoding can hide behind bootstrapping on one GPU.
json bench_overlap(heongpu::detail::Backend& b, int lvl, int reps)
{
    json r;
    const int slots = b.slots, N = b.param->degree_, count = 64;
    const std::vector<word>& primes = b.level_primes.at(lvl);
    const cheddar::NPInfo np = b.param->LevelToNP(lvl);
    const int L = static_cast<int>(primes.size());
    double* values = nullptr;
    word* words = nullptr;
    cudaMalloc(&values, static_cast<size_t>(count) * slots * sizeof(double));
    cudaMemset(values, 0, static_cast<size_t>(count) * slots * sizeof(double));
    cudaMalloc(&words, static_cast<size_t>(count) * L * N * sizeof(word));
    cudaStream_t side;
    cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
    const cudaStream_t main = cheddar::gpu::stream();
    Vec probe(slots);
    for (int i = 0; i < slots; i++)
        probe[i] = 0.5 * std::sin(0.37 * i);
    auto c_in = b.at(b.encrypt(probe), b.in_level);
    Ct g_out;
    b.ctx->BootReal(g_out, *c_in, b.ui->GetEvkMap());
    cheddar::gpu::Graph graph;
    graph.Capture([&] {
        Ct tmp;
        b.ctx->BootReal(tmp, *c_in, b.ui->GetEvkMap());
        b.ctx->Copy(g_out, tmp);
    });
    graph.Launch();
    auto encode = [&] {
        b.enc->coefficients_batch(values, count, b.param->GetScale(lvl), primes, words, side, true);
        cheddar::gpu::detail::SetStream(side);
        b.ctx->ntt_handler_.NTTBatch(words, np, count, true);
        cheddar::gpu::detail::SetStream(main);
    };
    r["level"] = lvl;
    r["boots_ms"] = median_ms(reps, [&] {
        for (int i = 0; i < 10; i++)
            graph.Launch(main);
    });
    r["encodes_ms"] = median_ms(reps, [&] {
        for (int i = 0; i < 10; i++)
            encode();
    });
    r["both_ms"] = median_ms(reps, [&] {
        for (int i = 0; i < 10; i++)
        {
            graph.Launch(main);
            encode();
        }
    });
    cudaStreamDestroy(side);
    cudaFree(values);
    cudaFree(words);
    std::cerr << "[overlap] " << r.dump() << std::endl;
    return r;
}

// bench_cts: each CoeffToSlot phase of a full-slot bootstrap on its own (Hoist::Evaluate): its level, giant and baby
// steps, whether Cheddar fuses its BSGS, and its time. Whether splitting CtS over GPUs could pay: a device would take
// some giant steps but still form every baby step.
json bench_cts(heongpu::detail::Backend& b, int reps)
{
    json out = json::array();
    auto& ctx = *b.ctx;
    const auto& evk = b.ui->GetEvkMap();
    const int n = b.slots;
    Vec probe(n);
    for (int i = 0; i < n; i++)
        probe[i] = 0.8 * std::sin(0.37 * i);
    auto c_in = b.at(b.encrypt(probe), b.in_level);
    Ct s_stc, s_up, x;
    ctx.SlotToCoeff(s_stc, n, *c_in, evk, false);
    ctx.MultUnsafe(s_up, s_stc, ctx.ScaleUpConst(), -1);
    ctx.ModUpToMax(x, s_up, evk);
    const auto& phases = ctx.SpecialFFT(n).CtSPhases();
    auto cctx = ctx.GetContext();
    for (size_t i = 0; i < phases.size(); i++)
    {
        const auto& h = phases[i].Hoist();
        json r;
        r["phase"] = i;
        r["level"] = b.level(x);
        r["giant_steps"] = h.NumGiantSteps();
        r["bs"] = phases[i].GetBS();
        r["gs"] = phases[i].GetGS();
        r["fused"] = h.CanFuse(*b.param, x.GetNP());
        Ct whole;
        r["whole_ms"] = median_ms(reps, [&] { h.Evaluate(cctx, whole, x, evk, false); });
        std::cerr << "[cts] " << r.dump() << std::endl;
        out.push_back(r);
        x = std::move(whole);
    }
    return out;
}

json bench_encode(heongpu::detail::Backend& b, int reps)
{
    json out = json::array();
    const int slots = b.slots, N = b.param->degree_;
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(-0.05, 0.05);
    for (int lvl : {b.in_level + 8, b.in_level + 3})
        for (int count : {32, 64})
        {
            json r;
            r["level"] = lvl;
            r["count"] = count;
            const std::vector<word>& primes = b.level_primes.at(lvl);
            const cheddar::NPInfo np = b.param->LevelToNP(lvl);
            const int L = static_cast<int>(primes.size());
            r["limbs"] = L;
            std::vector<double> host(static_cast<size_t>(count) * slots);
            for (double& v : host)
                v = u(rng);
            double* values = nullptr;
            word *loop_words = nullptr, *batch_words = nullptr;
            const size_t words = static_cast<size_t>(count) * L * N;
            cudaMalloc(&values, host.size() * sizeof(double));
            cudaMalloc(&loop_words, words * sizeof(word));
            cudaMalloc(&batch_words, words * sizeof(word));
            cudaMemcpy(values, host.data(), host.size() * sizeof(double), cudaMemcpyHostToDevice);
            const double scale = b.param->GetScale(lvl);
            cudaStream_t st = cheddar::gpu::stream();
            auto ntt_loop = [&](word* w) {
                for (int k = 0; k < count; k++)
                {
                    cheddar::DvView<word> v(w + static_cast<size_t>(k) * L * N, L * N);
                    b.ctx->ntt_handler_.NTT(v, np, cheddar::DvConstView<word>(v), true);
                }
            };
            // The JIT path as it was: single-message FFTs, then one NTT per diagonal.
            r["loop_total_ms"] = event_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, loop_words, st, false);
                ntt_loop(loop_words);
            });
            r["loop_host_enqueue_ms"] = enqueue_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, loop_words, st, false);
                ntt_loop(loop_words);
            });
            r["coeffs_loop_fft_ms"] = event_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, loop_words, st, false);
            });
            r["coeffs_batched_fft_ms"] = event_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, batch_words, st, true);
            });
            // The 64-bit integer residues against the exact double path (the default), same batched FFT.
            b.enc->set_double_residues(false);
            r["coeffs_batched_int_residues_ms"] = event_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, loop_words, st, true);
            });
            b.enc->set_double_residues(true);
            b.enc->coefficients_batch(values, count, scale, primes, batch_words, st, true);
            {
                std::vector<word> a(words), c(words);
                cudaDeviceSynchronize();
                cudaMemcpy(a.data(), loop_words, words * sizeof(word), cudaMemcpyDeviceToHost);
                cudaMemcpy(c.data(), batch_words, words * sizeof(word), cudaMemcpyDeviceToHost);
                long mism = 0;
                for (size_t i = 0; i < words; i++)
                    mism += a[i] != c[i];
                r["double_residue_word_mismatches"] = mism;
            }
            // Words of the batched FFT against the single-message FFTs (before the NTT).
            {
                std::vector<word> a(words), c(words);
                cudaDeviceSynchronize();
                cudaMemcpy(a.data(), loop_words, words * sizeof(word), cudaMemcpyDeviceToHost);
                cudaMemcpy(c.data(), batch_words, words * sizeof(word), cudaMemcpyDeviceToHost);
                long mism = 0;
                for (size_t i = 0; i < words; i++)
                    mism += a[i] != c[i];
                r["batched_fft_word_mismatches"] = mism;
                r["words_compared"] = static_cast<long>(words);
            }
            r["ntt_loop_ms"] = event_ms(reps, [&] { ntt_loop(loop_words); });
            r["ntt_batch_ms"] = event_ms(reps, [&] { b.ctx->ntt_handler_.NTTBatch(batch_words, np, count, true); });
            // NTTBatch against the per-diagonal NTT on the same input words.
            {
                b.enc->coefficients_batch(values, count, scale, primes, loop_words, st, false);
                cudaMemcpyAsync(batch_words, loop_words, words * sizeof(word), cudaMemcpyDeviceToDevice, st);
                ntt_loop(loop_words);
                b.ctx->ntt_handler_.NTTBatch(batch_words, np, count, true);
                std::vector<word> a(words), c(words);
                cudaDeviceSynchronize();
                cudaMemcpy(a.data(), loop_words, words * sizeof(word), cudaMemcpyDeviceToHost);
                cudaMemcpy(c.data(), batch_words, words * sizeof(word), cudaMemcpyDeviceToHost);
                long mism = 0;
                for (size_t i = 0; i < words; i++)
                    mism += a[i] != c[i];
                r["ntt_batch_word_mismatches"] = mism;
            }
            r["batched_total_ms"] = event_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, batch_words, st, true);
                b.ctx->ntt_handler_.NTTBatch(batch_words, np, count, true);
            });
            r["batched_host_enqueue_ms"] = enqueue_ms(reps, [&] {
                b.enc->coefficients_batch(values, count, scale, primes, batch_words, st, true);
                b.ctx->ntt_handler_.NTTBatch(batch_words, np, count, true);
            });
            // PAccum of the batch with `count` ciphertexts at this level (the giant step's multiply-and-sum).
            {
                Vec probe(slots, 0.25);
                auto c = b.at(b.encrypt(probe), lvl);
                std::vector<std::vector<cheddar::DvConstView<word>>> cts(count, c->ConstViewVector());
                std::vector<cheddar::DvConstView<word>> pts;
                for (int k = 0; k < count; k++)
                    pts.emplace_back(batch_words + static_cast<size_t>(k) * L * N, L * N);
                Ct acc(c->GetNP());
                auto dst = acc.ViewVector();
                r["paccum_ms"] = event_ms(reps, [&] { b.ctx->elem_handler_.PAccum(dst, c->GetNP(), cts, pts); });
            }
            r["loop_us_per_diagonal"] = 1000.0 * r["loop_total_ms"].get<double>() / count;
            r["batched_us_per_diagonal"] = 1000.0 * r["batched_total_ms"].get<double>() / count;
            cudaFree(values);
            cudaFree(loop_words);
            cudaFree(batch_words);
            std::cerr << "[encode] " << r.dump() << std::endl;
            out.push_back(r);
        }
    return out;
}

} // namespace

int main(int argc, char* argv[])
{
    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2)
        args[argv[i]] = argv[i + 1];
    setenv("CHEDDAR_BOOT_GRAPH", "0", 1);
    const int reps = args.count("--reps") ? std::stoi(args["--reps"]) : 10;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    json report = {{"gpu", prop.name}, {"reps", reps}, {"params", args.at("--params")}};
    const double t0 = now_ms();
    auto owner = std::make_unique<heongpu::detail::Backend>(heongpu::CKKSBootstrappingPreset::load(args.at("--params"), 0));
    report["setup_ms"] = now_ms() - t0;
    auto& b = *owner;
    report["levels"] = {{"bootstrap_input", b.in_level}, {"bootstrap_output", b.out_level}};
    const std::string only = args.count("--only") ? args["--only"] : "";
    for (const std::string part : {"cts", "encode", "overlap", "boot"})
    {
        if (!only.empty() && only.find(part) == std::string::npos)
            continue;
        try
        {
            report[part] = part == "encode"      ? bench_encode(b, reps)
                           : part == "overlap"   ? bench_overlap(b, b.in_level + 8, reps)
                           : part == "cts"       ? bench_cts(b, reps)
                                                 : bench_boot(b, reps);
        }
        catch (const std::exception& e)
        {
            report[part] = {{"error", e.what()}};
        }
        std::cerr << "[" << part << "] " << report[part].dump(2) << std::endl;
        std::ofstream(args.at("--out")) << report.dump(2) << std::endl;
    }
    return 0;
}
