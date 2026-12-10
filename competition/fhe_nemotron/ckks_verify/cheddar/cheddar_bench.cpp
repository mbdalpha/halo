// Times Cheddar's CKKS primitives on one GPU and measures its bootstrap's precision, per parameter JSON:
//
//   cheddar_bench --params a.json[,b.json...] --out primitives.json [--reps 20] [--boot-reps 10]
//
// Files resolve in $CHEDDAR_PARAM_DIR. Setup is the verifier's (heongpu/heongpu.hpp: keys, bootstrap preparation, GPU
// encoder); the timed operations call Cheddar directly. Ops other than the bootstrap run on a ciphertext at the
// bootstrap's output level, as gpu/heongpu_bench.cpp times HEonGPU's. Each time is the median of --reps synchronized
// calls. The bootstrap probe is 0.8 sin(0.37 i), real, in every slot; errors are max |decrypted - expected|.
#include <heongpu/heongpu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>

#include "core/CudaGraph.h"

using json = nlohmann::json;
using Vec = std::vector<double>;
using heongpu::Ct;
using heongpu::Pt;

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
        double t0 = now_ms();
        f();
        cudaDeviceSynchronize();
        t.push_back(now_ms() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

double free_gib()
{
    size_t f = 0, total = 0;
    cudaDeviceSynchronize();
    cudaMemGetInfo(&f, &total);
    return f / 1073741824.0;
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

double log2_prod(const std::vector<heongpu::word>& primes)
{
    double s = 0;
    for (auto p : primes)
        s += std::log2(static_cast<double>(p));
    return s;
}

json bench(const std::string& file, int reps, int boot_reps)
{
    json r;
    r["params"] = file;
    double f0 = free_gib(), t0 = now_ms();
    auto owner = std::make_unique<heongpu::detail::Backend>(heongpu::CKKSBootstrappingPreset::load(file, 0));
    heongpu::detail::Backend& b = *owner;
    cudaDeviceSynchronize();
    const auto& P = *b.param;
    r["setup_ms"] = now_ms() - t0;
    r["setup_note"] = "context, secret and basic keys, bootstrap rotation keys, EvalMod/FFT preparation, GPU encoder";
    r["device_memory_in_use_after_setup_gib"] = f0 - free_gib();
    r["evaluation_keys_after_setup"] = b.ui->GetEvkMap().size();
    const int in = b.in_level, out = b.out_level;
    r["levels"] = {{"max_level", P.max_level_},
                   {"bootstrap_input_level", in},
                   {"bootstrap_output_level", out},
                   {"usable_levels_after_bootstrap", out - in},
                   {"fresh_encryption_level", out},
                   {"stc_first", b.ctx->boot_param_.stc_first_},
                   {"cts_levels", b.ctx->boot_param_.num_cts_levels_},
                   {"stc_levels", b.ctx->boot_param_.num_stc_levels_},
                   {"evalmod_levels", b.ctx->boot_param_.GetNumEvalModLevels()}};
    const double logq = log2_prod(P.main_primes_) + log2_prod(P.ter_primes_), logp = log2_prod(P.aux_primes_);
    r["ring"] = {{"log_n", P.log_degree_},
                 {"slots", b.slots},
                 {"word_bits", 8 * sizeof(heongpu::word)},
                 {"log_scale", std::log2(P.base_scale_)},
                 {"log_scale_at_output_level", std::log2(P.GetScale(out))},
                 {"log_message_ratio", b.ctx->boot_param_.log_message_ratio_},
                 {"dnum", P.dnum_},
                 {"alpha", P.alpha_},
                 {"log_q", logq},
                 {"log_p", logp},
                 {"log_pq", logq + logp},
                 {"dense_hamming_weight", P.GetDenseHammingWeight()},
                 {"sparse_hamming_weight", P.GetSparseHammingWeight()}};
    r["encoder_check"] = {{"gpu_encoder_max_abs_error_vs_cheddar_decoder", b.encoder_max_abs_error},
                          {"gpu_decoder_max_abs_error_vs_cheddar_encoder", b.decoder_max_abs_error},
                          {"gpu_round_trip_max_abs_error_at_output_level", b.round_trip_max_abs_error},
                          {"rotation_sign", b.rot_sign}};

    Vec probe(b.slots), w(b.slots), small(b.slots);
    for (int i = 0; i < b.slots; i++)
    {
        probe[i] = 0.8 * std::sin(0.37 * i);
        w[i] = 0.5 * std::cos(0.11 * i);
        small[i] = 0.125 * probe[i];
    }
    auto c = b.encrypt(probe);
    auto c_in = b.at(c, in);

    // Bootstrap latency (input at the bootstrap's input level) and precision.
    for (int i = 0; i < 3; i++)
        (void) b.bootstrap(*c_in);
    std::shared_ptr<const Ct> boot;
    double boot_ms = median_ms(boot_reps, [&] { boot = b.bootstrap(*c_in); });
    Vec d = b.decrypt(*boot);
    json bt;
    bt["bootstrap_ms"] = boot_ms;
    bt["levels_left_after_bootstrap"] = b.level(*boot) - in;
    bt["max_abs_error_at_0.8"] = max_err(d, probe);
    bt["rms_error_at_0.8"] = rms_err(d, probe);
    bt["max_abs_error_at_0.1"] = max_err(b.decrypt(*b.bootstrap(*b.at(b.encrypt(small), in))), small);
    // The EvalMod sine: m - sine_c m^3 at message ratio r, sine_c = (2 pi / r)^2 / 6.
    const double ratio = std::ldexp(1.0, b.ctx->boot_param_.log_message_ratio_), sine_c = std::pow(2 * M_PI / ratio, 2) / 6;
    bt["sine_c"] = sine_c;
    bt["sine_error_at_0.8"] = sine_c * 0.512;
    if (b.level(*boot) - in >= 2)
    {
        auto corrected = b.add(boot, b.mul(b.mul(*boot, sine_c), b.mul(boot, boot)));
        bt["cubic_corrected_max_abs_error_at_0.8"] = max_err(b.decrypt(*corrected), probe);
    }
    // Least-squares gain m - cubic m^3 fit of the bootstrap of the probe; its residual is the noise floor that a
    // deterministic pre-compensation (the verifier's slim correction) leaves.
    {
        double a11 = 0, a12 = 0, a22 = 0, r1 = 0, r2 = 0;
        for (int i = 0; i < b.slots; i++)
        {
            const double m = probe[i], f2 = -m * m * m;
            a11 += m * m, a12 += m * f2, a22 += f2 * f2, r1 += d[i] * m, r2 += d[i] * f2;
        }
        const double det = a11 * a22 - a12 * a12, g = (r1 * a22 - r2 * a12) / det, c3 = (a11 * r2 - a12 * r1) / det;
        double resid = 0;
        for (int i = 0; i < b.slots; i++)
            resid = std::max(resid, std::abs(d[i] - (g * probe[i] - c3 * probe[i] * probe[i] * probe[i])));
        bt["fit_gain_minus_1"] = g - 1;
        bt["fit_cubic"] = c3;
        bt["fit_max_abs_residual"] = resid;
    }
    // A precise refresh: bootstrap the residual (c - boot) * 2^k a second time (k by doubling, no level).
    {
        const double raw = bt["max_abs_error_at_0.8"].get<double>();
        int k = 0;
        while (k < 20 && std::ldexp(raw, k + 1) <= 0.5)
            k++;
        auto res = b.sub(c_in, boot);
        for (int i = 0; i < k; i++)
            res = b.add(res, res);
        auto e = b.bootstrap(*res);
        auto fixed = b.add(boot, b.mul(*e, std::ldexp(1.0, -k)));
        bt["precise_refresh_log2_residual_scale"] = k;
        bt["precise_refresh_max_abs_error_at_0.8"] = max_err(b.decrypt(*fixed), probe);
    }
    // CUDA Graph replay of the same bootstrap (Cheddar's unit test pattern).
    try
    {
        Ct out_g;
        b.ctx->Copy(out_g, *boot);
        cheddar::gpu::Graph graph;
        graph.Capture([&] {
            Ct tmp;
            b.ctx->Boot(tmp, *c_in, b.ui->GetEvkMap());
            b.ctx->Copy(out_g, tmp);
        });
        graph.Launch();
        cudaDeviceSynchronize();
        bt["graph_bootstrap_ms"] = median_ms(boot_reps, [&] { graph.Launch(); });
        auto g = std::make_shared<Ct>();
        b.ctx->Copy(*g, out_g);
        bt["graph_max_abs_error_at_0.8"] = max_err(b.decrypt(*g), probe);
    }
    catch (const std::exception& e)
    {
        bt["graph_error"] = e.what();
    }
    r["bootstrap"] = bt;

    // Primitives at the output level.
    auto x = b.encrypt(probe);
    std::shared_ptr<const Ct> y;
    Pt pw = b.encode(w, out);
    json op;
    op["level"] = out;
    op["encode_gpu_ms"] = median_ms(reps, [&] { (void) b.encode(w, out); });
    {
        std::vector<cheddar::Complex> wc(w.begin(), w.end());
        op["encode_cheddar_host_ms"] = median_ms(3, [&] {
            Pt h;
            b.ctx->encoder_.Encode(h, out, P.GetScale(out), wc);
        });
    }
    op["ptmul_ms"] = median_ms(reps, [&] {
        Ct t;
        b.ctx->Mult(t, *x, pw);
    });
    op["ptmul_rescale_ms"] = median_ms(reps, [&] { y = b.mul(*x, pw); });
    op["ptmul_rescale_max_abs_error"] = [&] {
        Vec want(b.slots);
        for (int i = 0; i < b.slots; i++)
            want[i] = probe[i] * w[i];
        return max_err(b.decrypt(*y), want);
    }();
    op["encode_ptmul_rescale_ms"] = median_ms(reps, [&] { y = b.mul(*x, b.encode(w, out)); });
    op["constmul_rescale_ms"] = median_ms(reps, [&] { y = b.mul(*x, 0.37); });
    op["ctmul_relin_rescale_ms"] = median_ms(reps, [&] { y = b.mul(x, x); });
    op["ctmul_max_abs_error"] = [&] {
        Vec want(b.slots);
        for (int i = 0; i < b.slots; i++)
            want[i] = probe[i] * probe[i];
        return max_err(b.decrypt(*y), want);
    }();
    (void) b.rotate(*x, 1);
    op["rotate_ms"] = median_ms(reps, [&] { y = b.rotate(*x, 1); });
    op["rotate_max_abs_error"] = [&] {
        Vec want(b.slots);
        for (int i = 0; i < b.slots; i++)
            want[i] = probe[(i + 1) % b.slots];
        return max_err(b.decrypt(*y), want);
    }();
    op["add_ms"] = median_ms(reps, [&] { y = b.add(x, x); });
    op["fresh_encryption_max_abs_error"] = max_err(b.decrypt(*x), probe);
    // The same ops nearer the bottom of the chain, where most of a block's matvecs run.
    {
        const int low = in + 3;
        auto xl = b.at(x, low);
        Pt pl = b.encode(w, low);
        (void) b.rotate(*xl, 1);
        op["low_level"] = {{"level", low},
                           {"ptmul_rescale_ms", median_ms(reps, [&] { y = b.mul(*xl, pl); })},
                           {"ctmul_relin_rescale_ms", median_ms(reps, [&] { y = b.mul(xl, xl); })},
                           {"rotate_ms", median_ms(reps, [&] { y = b.rotate(*xl, 1); })}};
    }
    // A 32-step matvec's baby steps (left rotations by 1..31), one by one and hoisted (one ModUp), at both levels.
    {
        std::vector<int> ks;
        for (int k = 1; k < 32; k++)
        {
            ks.push_back(k);
            b.prepare_key(b.distance(k));
        }
        json h = json::array();
        for (int lvl : {out, in + 3})
        {
            auto xl = b.at(x, lvl);
            std::vector<std::shared_ptr<const Ct>> rs;
            const double single = median_ms(reps, [&] {
                for (int k : ks)
                    y = b.rotate(*xl, k);
            });
            const double hoisted = median_ms(reps, [&] { rs = b.rotate_hoisted(*xl, ks); });
            h.push_back({{"level", lvl}, {"rotations", ks.size()}, {"one_by_one_ms", single}, {"hoisted_ms", hoisted},
                         {"speedup", single / hoisted}});
        }
        op["baby_steps_31"] = h;
        op["hoist_check_word_mismatches"] = b.hoist_check_word_mismatches;
    }
    // Key sizes from their buffers (Cheddar's binning pool keeps freed blocks, so device free memory does not track
    // them): one rotation key made at the output level, and every key the bootstrap and the multiplication need.
    auto key_bytes = [](const cheddar::EvaluationKey<heongpu::word>& k) {
        double s = 0;
        for (const auto& v : k.bx_)
            s += v.size() * sizeof(heongpu::word);
        for (const auto& v : k.ax_)
            s += v.size() * sizeof(heongpu::word);
        return s;
    };
    op["rotation_key_mib_at_output_level"] = key_bytes(b.ui->GetRotationKey(1)) / 1048576.0;
    {
        double all = 0;
        for (const auto& [idx, k] : b.ui->GetEvkMap())
            all += key_bytes(k);
        r["evaluation_keys_gib"] = all / 1073741824.0;
        r["evaluation_keys_count"] = b.ui->GetEvkMap().size();
    }
    r["primitives"] = op;
    r["device_memory_in_use_gib_end"] = f0 - free_gib();
    r["device_memory_note"] = "cudaMemGetInfo delta: keys plus RMM binning-pool chunks Cheddar preallocates and keeps";
    return r;
}

} // namespace

int main(int argc, char* argv[])
{
    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2)
        args[argv[i]] = argv[i + 1];
    // Bootstraps here are Cheddar's Boot; the CUDA Graph replay is timed on its own below.
    setenv("CHEDDAR_BOOT_GRAPH", "0", 1);
    const int reps = args.count("--reps") ? std::stoi(args["--reps"]) : 20;
    const int boot_reps = args.count("--boot-reps") ? std::stoi(args["--boot-reps"]) : 10;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    json report = {{"gpu", prop.name}, {"library", "Cheddar"}, {"reps", reps}, {"boot_reps", boot_reps}, {"presets", json::array()}};
    std::stringstream ss(args.at("--params"));
    std::string file;
    while (std::getline(ss, file, ','))
    {
        std::cerr << "[bench] " << file << std::endl;
        try
        {
            report["presets"].push_back(bench(file, reps, boot_reps));
        }
        catch (const std::exception& e)
        {
            report["presets"].push_back({{"params", file}, {"error", e.what()}});
        }
        std::cerr << report["presets"].back().dump(2) << std::endl;
    }
    std::ofstream(args.at("--out")) << report.dump(2) << std::endl;
    return 0;
}
