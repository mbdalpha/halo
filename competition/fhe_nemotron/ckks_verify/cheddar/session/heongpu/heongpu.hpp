// The slice of HEonGPU's session API that ws5_gpu_verify uses, implemented on Cheddar (github.com/scale-snu/cheddar-fhe,
// MIT), so the verifier's Nemotron circuits run unchanged on Cheddar's CUDA CKKS. It takes the place of
// <heongpu/heongpu.hpp> through the include path, as gpu/plaintext does for the CPU stand-in (cheddar/CMakeLists.txt).
//
// Levels. A ciphertext at Cheddar level l has levels_left = l - in and depth = out - l, where in and out are the
// bootstrap's input and output levels. StC-first ("slim") bootstrapping takes its input at in = num_stc_levels, so the
// levels SlotToCoeff needs stay hidden, as in HEonGPU's slim preset. Every product rescales once. Cheddar keeps one
// exact scale per level (rational rescaling), so operands at different levels meet at the lower one through
// LevelDown, and every plaintext and constant is encoded at its ciphertext's level and scale.
//
// Plaintexts are encoded on the GPU (gpu_encode.cu, cuFFT). Cheddar's own encoder converts every coefficient through
// GMP on the host, about 1e3 times slower, and the verifier encodes masks and Chebyshev coefficients online.
// Rotation keys are generated on first use, at the output level. Key generation and encryption are Cheddar's test-only
// UserInterface; the verifier measures the server side.
//
// Hoisted rotations. Cheddar's HRot is MultKey (ModUp of the ciphertext's a part, a product with the key, ModDown)
// then Permute. The ModUp depends only on the ciphertext, so rotate_hoisted runs it once for all of a matvec's baby
// steps, through Cheddar's public ModSwitchHandler and Context calls in HRot's own order; each result equals HRot's
// word for word (checked at setup). CHEDDAR_HOIST=0 rotates each baby step on its own instead.
//
// Several GPUs. Cheddar binds one device to each CPU thread, so a peer session is built on its own thread, after that
// thread selects its device. It holds the primary session's secret (UserInterface's secret-import constructor, from
// cheddar/patches/multi_device.patch) and its own evaluation keys, so a ciphertext copied between the two devices
// (adopt) decrypts and evaluates on either. Cheddar allocates from RMM's stream-ordered pool, which other devices may
// read only once the pool grants them access (share_pool); peer access between contexts does not cover it.
#pragma once

// The session's Operators add a plaintext (add_plain); HEonGPU's own session API does not.
#define WS5_SESSION_ADD_PLAIN 1
// The session's Encoder also encodes into Cheddar's stream-ordered pool (encode_transient), for plaintexts a decode
// step drops: an exact allocation's cudaFree synchronizes the device.
#define WS5_SESSION_TRANSIENT_ENCODE 1

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <rmm/mr/device/binning_memory_resource.hpp>
#include <rmm/mr/device/cuda_async_memory_resource.hpp>
#include <rmm/mr/device/cuda_memory_resource.hpp>
#include <rmm/mr/device/per_device_resource.hpp>

#include "UserInterface.h"
#include "core/CudaGraph.h"
#include "core/Execution.h"
#include "extension/BootContext.h"
#include "gpu_encode.hpp"
#include "json.hpp"

#define WS5_LIBRARY "Cheddar"
#define WS5_BACKEND_DETAILS(session, preset) heongpu::backend_details(session, preset)

namespace heongpu
{

using detail::word;

enum class Scheme
{
    CKKS
};

namespace detail
{

inline std::string env_or(const char* name, const char* fallback)
{
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

} // namespace detail

// A preset names a Cheddar parameter JSON in $CHEDDAR_PARAM_DIR, $CHEDDAR_PARAMS when set: regular is Cheddar's
// CtS-first bootparam_40, slim an StC-first file (by default cheddar/params/bootparam_40_l18_stc_first.json: scale
// 2^40, message ratio 2^10, 15 usable levels). The usable level count is the file's; the requested one is only recorded.
struct CKKSBootstrappingPreset
{
    std::string file;
    nlohmann::json param;
    int poly_modulus_degree = 0, secret_key_hamming_weight = 0, sparse_secret_key_hamming_weight = 0;
    double scale = 0;
    int requested_usable = 0;
    bool is_slim = false;
    struct
    {
        struct
        {
            double message_ratio_ = 0;
        } eval_mod_config_;
    } config;

    static CKKSBootstrappingPreset load(const std::string& name, int usable)
    {
        CKKSBootstrappingPreset p;
        p.file = detail::env_or("CHEDDAR_PARAM_DIR", "/cheddar-params") + "/" + name;
        std::ifstream f(p.file);
        if (!f)
            throw std::runtime_error("cannot read Cheddar parameters " + p.file);
        f >> p.param;
        p.poly_modulus_degree = 1 << p.param.at("log_degree").get<int>();
        p.secret_key_hamming_weight = p.param.value("dense_hamming_weight", 0);
        p.sparse_secret_key_hamming_weight = p.param.value("sparse_hamming_weight", 0);
        p.scale = std::ldexp(1.0, p.param.at("log_default_scale").get<int>());
        p.requested_usable = usable;
        p.is_slim = p.param.value("stc_first", false);
        p.config.eval_mod_config_.message_ratio_ = std::ldexp(1.0, p.param.value("log_message_ratio", 5));
        return p;
    }

    static CKKSBootstrappingPreset named(const char* fallback, int usable, bool slim)
    {
        CKKSBootstrappingPreset p = load(detail::env_or("CHEDDAR_PARAMS", fallback), usable);
        if (p.is_slim != slim)
            throw std::runtime_error(p.file + (slim ? " is not StC-first; the slim preset needs it"
                                                    : " is StC-first; use the slim preset"));
        return p;
    }

    static CKKSBootstrappingPreset regular(int usable) { return named("bootparam_40.json", usable, false); }
    static CKKSBootstrappingPreset slim(int usable) { return named("bootparam_40_l18_stc_first.json", usable, true); }
};

struct BootstrappingLevels
{
    int usable, input_level, output_level;
    int usable_levels() const { return usable; }
};

// The verifier sizes its diagonal budget from cudaMemGetInfo plus the pool's free memory. Cheddar's RMM binning pool
// keeps freed blocks, which cudaMemGetInfo counts as used; the diagonals bypass it (Backend::exact), so the budget sees
// their memory come back after each run, and the pool reports nothing here.
struct MemoryPool
{
    static MemoryPool& instance()
    {
        static MemoryPool pool;
        return pool;
    }
    std::size_t get_current_device_pool_memory_usage() const { return 0; }
    std::size_t get_free_device_pool_memory() const { return 0; }
};

using Ct = cheddar::Ciphertext<word>;
using Pt = cheddar::Plaintext<word>;

// Raw is the ciphertext the operator API passes around. Ciphertexts are immutable once made, so copies share one.
// A plaintext product from multiply_plain is left unrescaled (pending), as HEonGPU's is: a matvec adds a giant step's
// products at the doubled scale and rescales their sum once. Any other operation rescales a pending operand first.
struct Raw
{
    std::shared_ptr<const Ct> ct;
    bool pending = false;
    bool rescale_required() const { return pending; }
};

template <Scheme> struct Plaintext
{
    Pt pt;
    int level = 0;
    // In 64-bit words, as the verifier's memory budget counts them.
    std::size_t size() const { return pt.mx_.size() * sizeof(word) / sizeof(std::uint64_t); }
};

namespace detail
{

// Backend owns Cheddar's context, keys and encoder and implements every operation.
struct Backend
{
    using Const = cheddar::Constant<word>;

    std::unique_ptr<cheddar::Parameter<word>> param;
    std::shared_ptr<cheddar::BootContext<word>> ctx;
    std::unique_ptr<cheddar::UserInterface<word>> ui;
    std::unique_ptr<GpuEncoder> enc;
    int slots = 0, in_level = 0, out_level = 0;
    // The device this backend's context lives on (the constructing thread's), and the stream-ordered pool behind its
    // allocations (Cheddar's MemoryPool bins over an RMM cuda_async_memory_resource).
    int device = 0;
    cudaMemPool_t pool = nullptr;
    // Cheddar's HRot(k) as a left rotation by rot_sign * k (probed at setup).
    int rot_sign = 1;
    std::set<int> rot_keys;
    // Each level's primes, in Cheddar's order for that level.
    std::vector<std::vector<word>> level_primes;
    // Bootstraps replay one CUDA Graph capture of Boot, from g_in into g_out (Cheddar's Graph routes the capture's
    // allocations to graph-owned memory), unless CHEDDAR_BOOT_GRAPH=0 or the setup check finds it differs. The graph
    // holds the bootstrap keys' buffers, so a regenerated key forces a new capture.
    mutable cheddar::gpu::Graph graph;
    mutable Ct g_in, g_out;
    mutable bool graph_ready = false;
    bool use_graph = true;
    double graph_check_max_abs_diff = -1;
    bool use_hoist = true;
    long hoist_check_word_mismatches = -1;
    // Every message the verifier encrypts is real, so a bootstrap runs BootReal (cheddar/patches/overnight.patch): the
    // imaginary part's EvalMod is skipped (CHEDDAR_REAL_BOOT=0 runs Cheddar's Boot). check_real_boot compares the two
    // on a real probe at setup and keeps Boot if BootReal's error is not within noise of Boot's.
    bool real_boot = true;
    double real_boot_max_abs_error = -1, full_boot_max_abs_error = -1;
    // Pre-encoded weight diagonals are allocated at their exact size with cudaMalloc, outside Cheddar's binning pool,
    // which rounds each block up to a size class and never returns it: the verifier sizes each run's diagonal budget
    // from free device memory, so the pool shrank it run by run (26.8, 22.2, 17.7 GiB over the three blocks).
    mutable rmm::mr::cuda_memory_resource exact;

    // primary: a backend on another device whose secret this one takes (a peer); null samples a new secret.
    // phase prints a setup step of this device's backend to stderr with its seconds since construction began.
    void phase(const char* what, double t0) const
    {
        std::fprintf(stderr, "[setup] device %d backend: %s (%.1f s)\n", device,
                     what, (std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0));
        std::fflush(stderr);
    }

    explicit Backend(const CKKSBootstrappingPreset& preset, const Backend* primary = nullptr)
    {
        cudaGetDevice(&device);
        const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const nlohmann::json& j = preset.param;
        auto words = [&](const char* key) {
            std::vector<word> out;
            if (j.contains(key))
                for (const auto& v : j.at(key))
                    out.push_back(v.get<word>());
            return out;
        };
        std::vector<std::pair<int, int>> levels;
        for (const auto& pair : j.at("level_config"))
            levels.emplace_back(pair.at(0).get<int>(), pair.at(1).get<int>());
        std::pair<int, int> extra{0, 0};
        if (j.contains("additional_base"))
            extra = {j["additional_base"].at(0).get<int>(), j["additional_base"].at(1).get<int>()};
        param = std::make_unique<cheddar::Parameter<word>>(
            j.at("log_degree").get<int>(), preset.scale, j.at("default_encryption_level").get<int>(), levels,
            words("main_primes"), words("auxiliary_primes"), words("terminal_primes"), extra);
        if (j.contains("dense_hamming_weight"))
            param->SetDenseHammingWeight(j["dense_hamming_weight"].get<int>());
        if (j.contains("sparse_hamming_weight"))
            param->SetSparseHammingWeight(j["sparse_hamming_weight"].get<int>());
        if (!j.value("boot", false))
            throw std::runtime_error(preset.file + " has no bootstrapping parameters");
        std::vector<double> coefficients = j.at("mod_coefficients").get<std::vector<double>>();
        cheddar::BootParameter bp(param->max_level_, j.at("num_cts_levels").get<int>(),
                                  j.at("num_stc_levels").get<int>(), std::move(coefficients),
                                  j.value("log_message_ratio", 5), j.value("num_double_angle", 3),
                                  j.value("initial_K", 2), j.value("stc_first", false));
        ctx = cheddar::BootContext<word>::Create(*param, bp);
        using Bins = rmm::mr::binning_memory_resource<rmm::mr::cuda_async_memory_resource>;
        if (auto* bins = dynamic_cast<Bins*>(rmm::mr::get_current_device_resource()))
            pool = bins->get_upstream()->pool_handle();
        phase("context", t0);
        ui = primary ? std::make_unique<cheddar::UserInterface<word>>(ctx, *primary->ui)
                     : std::make_unique<cheddar::UserInterface<word>>(ctx);
        phase("secret and basic keys", t0);
        slots = param->degree_ / 2;
        in_level = ctx->boot_param_.GetInputLevel();
        out_level = ctx->boot_param_.GetEndLevel();
        ctx->PrepareEvalMod();
        ctx->PrepareEvalSpecialFFT(slots);
        phase("EvalMod and special FFT prepared", t0);
        cheddar::EvkRequest req;
        ctx->AddRequiredRotations(req, slots);
        ui->PrepareRotationKey(req);
        cudaDeviceSynchronize();
        phase("bootstrap rotation keys", t0);
        for (int l = 0; l <= param->max_level_; l++)
            level_primes.push_back(param->GetPrimeVector(param->LevelToNP(l)));
        enc = std::make_unique<GpuEncoder>(param->log_degree_);
        check_encoder();
        probe_rotation();
        use_hoist = env_or("CHEDDAR_HOIST", "1") != "0";
        if (use_hoist)
            check_hoist();
        real_boot = env_or("CHEDDAR_REAL_BOOT", "1") != "0";
        if (real_boot)
            check_real_boot();
        use_graph = env_or("CHEDDAR_BOOT_GRAPH", "1") != "0";
        if (use_graph)
            check_graph();
        phase("encoder, rotation, hoist, real-bootstrap and graph checks", t0);
    }

    int level(const Ct& c) const { return param->NPToLevel(c.GetNP()); }

    Pt encode(const std::vector<double>& v, int lvl, bool resident = false) const
    {
        if (static_cast<int>(v.size()) > slots)
            throw std::runtime_error("cheddar session: more values than slots");
        const std::vector<double>* src = &v;
        std::vector<double> padded;
        if (static_cast<int>(v.size()) < slots)
        {
            padded = v;
            padded.resize(slots, 0.0);
            src = &padded;
        }
        return encode_slots(src->data(), lvl, resident);
    }

    // encode_slots encodes `slots` values from host or device memory (the just-in-time diagonals are on the device).
    Pt encode_slots(const double* values, int lvl, bool resident = false) const
    {
        cheddar::NPInfo np = param->LevelToNP(lvl);
        rmm::mr::device_memory_resource* pool = rmm::mr::get_current_device_resource();
        if (resident)
            rmm::mr::set_current_device_resource(&exact);
        Pt pt(np);
        rmm::mr::set_current_device_resource(pool);
        pt.SetNumSlots(slots);
        pt.SetScale(param->GetScale(lvl));
        enc->coefficients(values, pt.GetScale(), level_primes.at(lvl), pt.mx_.data(), cheddar::gpu::stream());
        auto view = pt.View();
        ctx->ntt_handler_.NTT(view, np, pt.ConstView(), true);
        return pt;
    }

    Const constant(double v, int lvl) const
    {
        Const c;
        ctx->encoder_.EncodeConstant(c, lvl, param->GetScale(lvl), v);
        return c;
    }

    std::shared_ptr<const Ct> encrypt(const std::vector<double>& v) const
    {
        auto c = std::make_shared<Ct>();
        ui->Encrypt(*c, encode(v, out_level));
        return c;
    }

    // decrypt decrypts at c's own level: a LevelDown first would add one rescale's noise per level (4e-7 from the top
    // of the chain at scale 2^40), and Cheddar's decoder reconstructs every coefficient over all primes in GMP.
    std::vector<double> decrypt(const Ct& c) const
    {
        Pt pt;
        ui->Decrypt(pt, c);
        return decode(pt);
    }

    // decode inverts the NTT with N^-1 as its constant (Encoder::Decode passes its CRT constants there instead), then
    // reconstructs the coefficients from three primes and evaluates the slots on the GPU.
    std::vector<double> decode(const Pt& pt) const
    {
        const cheddar::NPInfo np = pt.GetNP();
        const std::vector<word> primes = param->GetPrimeVector(np);
        std::vector<word> ninv(primes.size());
        for (size_t i = 0; i < primes.size(); i++)
        {
            const unsigned long long p = primes[i];
            unsigned long long r = 1, b = static_cast<unsigned long long>(param->degree_) % p;
            for (unsigned long long e = p - 2; e; e >>= 1, b = b * b % p)
                if (e & 1)
                    r = r * b % p;
            ninv[i] = static_cast<word>(r);
        }
        cheddar::DeviceVector<word> ninv_dv(static_cast<int>(primes.size()));
        cudaMemcpyAsync(ninv_dv.data(), ninv.data(), ninv.size() * sizeof(word), cudaMemcpyHostToDevice,
                        cheddar::gpu::stream());
        Pt coeffs(np);
        auto view = coeffs.View();
        ctx->ntt_handler_.INTTAndMultConst(view, np, pt.ConstView(), ninv_dv.ConstView());
        return enc->slots(coeffs.mx_.data(), pt.GetScale(), primes, cheddar::gpu::stream());
    }

    // share_pool lets each other device of the first `devices` read and write this device's pool (copies and kernels
    // across devices need it); a device that cannot reach this one directly is an error.
    void share_pool(int devices) const
    {
        if (!pool)
            throw std::runtime_error("cheddar session: Cheddar's device resource is not the expected RMM pool");
        for (int d = 0; d < devices; d++)
        {
            if (d == device)
                continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, d, device);
            if (!can)
                throw std::runtime_error("cheddar session: device " + std::to_string(d) + " cannot reach device " +
                                         std::to_string(device) + " directly");
            cudaMemAccessDesc desc{};
            desc.location.type = cudaMemLocationTypeDevice;
            desc.location.id = d;
            desc.flags = cudaMemAccessFlagsProtReadWrite;
            const cudaError_t e = cudaMemPoolSetAccess(pool, &desc, 1);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cheddar session: cudaMemPoolSetAccess: ") + cudaGetErrorString(e));
        }
    }

    // adopt returns a copy on this backend's device of src, a ciphertext of the backend on src_device that no thread is
    // still writing. The copy runs on this thread's stream, peer to peer (NVLink when peer access is enabled), and is
    // complete on return; ms is its device time and bytes its size.
    std::shared_ptr<const Ct> adopt(const Ct& src, int src_device, double& ms, double& bytes) const
    {
        if (src.HasRx())
            throw std::runtime_error("cheddar session: adopt of a ciphertext that is not relinearized");
        auto out = std::make_shared<Ct>(src.GetNP());
        out->SetScale(src.GetScale());
        out->SetNumSlots(src.GetNumSlots());
        const cudaStream_t st = cheddar::gpu::stream();
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start, st);
        const std::size_t b = src.bx_.size() * sizeof(word), a = src.ax_.size() * sizeof(word);
        cudaError_t e1 = cudaMemcpyPeerAsync(out->bx_.data(), device, src.bx_.data(), src_device, b, st);
        cudaError_t e2 = cudaMemcpyPeerAsync(out->ax_.data(), device, src.ax_.data(), src_device, a, st);
        cudaEventRecord(stop, st);
        cudaError_t e3 = cudaEventSynchronize(stop);
        float t = 0;
        cudaEventElapsedTime(&t, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        for (cudaError_t e : {e1, e2, e3})
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cheddar session: peer copy failed: ") + cudaGetErrorString(e));
        ms = t;
        bytes = static_cast<double>(a + b);
        return out;
    }

    // at returns c at level lvl (itself when it is there already).
    std::shared_ptr<const Ct> at(const std::shared_ptr<const Ct>& c, int lvl) const
    {
        if (level(*c) == lvl)
            return c;
        auto out = std::make_shared<Ct>();
        ctx->LevelDown(*out, *c, lvl);
        return out;
    }

    std::shared_ptr<const Ct> checked(std::shared_ptr<Ct> c) const
    {
        if (level(*c) < in_level)
            throw std::runtime_error("cheddar session: a product with no level left");
        return c;
    }

    std::shared_ptr<const Ct> rescaled(const Ct& unscaled) const
    {
        auto out = std::make_shared<Ct>();
        ctx->Rescale(*out, unscaled);
        return checked(out);
    }

    std::shared_ptr<const Ct> mul(const std::shared_ptr<const Ct>& a, const std::shared_ptr<const Ct>& b) const
    {
        const int l = std::min(level(*a), level(*b));
        auto out = std::make_shared<Ct>();
        ctx->HMult(*out, *at(a, l), *at(b, l), ui->GetMultiplicationKey(), true);
        return checked(out);
    }

    std::shared_ptr<const Ct> mul(const Ct& a, const Pt& p) const { return rescaled(*mul_unscaled(a, p)); }

    std::shared_ptr<const Ct> mul_unscaled(const Ct& a, const Pt& p) const
    {
        auto t = std::make_shared<Ct>();
        ctx->Mult(*t, a, p);
        return t;
    }

    // resolve returns r's ciphertext, rescaled if r is pending.
    std::shared_ptr<const Ct> resolve(const Raw& r) const { return r.pending ? rescaled(*r.ct) : r.ct; }

    std::shared_ptr<const Ct> mul(const Ct& a, double v) const
    {
        Ct t;
        ctx->Mult(t, a, constant(v, level(a)));
        return rescaled(t);
    }

    template <class Op> std::shared_ptr<const Ct> combine(const std::shared_ptr<const Ct>& a,
                                                          const std::shared_ptr<const Ct>& b, Op op) const
    {
        const int l = std::min(level(*a), level(*b));
        auto out = std::make_shared<Ct>();
        op(*out, *at(a, l), *at(b, l));
        return out;
    }

    std::shared_ptr<const Ct> add(const std::shared_ptr<const Ct>& a, const std::shared_ptr<const Ct>& b) const
    {
        return combine(a, b, [&](Ct& r, const Ct& x, const Ct& y) { ctx->Add(r, x, y); });
    }

    std::shared_ptr<const Ct> sub(const std::shared_ptr<const Ct>& a, const std::shared_ptr<const Ct>& b) const
    {
        return combine(a, b, [&](Ct& r, const Ct& x, const Ct& y) { ctx->Sub(r, x, y); });
    }

    std::shared_ptr<const Ct> add(const Ct& a, const std::vector<double>& v) const
    {
        auto out = std::make_shared<Ct>();
        ctx->Add(*out, a, encode(v, level(a)));
        return out;
    }

    std::shared_ptr<const Ct> add(const Ct& a, double v) const
    {
        auto out = std::make_shared<Ct>();
        ctx->Add(*out, a, constant(v, level(a)));
        return out;
    }

    // distance is Cheddar's HRot index for a left rotation by k, 0 < k < slots.
    int distance(int k) const { return ((rot_sign * k) % slots + slots) % slots; }

    // prepare_key makes the rotation key for distance d at the output level if it is not there yet.
    void prepare_key(int d)
    {
        if (rot_keys.count(d))
            return;
        // A bootstrap key for d made at a lower level is regenerated here, which frees the buffers the captured Boot
        // graph reads: capture again at the next bootstrap.
        if (ui->GetEvkMap().count(d))
            graph_ready = false;
        ui->PrepareRotationKey(d, out_level);
        rot_keys.insert(d);
    }

    // rotate returns c rotated left by k, 0 < k < slots.
    std::shared_ptr<const Ct> rotate(const Ct& c, int k)
    {
        const int d = distance(k);
        prepare_key(d);
        auto out = std::make_shared<Ct>();
        ctx->HRot(*out, c, ui->GetRotationKey(d), d);
        return out;
    }

    // rotate_hoisted returns c rotated left by each k of ks: HRot's steps (Context::MultKey, then Permute), with the
    // ModUp of c's a part done once for all of them.
    std::vector<std::shared_ptr<const Ct>> rotate_hoisted(const Ct& c, const std::vector<int>& ks)
    {
        std::vector<int> ds;
        for (int k : ks)
        {
            ds.push_back(distance(k));
            prepare_key(ds.back());
        }
        const cheddar::NPInfo np = c.GetNP();
        const int lvl = level(c), num_q = np.GetNumQ(), alpha = param->alpha_, n = param->degree_;
        const int offset = param->GetMaxNumTer() - np.num_ter_;
        const int beta = (num_q + offset + alpha - 1) / alpha;
        const auto& switcher = ctx->mod_switch_handlers_.at(lvl);

        // Context::MultKeyNoModDown's ModUp: digits wholly below the offset stay empty.
        std::vector<cheddar::DeviceVector<word>> modup;
        std::vector<cheddar::DvView<word>> modup_views;
        for (int i = 0; i < beta; i++)
        {
            const bool empty = std::min((i + 1) * alpha, num_q + offset) <= offset;
            modup.emplace_back(empty ? 0 : (num_q + alpha) * n);
            modup_views.push_back(modup[i].View(empty ? 0 : alpha * n));
        }
        switcher.ModUp(modup_views, c.AxConstView());
        const cheddar::DvConstView<word> p_prod(ctx->p_prod_.data() + offset, num_q);

        std::vector<std::shared_ptr<const Ct>> out;
        for (int d : ds)
        {
            Ct accum;
            ctx->MultKeyNoModDown(accum, modup, c, ui->GetRotationKey(d));
            // accum.bx += p_prod * c.bx, as MultKeyNoModDown(accum, c, key) adds it.
            std::vector<cheddar::DvView<word>> accum_bx{cheddar::DvView<word>(accum.bx_.data(), num_q * n, 0)};
            std::vector<std::vector<cheddar::DvConstView<word>>> terms;
            terms.push_back(std::vector<cheddar::DvConstView<word>>{c.BxConstView()});
            terms.push_back(std::vector<cheddar::DvConstView<word>>{accum.BxConstView()});
            ctx->elem_handler_.CAccum(accum_bx, np, terms, {p_prod});
            Ct switched;
            switched.RemoveRx();
            switched.ModifyNP(np);
            switched.SetScale(c.GetScale());
            switched.SetNumSlots(c.GetNumSlots());
            auto bx = switched.BxView();
            auto ax = switched.AxView();
            switcher.ModDown(bx, accum.BxConstView());
            switcher.ModDown(ax, accum.AxConstView());
            auto r = std::make_shared<Ct>();
            ctx->Permute(*r, switched, d);
            out.push_back(std::move(r));
        }
        return out;
    }

    // words returns c's words (b part, then a part).
    static std::vector<word> words(const Ct& c)
    {
        std::vector<word> out(c.bx_.size() + c.ax_.size());
        cudaDeviceSynchronize();
        cudaMemcpy(out.data(), c.bx_.data(), c.bx_.size() * sizeof(word), cudaMemcpyDeviceToHost);
        cudaMemcpy(out.data() + c.bx_.size(), c.ax_.data(), c.ax_.size() * sizeof(word), cudaMemcpyDeviceToHost);
        return out;
    }

    // check_hoist compares hoisted rotations with HRot's, word for word, at the output level and 8 levels lower; any
    // difference turns hoisting off.
    void check_hoist()
    {
        std::vector<double> probe(slots);
        for (int i = 0; i < slots; i++)
            probe[i] = 0.5 * std::cos(0.113 * i);
        const std::vector<int> ks{1, 2, 5, 64};
        auto top = encrypt(probe);
        long mismatches = 0;
        for (const auto& c : {top, at(top, out_level - 8)})
        {
            std::vector<std::shared_ptr<const Ct>> hoisted = rotate_hoisted(*c, ks);
            for (size_t i = 0; i < ks.size(); i++)
            {
                const std::vector<word> a = words(*hoisted[i]), b = words(*rotate(*c, ks[i]));
                mismatches += a.size() != b.size() ? static_cast<long>(std::max(a.size(), b.size())) : 0;
                for (size_t w = 0; w < std::min(a.size(), b.size()); w++)
                    mismatches += a[w] != b[w];
            }
        }
        hoist_check_word_mismatches = mismatches;
        use_hoist = mismatches == 0;
    }

    void boot(Ct& out, const Ct& in) const
    {
        if (real_boot)
            ctx->BootReal(out, in, ui->GetEvkMap());
        else
            ctx->Boot(out, in, ui->GetEvkMap());
    }

    std::shared_ptr<const Ct> bootstrap(const Ct& c) const
    {
        auto out = std::make_shared<Ct>();
        if (!use_graph)
        {
            boot(*out, c);
            return out;
        }
        if (level(c) > in_level)
            ctx->LevelDown(g_in, c, in_level);
        else
            ctx->Copy(g_in, c);
        if (!graph_ready)
        {
            boot(g_out, g_in);
            graph.Capture([&] {
                Ct tmp;
                boot(tmp, g_in);
                ctx->Copy(g_out, tmp);
            });
            graph_ready = true;
        }
        graph.Launch();
        ctx->Copy(*out, g_out);
        return out;
    }

    // check_real_boot bootstraps a real probe at |m| <= 0.8 with Boot and with BootReal (no graph); BootReal stays on
    // only if its max error is within 1.5x of Boot's (both are bounded by the EvalMod sine, ~3.3e-6 at 0.8).
    void check_real_boot()
    {
        std::vector<double> probe(slots);
        for (int i = 0; i < slots; i++)
            probe[i] = 0.8 * std::sin(0.37 * i);
        auto c = encrypt(probe);
        auto err = [&](bool real) {
            Ct out;
            if (real)
                ctx->BootReal(out, *at(c, in_level), ui->GetEvkMap());
            else
                ctx->Boot(out, *at(c, in_level), ui->GetEvkMap());
            const std::vector<double> d = decrypt(out);
            double e = 0;
            for (int i = 0; i < slots; i++)
                e = std::max(e, std::abs(d[i] - probe[i]));
            return e;
        };
        full_boot_max_abs_error = err(false);
        real_boot_max_abs_error = err(true);
        real_boot = real_boot_max_abs_error < 1.5 * full_boot_max_abs_error;
    }

    // check_graph bootstraps one probe with and without the graph; a difference beyond noise turns the graph off.
    void check_graph()
    {
        std::vector<double> probe(slots);
        for (int i = 0; i < slots; i++)
            probe[i] = 0.8 * std::sin(0.37 * i);
        auto c = encrypt(probe);
        use_graph = false;
        std::vector<double> plain = decrypt(*bootstrap(*c));
        use_graph = true;
        (void) bootstrap(*encrypt(std::vector<double>(slots, 0.25)));
        std::vector<double> replay = decrypt(*bootstrap(*c));
        double d = 0;
        for (int i = 0; i < slots; i++)
            d = std::max(d, std::abs(plain[i] - replay[i]));
        graph_check_max_abs_diff = d;
        use_graph = d < 1e-5;
    }

    // check_encoder checks the GPU encoder against Cheddar's decoder and the GPU decoder against Cheddar's encoder, at
    // the bootstrap's input level (few primes, where Cheddar's GMP decoder is quick), and the GPU round trip at the
    // output level.
    void check_encoder() const
    {
        std::vector<double> v(slots);
        std::vector<std::complex<double>> vc(slots);
        for (int i = 0; i < slots; i++)
            vc[i] = v[i] = std::sin(0.731 * i) * (1 + (i % 7));
        auto err_of = [&](const std::vector<double>& got) {
            double e = 0;
            for (int i = 0; i < slots; i++)
                e = std::max(e, std::abs(got[i] - v[i]));
            return e;
        };
        Pt ours = encode(v, in_level), host;
        ctx->encoder_.Encode(host, in_level, param->GetScale(in_level), vc);
        std::vector<std::complex<double>> a;
        ctx->encoder_.Decode(a, ours);
        double err = 0;
        for (int i = 0; i < slots; i++)
            err = std::max(err, std::abs(a[i].real() - v[i]) + std::abs(a[i].imag()));
        encoder_max_abs_error = err;
        decoder_max_abs_error = err_of(decode(host));
        round_trip_max_abs_error = err_of(decode(encode(v, out_level)));
        if (!(err < 1e-6) || !(decoder_max_abs_error < 1e-6) || !(round_trip_max_abs_error < 1e-6))
            throw std::runtime_error("cheddar session: GPU encoder/decoder disagree with Cheddar's (max abs errors " +
                                     std::to_string(err) + ", " + std::to_string(decoder_max_abs_error) + ", " +
                                     std::to_string(round_trip_max_abs_error) + ")");
    }

    // probe_rotation sets rot_sign so that rotate(1) moves slot i + 1 to slot i.
    void probe_rotation()
    {
        std::vector<double> iota(slots);
        for (int i = 0; i < slots; i++)
            iota[i] = (i % 97) / 100.0;
        auto c = encrypt(iota);
        std::vector<double> r = decrypt(*rotate(*c, 1));
        double left = 0;
        for (int i = 0; i < slots; i++)
            left = std::max(left, std::abs(r[i] - iota[(i + 1) % slots]));
        if (left > 1e-3)
            rot_sign = -1;
    }

    mutable double encoder_max_abs_error = -1, decoder_max_abs_error = -1, round_trip_max_abs_error = -1;
};

} // namespace detail

template <Scheme S> class SessionCiphertext
{
  public:
    SessionCiphertext() = default;
    SessionCiphertext(Raw raw, detail::Backend* b) : raw_(std::move(raw)), b_(b) {}

    // A pending product counts its rescale as spent; depth() excludes it, as HEonGPU's does (the verifier adds it).
    int levels_left() const { return b_->level(*raw_.ct) - b_->in_level - (raw_.pending ? 1 : 0); }
    int depth() const { return b_->out_level - b_->level(*raw_.ct); }
    const Raw& ciphertext() const { return raw_; }

    SessionCiphertext rotate(int k) const { return wrap(b_->rotate(*ct(), k)); }

    std::vector<SessionCiphertext> rotate_hoisted(const std::vector<int>& shifts) const
    {
        const auto c = ct();
        std::vector<SessionCiphertext> out;
        out.reserve(shifts.size());
        if (!b_->use_hoist)
        {
            for (int k : shifts)
                out.push_back(wrap(b_->rotate(*c, k)));
            return out;
        }
        for (auto& r : b_->rotate_hoisted(*c, shifts))
            out.push_back(wrap(std::move(r)));
        return out;
    }

    SessionCiphertext bootstrap() const { return wrap(b_->bootstrap(*ct())); }

    SessionCiphertext operator*(const SessionCiphertext& o) const { return wrap(b_->mul(ct(), o.ct())); }
    SessionCiphertext operator*(const std::vector<double>& v) const
    {
        auto c = ct();
        return wrap(b_->mul(*c, b_->encode(v, b_->level(*c))));
    }
    SessionCiphertext operator*(double c) const { return wrap(b_->mul(*ct(), c)); }
    // Two pending products at one level add unrescaled; the sum stays pending.
    SessionCiphertext operator+(const SessionCiphertext& o) const
    {
        if (raw_.pending && o.raw_.pending && b_->level(*raw_.ct) == b_->level(*o.raw_.ct))
            return {Raw{b_->add(raw_.ct, o.raw_.ct), true}, b_};
        return wrap(b_->add(ct(), o.ct()));
    }
    SessionCiphertext operator-(const SessionCiphertext& o) const { return wrap(b_->sub(ct(), o.ct())); }
    SessionCiphertext operator+(const std::vector<double>& v) const { return wrap(b_->add(*ct(), v)); }
    SessionCiphertext operator+(double c) const { return wrap(b_->add(*ct(), c)); }
    SessionCiphertext operator-(double c) const { return *this + (-c); }

    // backend is the session this ciphertext belongs to.
    detail::Backend* backend() const { return b_; }

  private:
    SessionCiphertext wrap(std::shared_ptr<const Ct> c) const { return {Raw{std::move(c)}, b_}; }
    std::shared_ptr<const Ct> ct() const { return b_->resolve(raw_); }

    Raw raw_;
    detail::Backend* b_ = nullptr;
};

template <Scheme S> class HESession
{
  public:
    using CT = SessionCiphertext<S>;

    struct Encoder
    {
        const detail::Backend* b;
        Plaintext<S> encode(const std::vector<double>& v, int depth) const
        {
            const int lvl = b->out_level - depth;
            return {b->encode(v, lvl, true), lvl};
        }
        Plaintext<S> encode_transient(const std::vector<double>& v, int depth) const
        {
            const int lvl = b->out_level - depth;
            return {b->encode(v, lvl, false), lvl};
        }
    };

    struct Operators
    {
        const detail::Backend* b;
        Raw multiply_plain(const Raw& c, const Plaintext<S>& p) const
        {
            auto x = b->resolve(c);
            if (p.level != b->level(*x))
                throw std::runtime_error("cheddar session: diagonal encoded at level " + std::to_string(p.level) +
                                         ", ciphertext at " + std::to_string(b->level(*x)));
            if (b->level(*x) - 1 < b->in_level)
                throw std::runtime_error("cheddar session: a product with no level left");
            return {b->mul_unscaled(*x, p.pt), true};
        }
        // add_plain adds a plaintext encoded at the ciphertext's level (the verifier's cached constants).
        Raw add_plain(const Raw& c, const Plaintext<S>& p) const
        {
            auto x = b->resolve(c);
            if (p.level != b->level(*x))
                throw std::runtime_error("cheddar session: constant encoded at level " + std::to_string(p.level) +
                                         ", ciphertext at " + std::to_string(b->level(*x)));
            auto out = std::make_shared<Ct>();
            b->ctx->Add(*out, *x, p.pt);
            return {std::move(out)};
        }
    };

    explicit HESession(const CKKSBootstrappingPreset& preset)
        : b_(std::make_unique<detail::Backend>(preset)), enc_{b_.get()}, ops_{b_.get()}
    {
    }

    // A peer session on the calling thread's device, under primary's secret key.
    HESession(const CKKSBootstrappingPreset& preset, const HESession& primary)
        : b_(std::make_unique<detail::Backend>(preset, primary.b_.get())), enc_{b_.get()}, ops_{b_.get()}
    {
    }

    // adopt returns c, a settled ciphertext of another session, copied to this session's device (see Backend::adopt).
    CT adopt(const CT& c, double& ms, double& bytes) const
    {
        if (c.ciphertext().pending)
            throw std::runtime_error("cheddar session: adopt of a ciphertext with a pending rescale");
        if (c.backend() == b_.get())
            return c;
        return {Raw{b_->adopt(*c.ciphertext().ct, c.backend()->device, ms, bytes)}, b_.get()};
    }

    void synchronize() const { cudaDeviceSynchronize(); }
    int slot_count() const { return b_->slots; }
    BootstrappingLevels bootstrapping_levels() const
    {
        return {b_->out_level - b_->in_level, b_->in_level, b_->out_level};
    }
    const Encoder& encoder() const { return enc_; }
    const Operators& operators() const { return ops_; }

    CT encrypt(const std::vector<double>& v) const { return {Raw{b_->encrypt(v)}, b_.get()}; }
    std::vector<double> decrypt(const CT& c) const { return b_->decrypt(*b_->resolve(c.ciphertext())); }
    CT wrap(const Raw& r) const { return {r, b_.get()}; }

    detail::Backend& backend() const { return *b_; }

  private:
    std::unique_ptr<detail::Backend> b_;
    Encoder enc_;
    Operators ops_;
};

// backend_details is the Cheddar part of the verifier's report["backend"]: the parameter file and its ring.
template <Scheme S> nlohmann::json backend_details(const HESession<S>& session, const CKKSBootstrappingPreset& preset)
{
    const detail::Backend& b = session.backend();
    const auto& P = *b.param;
    auto bits = [](const std::vector<word>& primes) {
        double s = 0;
        for (word p : primes)
            s += std::log2(static_cast<double>(p));
        return s;
    };
    const double logq = bits(P.main_primes_) + bits(P.ter_primes_), logp = bits(P.aux_primes_);
    return {{"params", preset.file},
            {"stc_first", preset.is_slim},
            {"requested_usable_levels", preset.requested_usable},
            {"log_message_ratio", b.ctx->boot_param_.log_message_ratio_},
            {"word_bits", 8 * sizeof(word)},
            {"dnum", P.dnum_},
            {"log_q", logq},
            {"log_p", logp},
            {"log_pq", logq + logp},
            {"security_basis", "log PQ " + std::to_string(logq + logp) +
                                   " for N = 2^16 (the HE standard's 128-bit bound, 1772, assumes a uniform ternary "
                                   "secret); secret weight " + std::to_string(P.GetDenseHammingWeight()) +
                                   ", sparse secret encapsulation weight " + std::to_string(P.GetSparseHammingWeight()) +
                                   " for bootstrapping; lattice-estimator results for the key and the encapsulation "
                                   "key per parameter file: results/ckks/security_estimate_<params>*.json"},
            {"rotation_sign", b.rot_sign},
            {"gpu_encoder_max_abs_error", b.encoder_max_abs_error},
            {"gpu_decoder_max_abs_error", b.decoder_max_abs_error},
            {"bootstrap_variant", b.real_boot ? "BootReal: one EvalMod, the real part only (every message is real)"
                                              : "Boot: EvalMod of the real and the imaginary part"},
            {"bootstrap_real_check", {{"boot_max_abs_error_at_0.8", b.full_boot_max_abs_error},
                                      {"boot_real_max_abs_error_at_0.8", b.real_boot_max_abs_error}}},
            {"bootstrap_cuda_graph", b.use_graph},
            {"bootstrap_cuda_graph_check_max_abs_diff", b.graph_check_max_abs_diff},
            {"hoisted_rotations", b.use_hoist},
            {"hoist_check_word_mismatches", b.hoist_check_word_mismatches},
            {"giant_steps", "fused, ElementWiseHandler::PAccum (cheddar/session/ws5_jit.cu)"},
            {"keygen_and_encryption", "Cheddar UserInterface (test-only randomness, as its README states)"}};
}

} // namespace heongpu
