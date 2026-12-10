// Plaintext stand-in for the slice of the HEonGPU session API that ws5_gpu_verify uses, so its slot layouts and level
// budget can be checked on a CPU against real fixtures before a GPU run:
//
//   g++ -O2 -std=c++17 -I gpu/plaintext -I <dir with nlohmann json.hpp> gpu/ws5_gpu_verify.cpp -o ws5_plaintext
//
// A "ciphertext" is its slot vector and a depth. Every product consumes a level (and throws below zero), a bootstrap
// restores all of them and throws unless every slot is in [-1, 1], and rotate(k) is a left rotation by k, as in
// HEonGPU. Arithmetic is exact: the decrypted output differs from the PyTorch student only by the polynomial fits and
// float64 rounding, so any layout or index bug shows as an O(1) error. GPU memory is reported as empty, so setup keeps
// every weight diagonal on the host.
//
// WS5_PLAINTEXT_NOISE=<factor> adds Gaussian noise of CKKS-like size (times factor) instead: a plaintext's encoding
// error, a product's rescale and relinearization, a rotation's key switch, a fresh encryption, and a bootstrap's error
// (regular preset: sigma from HEonGPU's measured max 1.2e-5 at |m| <= 0.8 over 32768 slots). A slim bootstrap returns
// (r / 2 pi) sin(2 pi m / r), r = 1024, as HEonGPU's EvalMod does (its H100 error at 0.8, 3.3e-6, is that term), even
// without noise, plus noise with sigma 4e-8 (the H100's residual after fitting gain and cubic per input level has max
// 1.6-2.2e-7 over 32768 slots). HEonGPU's level-dependent gain is not modelled. It is a model for comparing how circuits
// amplify noise, not a substitute for the GPU run. WS5_PLAINTEXT_SEED sets the noise seed.
//
// Several devices (the verifier's peers) are CPU threads: ws5::use_device tags a thread, a ciphertext is tagged with
// the thread that made it, and using one on another thread, or releasing it there, fails here as it would on the GPUs
// (Cheddar binds a device to a thread and frees memory into its own device's pool).
#pragma once

// The session's Operators add a plaintext (add_plain), as Cheddar's session does; HEonGPU's own session API does not.
#define WS5_SESSION_ADD_PLAIN 1

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct cudaDeviceProp
{
    char name[256];
};

inline int cudaGetDeviceProperties(cudaDeviceProp* prop, int)
{
    std::strcpy(prop->name, "plaintext stand-in (no GPU)");
    return 0;
}

inline int cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes)
{
    *free_bytes = 0;
    *total_bytes = 0;
    return 0;
}

namespace heongpu
{

// current_device is the calling thread's device (ws5::use_device sets it).
inline int& current_device()
{
    static thread_local int device = 0;
    return device;
}

struct Noise
{
    double factor = 0;
    std::mt19937_64 rng{12345};

    static Noise& get()
    {
        static Noise n;
        static const bool configured = [] {
            if (const char* f = std::getenv("WS5_PLAINTEXT_NOISE"))
                n.factor = std::atof(f);
            if (const char* seed = std::getenv("WS5_PLAINTEXT_SEED"))
                n.rng.seed(std::strtoull(seed, nullptr, 10));
            return true;
        }();
        (void) configured;
        return n;
    }

    static constexpr double encode = 7e-11, rescale = 1e-9, key_switch = 1e-9, fresh = 1e-9, regular_bootstrap = 2.7e-6,
                            slim_bootstrap = 4e-8;
    double bootstrap = regular_bootstrap;
    // A slim session's message ratio: its bootstrap applies the sine.
    double sine_ratio = 0;

    std::mutex mutex;

    void add(std::vector<double>& v, double sigma)
    {
        if (factor == 0)
            return;
        // Peer sessions run on other threads (multi-GPU paths on a CPU) and share this generator.
        std::lock_guard<std::mutex> lock(mutex);
        std::normal_distribution<double> d(0.0, sigma * factor);
        for (double& x : v)
            x += d(rng);
    }

    std::vector<double> encoded(const std::vector<double>& p)
    {
        std::vector<double> out(p);
        add(out, encode);
        return out;
    }
};

enum class Scheme
{
    CKKS
};

struct CKKSBootstrappingPreset
{
    int poly_modulus_degree = 1 << 16;
    int secret_key_hamming_weight = 192;
    int sparse_secret_key_hamming_weight = 32;
    double scale = std::ldexp(1.0, 40);
    int usable = 14;
    bool is_slim = false;
    struct
    {
        struct
        {
            double message_ratio_ = 1024.0;
        } eval_mod_config_;
    } config;

    static CKKSBootstrappingPreset regular(int usable_levels)
    {
        CKKSBootstrappingPreset p;
        p.usable = usable_levels;
        return p;
    }

    static CKKSBootstrappingPreset slim(int usable_levels)
    {
        CKKSBootstrappingPreset p = regular(usable_levels);
        p.is_slim = true;
        return p;
    }
};

// The level numbers are HEonGPU's: slim bootstrapping takes its input at level 3, its SlotToCoeff start.
struct BootstrappingLevels
{
    int usable, input_level, output_level;
    int usable_levels() const { return usable; }
};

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

// Raw is the ciphertext the operator API passes around: slots at a depth (levels consumed), on a device.
struct Raw
{
    std::vector<double> v;
    int depth = 0;
    int device = current_device();
    bool rescale_required() const { return false; }

    void here() const
    {
        if (device != current_device())
            throw std::runtime_error("plaintext stand-in: a ciphertext of device " + std::to_string(device) +
                                     " used on device " + std::to_string(current_device()) + "'s thread");
    }
};

template <Scheme> struct Plaintext
{
    std::vector<double> v;
    int depth = 0;
    std::size_t size() const { return v.size(); }
};

template <Scheme S> class SessionCiphertext
{
  public:
    SessionCiphertext() = default;
    SessionCiphertext(std::vector<double> v, int depth, int usable) : raw_{std::move(v), depth}, usable_(usable)
    {
        if (levels_left() < 0)
            throw std::runtime_error("plaintext stand-in: a product with no level left");
    }
    SessionCiphertext(const SessionCiphertext&) = default;
    SessionCiphertext(SessionCiphertext&&) = default;
    SessionCiphertext& operator=(const SessionCiphertext& o)
    {
        if (this != &o)
        {
            released();
            raw_ = o.raw_;
            usable_ = o.usable_;
        }
        return *this;
    }
    SessionCiphertext& operator=(SessionCiphertext&& o)
    {
        released();
        raw_ = std::move(o.raw_);
        o.raw_.v.clear();
        usable_ = o.usable_;
        return *this;
    }
    ~SessionCiphertext() { released(); }

    // adopted returns a copy on the calling thread's device (ws5::adopt).
    SessionCiphertext adopted() const
    {
        SessionCiphertext c(*this);
        c.raw_.device = current_device();
        return c;
    }

    int levels_left() const { return usable_ - raw_.depth; }
    int depth() const { return raw_.depth; }
    const Raw& ciphertext() const { return raw_; }
    const std::vector<double>& values() const { return raw_.v; }
    int usable() const { return usable_; }

    SessionCiphertext rotate(int k) const
    {
        raw_.here();
        const int n = static_cast<int>(raw_.v.size());
        k = ((k % n) + n) % n;
        std::vector<double> out(n);
        for (int i = 0; i < n; i++)
            out[i] = raw_.v[(i + k) % n];
        Noise::get().add(out, Noise::key_switch);
        return {std::move(out), raw_.depth, usable_};
    }

    std::vector<SessionCiphertext> rotate_hoisted(const std::vector<int>& shifts) const
    {
        std::vector<SessionCiphertext> out;
        for (int k : shifts)
            out.push_back(rotate(k));
        return out;
    }

    SessionCiphertext bootstrap() const
    {
        raw_.here();
        for (double x : raw_.v)
            if (!(std::abs(x) <= 1.0))
                throw std::runtime_error("plaintext stand-in: bootstrap input outside [-1, 1]: " + std::to_string(x));
        std::vector<double> out(raw_.v);
        if (Noise::get().sine_ratio > 0)
            for (double& x : out)
                x = Noise::get().sine_ratio / (2 * M_PI) * std::sin(2 * M_PI * x / Noise::get().sine_ratio);
        Noise::get().add(out, Noise::get().bootstrap);
        return {std::move(out), 0, usable_};
    }

    // zip applies op slot-wise; noise is the sigma added to the result (a product's rescale).
    template <class F> SessionCiphertext zip(const std::vector<double>& b, int depth, F op, double noise = 0) const
    {
        raw_.here();
        if (b.size() != raw_.v.size())
            throw std::runtime_error("plaintext stand-in: slot count mismatch");
        std::vector<double> out(raw_.v.size());
        for (std::size_t i = 0; i < out.size(); i++)
            out[i] = op(raw_.v[i], b[i]);
        Noise::get().add(out, noise);
        return {std::move(out), depth, usable_};
    }

    SessionCiphertext operator*(const SessionCiphertext& b) const
    {
        b.raw_.here();
        return zip(b.raw_.v, std::max(raw_.depth, b.raw_.depth) + 1, [](double x, double y) { return x * y; },
                   Noise::rescale);
    }
    SessionCiphertext operator*(const std::vector<double>& b) const
    {
        return zip(Noise::get().encoded(b), raw_.depth + 1, [](double x, double y) { return x * y; }, Noise::rescale);
    }
    SessionCiphertext operator*(double c) const
    {
        return zip(std::vector<double>(raw_.v.size(), c), raw_.depth + 1, [](double x, double y) { return x * y; },
                   Noise::rescale);
    }
    SessionCiphertext operator+(const SessionCiphertext& b) const
    {
        b.raw_.here();
        return zip(b.raw_.v, std::max(raw_.depth, b.raw_.depth), [](double x, double y) { return x + y; });
    }
    SessionCiphertext operator-(const SessionCiphertext& b) const
    {
        b.raw_.here();
        return zip(b.raw_.v, std::max(raw_.depth, b.raw_.depth), [](double x, double y) { return x - y; });
    }
    SessionCiphertext operator+(const std::vector<double>& b) const
    {
        return zip(Noise::get().encoded(b), raw_.depth, [](double x, double y) { return x + y; });
    }
    SessionCiphertext operator+(double c) const
    {
        return zip(std::vector<double>(raw_.v.size(), c), raw_.depth, [](double x, double y) { return x + y; });
    }
    SessionCiphertext operator-(double c) const { return *this + (-c); }

  private:
    // released checks that a ciphertext with slots is let go on its own device's thread.
    void released() const
    {
        if (!raw_.v.empty() && raw_.device != current_device())
        {
            std::fprintf(stderr, "plaintext stand-in: a ciphertext of device %d released on device %d's thread\n",
                         raw_.device, current_device());
            std::abort();
        }
    }

    Raw raw_;
    int usable_ = 0;
};

template <Scheme S> class HESession
{
  public:
    using CT = SessionCiphertext<S>;

    struct Encoder
    {
        Plaintext<S> encode(const std::vector<double>& v, int depth) const { return {v, depth}; }
    };

    struct Operators
    {
        int usable;
        Raw multiply_plain(const Raw& c, const Plaintext<S>& p) const
        {
            c.here();
            if (p.depth != c.depth)
                throw std::runtime_error("plaintext stand-in: diagonal encoded at depth " + std::to_string(p.depth) +
                                         ", ciphertext at " + std::to_string(c.depth));
            Raw out{std::vector<double>(c.v.size()), c.depth + 1};
            std::vector<double> pv = Noise::get().encoded(p.v);
            for (std::size_t i = 0; i < out.v.size(); i++)
                out.v[i] = c.v[i] * pv[i];
            return out;
        }
        // add_plain adds a plaintext encoded at the ciphertext's depth (the verifier's cached constants).
        Raw add_plain(const Raw& c, const Plaintext<S>& p) const
        {
            c.here();
            if (p.depth != c.depth)
                throw std::runtime_error("plaintext stand-in: constant encoded at depth " + std::to_string(p.depth) +
                                         ", ciphertext at " + std::to_string(c.depth));
            Raw out{std::vector<double>(c.v.size()), c.depth};
            std::vector<double> pv = Noise::get().encoded(p.v);
            for (std::size_t i = 0; i < out.v.size(); i++)
                out.v[i] = c.v[i] + pv[i];
            return out;
        }
    };

    explicit HESession(const CKKSBootstrappingPreset& preset)
        : slots_(preset.poly_modulus_degree / 2), usable_(preset.usable), slim_(preset.is_slim), ops_{preset.usable}
    {
        Noise::get().bootstrap = slim_ ? Noise::slim_bootstrap : Noise::regular_bootstrap;
        Noise::get().sine_ratio = slim_ ? preset.config.eval_mod_config_.message_ratio_ : 0;
    }

    void synchronize() const {}
    int slot_count() const { return slots_; }
    BootstrappingLevels bootstrapping_levels() const
    {
        const int input = slim_ ? 3 : 0;
        return {usable_, input, input + usable_};
    }
    const Encoder& encoder() const { return enc_; }
    const Operators& operators() const { return ops_; }

    CT encrypt(const std::vector<double>& v) const
    {
        std::vector<double> s(v);
        s.resize(slots_, 0.0);
        Noise::get().add(s, Noise::fresh);
        return {std::move(s), 0, usable_};
    }
    std::vector<double> decrypt(const CT& c) const
    {
        c.ciphertext().here();
        return c.values();
    }
    CT wrap(const Raw& r) const
    {
        r.here();
        return {r.v, r.depth, usable_};
    }

  private:
    int slots_, usable_;
    bool slim_;
    Encoder enc_;
    Operators ops_;
};

} // namespace heongpu
