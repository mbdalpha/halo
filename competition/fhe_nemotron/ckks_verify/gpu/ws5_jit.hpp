// Weight diagonals built just in time on the device. Every weight matrix stays resident in its fixture dtype (bf16 for
// the submitted checkpoint) next to per-slot maps that fold its slot layout, its packing and its scales. A giant step
// of a baby-step giant-step matvec gathers its diagonals from those weights, encodes them at the baby steps' level
// (only that level's RNS limbs) and multiplies and sums them with the baby steps in one fused pass. Nothing per
// diagonal crosses the PCIe bus and no encoded diagonal outlives its giant step, so all 42 layers fit on one GPU.
//
// ws5_jit.cu implements Jit with HEonGPU; plaintext/ws5_jit.cpp implements it on the CPU for the plaintext stand-in.
// Both evaluate the diagonal values with diag_value below.
#pragma once

#include <heongpu/heongpu.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define WS5_HD __host__ __device__
#else
#define WS5_HD
#endif

namespace ws5
{

using Session = heongpu::HESession<heongpu::Scheme::CKKS>;
using CT = heongpu::SessionCiphertext<heongpu::Scheme::CKKS>;
using Plain = heongpu::Plaintext<heongpu::Scheme::CKKS>;

// Dtype is how a fixture stores a tensor; the weights take the narrowest one that holds them exactly.
enum class Dtype : int
{
    f64 = 0,
    f32 = 1,
    bf16 = 2
};

inline std::size_t dtype_bytes(Dtype t) { return t == Dtype::f64 ? 8 : t == Dtype::f32 ? 4 : 2; }

inline const char* dtype_name(Dtype t) { return t == Dtype::f64 ? "f64" : t == Dtype::f32 ? "f32" : "bf16"; }

inline Dtype parse_dtype(const std::string& s)
{
    if (s == "f64")
        return Dtype::f64;
    if (s == "f32")
        return Dtype::f32;
    if (s == "bf16")
        return Dtype::bf16;
    throw std::runtime_error("unknown tensor dtype " + s);
}

WS5_HD inline double load_value(const void* w, Dtype t, std::size_t i)
{
    if (t == Dtype::f64)
        return static_cast<const double*>(w)[i];
    if (t == Dtype::f32)
        return static_cast<const float*>(w)[i];
    const std::uint32_t bits = static_cast<std::uint32_t>(static_cast<const std::uint16_t*>(w)[i]) << 16;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
#endif
}

// SlotMaps place one raw row-major tensor W [rows x ld] in a matvec's slot layouts: slot s of the output layout holds
// raw row rsrc[s] (-1: none) times rscale[s], slot s of the input layout raw column csrc[s] (-1: none) times
// cscale[s]. Diagonal i of the matvec pairs slot s with input slot s + i * stride (stride > 1: a batch whose users
// interleave at that stride, see Lanes in ws5_gpu_verify.cpp).
struct SlotMaps
{
    std::vector<int> rsrc, csrc;
    std::vector<double> rscale, cscale;
    int stride = 1;
};

// diag_value is slot s of the diagonal with giant shift `shift` and baby step b (in diagonals, each `stride` slots):
// before its pre-rotation by -shift * stride, slot t of diagonal shift + b holds W[row(t), col(t + b * stride)], so
// slot s holds the output row of t = s - shift * stride.
WS5_HD inline double diag_value(const void* W, Dtype t, long ld, const int* rsrc, const double* rscale, const int* csrc,
                                const double* cscale, int mask, int stride, int s, int shift, int b)
{
    const int r = (s - shift * stride) & mask, c = (s + b * stride) & mask;
    const int row = rsrc[r], col = csrc[c];
    return row >= 0 && col >= 0 ? load_value(W, t, static_cast<std::size_t>(row) * ld + col) * rscale[r] * cscale[c]
                                : 0.0;
}

// Matrix is one weight matrix on the device (or, for the stand-in, in host memory).
struct Matrix;

// A giant step's diagonals come pre-encoded (setup's cache) or are encoded now.
struct StepCounts
{
    long encoded = 0, cached = 0;
};

// Timing is the device time of the just-in-time work since the last drain, from CUDA events (no synchronization).
struct Timing
{
    double encode_ms = 0, mac_ms = 0;
    long batches = 0;
    // Giant steps whose diagonals a peer had encoded ahead (ws5_jit.cu's prefetch) and ones it encoded on demand.
    long prefetch_hits = 0, prefetch_misses = 0;
};

// CheckResult compares the just-in-time path with HEonGPU's own: diagonal values against the host formula,
// plaintext words against HEonGPU's encoder at the same depth, and a fused giant step's ciphertext words against
// HEonGPU's multiply_plain and add.
struct CheckResult
{
    long values_compared = 0, value_mismatches = 0, plaintext_words_compared = 0, plaintext_word_mismatches = 0,
         ciphertext_words_compared = 0, ciphertext_word_mismatches = 0;
    std::vector<int> depths;
};

class Jit
{
  public:
    explicit Jit(Session& s);
    ~Jit();
    Jit(const Jit&) = delete;
    Jit& operator=(const Jit&) = delete;

    // upload copies W [rows x ld] (raw bytes in dtype t) and its slot maps to the device.
    std::shared_ptr<Matrix> upload(const void* raw, Dtype t, long rows, long ld, const SlotMaps& maps);
    std::size_t bytes(const Matrix& m) const;

    // settled returns c with any pending rescale applied, at the depth its products take.
    CT settled(const CT& c);

    // giant_step returns the sum over b of bab[b] times diagonal first + b of M (diagonal i has giant shift
    // (i / baby) * baby and baby step i % baby). bab holds the settled baby steps, all at one depth. Where every one of
    // the step's diagonals has a pre-encoded plaintext at that depth in cached, those are used; else all are encoded
    // now.
    CT giant_step(const Matrix& m, int baby, const std::vector<CT>& bab, int first, const std::vector<const Plain*>& cached,
                  StepCounts& counts);

    // giant_steps is giant_step for several ciphertexts' baby steps (one per user of a batch, all at one depth) against
    // the same diagonals, which are encoded once for all of them; counts.encoded counts them once.
    std::vector<CT> giant_steps(const Matrix& m, int baby, const std::vector<const std::vector<CT>*>& babs, int first,
                                const std::vector<const Plain*>& cached, StepCounts& counts);

    // encode returns diagonal i of M encoded at depth (setup's pre-encoding).
    Plain encode(const Matrix& m, int baby, int i, int depth);

    // check runs the comparisons of CheckResult on diagonals first .. first + bab.size() - 1 of M, raw being W in host
    // memory, at bab's depth.
    CheckResult check(const Matrix& m, const void* raw_host, Dtype t, long ld, const SlotMaps& maps, int baby, int first,
                      const std::vector<CT>& bab);

    // begin_pass marks the start of a pass over the layers: the device's giant-step requests since the last mark become
    // the sequence it encodes ahead in this pass (Cheddar's prefetch; nothing elsewhere).
    void begin_pass();
    // idle tells the device it has nothing queued: the prefetch encodes ahead now, not while products wait on the
    // device (on a peer, its thread calls it between tasks).
    void idle();
    Timing drain_timing();
    // scratch_bytes is the device memory of the encode buffers and tables.
    std::size_t scratch_bytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Several GPUs of one node. A peer session lives on another device, bound to the thread that builds it with
// use_device, under the primary session's secret key and with its own evaluation keys, so a ciphertext copied between
// sessions (adopt) decrypts and evaluates on either. Each backend file implements these; HEonGPU's has one device and
// throws.
int device_count();
void use_device(int device);
// peer_session builds a session on the calling thread's device under primary's secret, and lets the first `devices`
// devices read its memory.
std::unique_ptr<Session> peer_session(const heongpu::CKKSBootstrappingPreset& preset, const Session& primary,
                                      int devices);

// Copied is one adopt's device time and size.
struct Copied
{
    double ms = 0, bytes = 0;
};

// adopt returns c, a settled ciphertext of another session that no thread still writes, copied into `to` (the calling
// thread's device); the copy is complete on return.
CT adopt(const Session& to, const CT& c, Copied& stats);

// PeerLinks: which device pairs reach each other directly (peer access enabled where they do, and the primary's
// memory opened to the others) and the measured bandwidth of a copy from device 0 to each device and back.
struct PeerLinks
{
    std::vector<std::vector<int>> can_access;
    std::vector<double> gbps_from_0, gbps_to_0;
    double probe_bytes = 0;
};
PeerLinks enable_peer_links(const Session& primary, int devices);

} // namespace ws5
