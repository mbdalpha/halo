// GpuEncoder writes the RNS coefficients of CKKS plaintexts from real slot values on the GPU (gpu_encode.cu).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace heongpu::detail
{

using word = std::uint32_t;

class GpuEncoder
{
  public:
    explicit GpuEncoder(int log_degree);
    ~GpuEncoder();
    // dst[j * N + k] = round(scale * m_k) mod primes[j], m the real polynomial whose slot i (the canonical embedding at
    // zeta^(5^i)) is values[i], i < N / 2 (host or device memory), on `stream`. Not in NTT form.
    void coefficients(const double* values, double scale, const std::vector<word>& primes, word* dst,
                      cudaStream_t stream);
    // coefficients for `count` messages at once: message k's N / 2 values at values + k * N / 2 in device memory, its
    // coefficients at dst + k * primes.size() * N. With batched_fft false, the same words as `count` calls of
    // coefficients (one single-message transform each); true runs one cuFFT plan over the whole batch.
    void coefficients_batch(const double* values, int count, double scale, const std::vector<word>& primes, word* dst,
                            cudaStream_t stream, bool batched_fft = false);
    // Off, every residue takes the 64-bit integer remainder (the same words, slower); for A/B checks.
    void set_double_residues(bool on);
    // check_overflow throws if any encode so far had a coefficient of magnitude >= 2^63 (or not finite), which no
    // 64-bit residue path can represent. Encodes are asynchronous, so it sees those complete on the device; slots()
    // calls it after its synchronize, so every decryption reports an earlier overflow.
    void check_overflow() const;
    // The inverse: from coefficients src[j * N + k] mod primes[j] (normal form, not NTT), exactly reconstructed from the
    // first min(3, primes) primes (|coefficient| < their product / 2), the N / 2 real slot values divided by scale.
    std::vector<double> slots(const word* src, double scale, const std::vector<word>& primes, cudaStream_t stream);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace heongpu::detail
