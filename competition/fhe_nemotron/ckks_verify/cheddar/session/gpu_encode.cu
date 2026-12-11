// CKKS encoding on the GPU for the Cheddar session (heongpu/heongpu.hpp).
//
// Slot i holds m(zeta^e_i), e_i = 5^i mod 2N, zeta = exp(i pi / N), and m is real, so m(zeta^-e_i) is its conjugate.
// The exponents +-e_i cover every odd t < 2N once, so with Y[u] the value at t = 2u + 1,
//   m_k = (1/N) Re( exp(-i pi k / N) sum_u Y[u] exp(-2 pi i u k / N) ),
// one forward FFT of size N. Each coefficient is rounded at the plaintext's scale and reduced mod every prime of the
// level; Cheddar's NTT handler then takes the result to NTT form, as its own Encoder does after its host conversion.
// Everything runs on the caller's stream. Values come from host or device memory (cudaMemcpyDefault); host inputs are
// pageable, so each copy has left them once it returns.
// Each level's primes are copied to the device once.
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_encode.hpp"

namespace heongpu::detail
{
namespace
{

void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("gpu_encode: ") + what + ": " + cudaGetErrorString(e));
}

void check(cufftResult e, const char* what)
{
    if (e != CUFFT_SUCCESS)
        throw std::runtime_error(std::string("gpu_encode: ") + what + ": cufft error " + std::to_string(e));
}

// scatter and residues handle message blockIdx.y of a batch (one message: blockIdx.y = 0).
__global__ void scatter(const double* values, const int* upos, const int* uneg, int slots, int n, cufftDoubleComplex* y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots)
        return;
    values += static_cast<size_t>(blockIdx.y) * slots;
    y += static_cast<size_t>(blockIdx.y) * n;
    const cufftDoubleComplex v{values[i], 0.0};
    y[upos[i]] = v;
    y[uneg[i]] = v;
}

// residues: coefficient k of prime j at dst[j * n + k]. A rounded coefficient below 2^52 in magnitude is reduced in
// double arithmetic, exactly (q = floor(r / p) up to one, r - q p by fma, then one correction), which is several times
// faster than 64-bit integer remainders on the GPU; larger ones take the integer path. Both give the same words.
// A coefficient llrint cannot hold (|m| >= 2^63, or not finite) sets *overflow, which the host turns into an error
// (GpuEncoder::check_overflow), and writes zeros in its place.
__global__ void residues(const cufftDoubleComplex* x, int n, double scale_over_n, const word* primes,
                         const double* inv_primes, int num_primes, word* dst, int* overflow)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    x += static_cast<size_t>(blockIdx.y) * n;
    dst += static_cast<size_t>(blockIdx.y) * num_primes * n;
    double s, c;
    sincospi(static_cast<double>(k) / n, &s, &c);
    const double m = (x[k].x * c + x[k].y * s) * scale_over_n;
    if (!(fabs(m) < 9223372036854775808.0))
    {
        *overflow = 1;
        for (int j = 0; j < num_primes; j++)
            dst[static_cast<size_t>(j) * n + k] = 0;
        return;
    }
    const long long r = llrint(m);
    if (inv_primes && r > -(1LL << 52) && r < (1LL << 52))
    {
        const double rd = static_cast<double>(r);
        for (int j = 0; j < num_primes; j++)
        {
            const double p = static_cast<double>(primes[j]);
            const double q = floor(rd * inv_primes[j]);
            double v = fma(-q, p, rd);
            if (v < 0)
                v += p;
            else if (v >= p)
                v -= p;
            dst[static_cast<size_t>(j) * n + k] = static_cast<word>(v);
        }
        return;
    }
    for (int j = 0; j < num_primes; j++)
    {
        const long long p = primes[j];
        long long v = r % p;
        if (v < 0)
            v += p;
        dst[static_cast<size_t>(j) * n + k] = static_cast<word>(v);
    }
}

__device__ double to_double(unsigned __int128 x)
{
    return static_cast<double>(static_cast<unsigned long long>(x >> 64)) * 18446744073709551616.0 +
           static_cast<double>(static_cast<unsigned long long>(x));
}

struct Crt3
{
    unsigned long long p0, p1, p2, inv01, inv02, inv12;
    int count;
};

// twisted: x_k = (centered CRT of coefficient k) / scale * zeta^k, zeta = exp(i pi / N); Garner over up to 3 primes.
__global__ void twisted(const word* src, int n, Crt3 c, double inv_scale, cufftDoubleComplex* x)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    const unsigned long long r0 = src[k];
    double v;
    if (c.count == 1)
        v = r0 > c.p0 / 2 ? -static_cast<double>(c.p0 - r0) : static_cast<double>(r0);
    else
    {
        const unsigned long long r1 = src[static_cast<size_t>(n) + k];
        const unsigned long long t1 = ((r1 + c.p1 - r0 % c.p1) % c.p1) * c.inv01 % c.p1;
        unsigned __int128 x128 = r0 + static_cast<unsigned __int128>(c.p0) * t1;
        unsigned __int128 big = static_cast<unsigned __int128>(c.p0) * c.p1;
        if (c.count == 3)
        {
            const unsigned long long r2 = src[2 * static_cast<size_t>(n) + k];
            const unsigned long long a = ((r2 + c.p2 - r0 % c.p2) % c.p2) * c.inv02 % c.p2;
            const unsigned long long t2 = ((a + c.p2 - t1 % c.p2) % c.p2) * c.inv12 % c.p2;
            x128 += big * t2;
            big *= c.p2;
        }
        v = x128 > big / 2 ? -to_double(big - x128) : to_double(x128);
    }
    double s, co;
    sincospi(static_cast<double>(k) / n, &s, &co);
    x[k] = cufftDoubleComplex{v * inv_scale * co, v * inv_scale * s};
}

__global__ void gather(const cufftDoubleComplex* y, const int* upos, int slots, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots)
        out[i] = y[upos[i]].x;
}

unsigned long long inv_mod(unsigned long long a, unsigned long long p)
{
    unsigned long long r = 1, b = a % p, e = p - 2;
    for (; e; e >>= 1, b = b * b % p)
        if (e & 1)
            r = r * b % p;
    return r;
}

} // namespace

struct GpuEncoder::Impl
{
    int n = 0, slots = 0;
    int *upos = nullptr, *uneg = nullptr;
    double* values = nullptr;
    cufftDoubleComplex* buf = nullptr;
    // A batch's spectra, one N-point transform each.
    cufftDoubleComplex* batch = nullptr;
    int batch_count = 0;
    cufftHandle plan{};
    // Batched plans (cufftPlanMany), by batch size.
    std::map<int, cufftHandle> batch_plans;
    // Device copies of each prime list met so far (one per level), and of their inverses as doubles.
    std::map<std::vector<word>, word*> primes;
    std::map<std::vector<word>, double*> inverses;
    bool double_residues = true;
    // Set by residues when a coefficient overflows; mapped host memory, so the host reads it without a copy.
    int* overflow = nullptr;
    int* overflow_dev = nullptr;

    const double* device_inverses(const std::vector<word>& p)
    {
        auto it = inverses.find(p);
        if (it != inverses.end())
            return it->second;
        std::vector<double> inv(p.size());
        for (size_t i = 0; i < p.size(); i++)
            inv[i] = 1.0 / static_cast<double>(p[i]);
        double* d = nullptr;
        check(cudaMalloc(&d, inv.size() * sizeof(double)), "malloc");
        check(cudaMemcpy(d, inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice), "copy inverses");
        inverses.emplace(p, d);
        return d;
    }

    cufftHandle batch_plan(int count)
    {
        auto it = batch_plans.find(count);
        if (it != batch_plans.end())
            return it->second;
        cufftHandle p{};
        int dims[1] = {n};
        check(cufftPlanMany(&p, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_Z2Z, count), "plan many");
        batch_plans.emplace(count, p);
        return p;
    }

    const word* device_primes(const std::vector<word>& p)
    {
        auto it = primes.find(p);
        if (it != primes.end())
            return it->second;
        word* d = nullptr;
        check(cudaMalloc(&d, p.size() * sizeof(word)), "malloc");
        check(cudaMemcpy(d, p.data(), p.size() * sizeof(word), cudaMemcpyHostToDevice), "copy primes");
        primes.emplace(p, d);
        return d;
    }
};

GpuEncoder::GpuEncoder(int log_degree) : impl_(std::make_unique<Impl>())
{
    Impl& m = *impl_;
    m.n = 1 << log_degree;
    m.slots = m.n / 2;
    std::vector<int> upos(m.slots), uneg(m.slots);
    long long e = 1;
    const long long two_n = 2LL * m.n;
    for (int i = 0; i < m.slots; i++)
    {
        upos[i] = static_cast<int>((e - 1) / 2);
        uneg[i] = static_cast<int>((two_n - e - 1) / 2);
        e = (e * 5) % two_n;
    }
    check(cudaMalloc(&m.upos, m.slots * sizeof(int)), "malloc");
    check(cudaMalloc(&m.uneg, m.slots * sizeof(int)), "malloc");
    check(cudaMalloc(&m.values, m.slots * sizeof(double)), "malloc");
    check(cudaMalloc(&m.buf, m.n * sizeof(cufftDoubleComplex)), "malloc");
    check(cudaMemcpy(m.upos, upos.data(), m.slots * sizeof(int), cudaMemcpyHostToDevice), "copy");
    check(cudaMemcpy(m.uneg, uneg.data(), m.slots * sizeof(int), cudaMemcpyHostToDevice), "copy");
    check(cufftPlan1d(&m.plan, m.n, CUFFT_Z2Z, 1), "plan");
    check(cudaHostAlloc(&m.overflow, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable), "host alloc");
    *m.overflow = 0;
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m.overflow_dev), m.overflow, 0), "device pointer");
    const char* d = std::getenv("WS5_DOUBLE_RESIDUES");
    m.double_residues = !(d && std::string(d) == "0");
}

GpuEncoder::~GpuEncoder()
{
    Impl& m = *impl_;
    cudaDeviceSynchronize();
    cufftDestroy(m.plan);
    for (auto& [count, p] : m.batch_plans)
        cufftDestroy(p);
    cudaFree(m.upos);
    cudaFree(m.uneg);
    cudaFree(m.values);
    cudaFree(m.buf);
    cudaFree(m.batch);
    for (auto& [p, d] : m.primes)
        cudaFree(d);
    for (auto& [p, d] : m.inverses)
        cudaFree(d);
    cudaFreeHost(m.overflow);
}

void GpuEncoder::coefficients(const double* values, double scale, const std::vector<word>& primes, word* dst,
                              cudaStream_t stream)
{
    Impl& m = *impl_;
    const word* dp = m.device_primes(primes);
    check(cudaMemcpyAsync(m.values, values, m.slots * sizeof(double), cudaMemcpyDefault, stream), "copy values");
    constexpr int threads = 256;
    scatter<<<(m.slots + threads - 1) / threads, threads, 0, stream>>>(m.values, m.upos, m.uneg, m.slots, m.n, m.buf);
    check(cufftSetStream(m.plan, stream), "set stream");
    check(cufftExecZ2Z(m.plan, m.buf, m.buf, CUFFT_FORWARD), "fft");
    residues<<<(m.n + threads - 1) / threads, threads, 0, stream>>>(
        m.buf, m.n, scale / m.n, dp, m.double_residues ? m.device_inverses(primes) : nullptr,
        static_cast<int>(primes.size()), dst, m.overflow_dev);
    check(cudaGetLastError(), "kernel");
}

// Without batched_fft the batch runs each message's transform with the single-message plan, so every word equals
// coefficients'. With it one plan transforms the whole batch, one launch sequence instead of count.
void GpuEncoder::coefficients_batch(const double* values, int count, double scale, const std::vector<word>& primes,
                                    word* dst, cudaStream_t stream, bool batched_fft)
{
    Impl& m = *impl_;
    const word* dp = m.device_primes(primes);
    if (count > m.batch_count)
    {
        check(cudaStreamSynchronize(stream), "sync");
        cudaFree(m.batch);
        check(cudaMalloc(&m.batch, static_cast<size_t>(count) * m.n * sizeof(cufftDoubleComplex)), "malloc");
        m.batch_count = count;
    }
    constexpr int threads = 256;
    scatter<<<dim3((m.slots + threads - 1) / threads, count), threads, 0, stream>>>(values, m.upos, m.uneg, m.slots,
                                                                                     m.n, m.batch);
    if (batched_fft)
    {
        const cufftHandle p = m.batch_plan(count);
        check(cufftSetStream(p, stream), "set stream");
        check(cufftExecZ2Z(p, m.batch, m.batch, CUFFT_FORWARD), "fft many");
    }
    else
    {
        check(cufftSetStream(m.plan, stream), "set stream");
        for (int k = 0; k < count; k++)
        {
            cufftDoubleComplex* y = m.batch + static_cast<size_t>(k) * m.n;
            check(cufftExecZ2Z(m.plan, y, y, CUFFT_FORWARD), "fft");
        }
    }
    residues<<<dim3((m.n + threads - 1) / threads, count), threads, 0, stream>>>(
        m.batch, m.n, scale / m.n, dp, m.double_residues ? m.device_inverses(primes) : nullptr,
        static_cast<int>(primes.size()), dst, m.overflow_dev);
    check(cudaGetLastError(), "kernel");
}

void GpuEncoder::set_double_residues(bool on) { impl_->double_residues = on; }

void GpuEncoder::check_overflow() const
{
    if (*static_cast<volatile int*>(impl_->overflow))
        throw std::runtime_error("gpu_encode: a plaintext coefficient reached 2^63 in magnitude (or was not finite) "
                                 "at its scale; the encode is invalid");
}

std::vector<double> GpuEncoder::slots(const word* src, double scale, const std::vector<word>& primes, cudaStream_t stream)
{
    Impl& m = *impl_;
    if (primes.empty())
        throw std::runtime_error("gpu_encode: no primes to decode");
    Crt3 c{primes[0], primes.size() > 1 ? primes[1] : 1ULL, primes.size() > 2 ? primes[2] : 1ULL, 0, 0, 0,
           static_cast<int>(std::min<size_t>(3, primes.size()))};
    if (c.count > 1)
        c.inv01 = inv_mod(c.p0, c.p1);
    if (c.count > 2)
        c.inv02 = inv_mod(c.p0, c.p2), c.inv12 = inv_mod(c.p1, c.p2);
    constexpr int threads = 256;
    twisted<<<(m.n + threads - 1) / threads, threads, 0, stream>>>(src, m.n, c, 1.0 / scale, m.buf);
    check(cufftSetStream(m.plan, stream), "set stream");
    check(cufftExecZ2Z(m.plan, m.buf, m.buf, CUFFT_INVERSE), "fft");
    gather<<<(m.slots + threads - 1) / threads, threads, 0, stream>>>(m.buf, m.upos, m.slots, m.values);
    check(cudaGetLastError(), "kernel");
    std::vector<double> out(m.slots);
    check(cudaMemcpyAsync(out.data(), m.values, m.slots * sizeof(double), cudaMemcpyDeviceToHost, stream), "copy out");
    check(cudaStreamSynchronize(stream), "sync");
    check_overflow();
    return out;
}

} // namespace heongpu::detail
