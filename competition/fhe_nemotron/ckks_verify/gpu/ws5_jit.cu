// Jit on HEonGPU: see ws5_jit.hpp. HEonGPU encodes only from host memory, and encodes every RNS limb of the chain
// (30 for slim(14)) before dropping to the requested depth (9 limbs for an in_proj diagonal). Jit encodes from device
// memory, a giant step's diagonals in one batch, and only the limbs of the requested depth. It runs HEonGPU's own FFT
// and NTT with tables rebuilt from the context's public parameters, and a copy of its conversion kernel, and check()
// confirms the words equal HEonGPU's encoder's. The fused multiply-and-sum uses HEonGPU's modular multiply and add in
// the order multiply_plain and add apply them, so a fused giant step equals the unfused one word for word (check()).
#include "ws5_jit.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ws5
{
namespace
{

using gpuntt::Data64;
using gpuntt::Modulus64;
using gpuntt::OPERATOR_GPU_64;

void cuda_check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T> T* device_copy(const T* host, std::size_t count, std::size_t& bytes)
{
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    bytes += count * sizeof(T);
    return p;
}

constexpr int MAX_BABY = 128;
constexpr int THREADS = 256;

struct MacArgs
{
    const Data64* ct[MAX_BABY];
    const Data64* pt[MAX_BABY];
    int count;
};

struct MatrixView
{
    const void* W;
    Dtype t;
    long ld;
    const int *rsrc, *csrc;
    const double *rscale, *cscale;
    int stride;
};

// gather_kernel writes diagonal first + blockIdx.y of the matrix as complex slot values (imaginary part 0), as
// HEonGPU's double_to_complex_kernel does.
__global__ void gather_kernel(Complex64* out, MatrixView m, int slots, int first, int baby)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y, i = first + k;
    const double v =
        diag_value(m.W, m.t, m.ld, m.rsrc, m.rscale, m.csrc, m.cscale, slots - 1, m.stride, s, (i / baby) * baby, i % baby);
    out[static_cast<std::size_t>(k) * slots + s] = Complex64(v, 0.0);
}

// conversion_kernel is HEonGPU's encode_kernel_ckks_conversion for message blockIdx.y of a batch, writing its first
// `limbs` RNS limbs (the limbs mod_drop keeps).
__global__ void conversion_kernel(Data64* plaintext, const Complex64* message, const Modulus64* modulus, int limbs,
                                  double two_pow_64, const int* reverse_order, int n_power)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    plaintext += (static_cast<std::size_t>(blockIdx.y) * limbs) << n_power;
    message += static_cast<std::size_t>(blockIdx.y) << (n_power - 1);
    const Complex64 partial = message[reverse_order[idx]];
    const int offset = 1 << (n_power - 1);
    const double parts[2] = {partial.real(), partial.imag()};
    for (int h = 0; h < 2; h++)
    {
        double coeff_double = round(parts[h]);
        const bool is_negative = signbit(coeff_double);
        coeff_double = fabs(coeff_double);
        Data64 coeff[2] = {static_cast<std::uint64_t>(fmod(coeff_double, two_pow_64)),
                           static_cast<std::uint64_t>(coeff_double / two_pow_64)};
        for (int i = 0; i < limbs; i++)
        {
            const Data64 r = OPERATOR_GPU_64::reduce(coeff, modulus[i]);
            plaintext[idx + h * offset + (i << n_power)] =
                is_negative ? OPERATOR_GPU_64::sub(modulus[i].value, r, modulus[i]) : r;
        }
    }
}

// mac_kernel writes sum_b ct_b * pt_b over both polynomials of a ciphertext with `limbs` limbs, as multiply_plain
// (cipherplain_multiplication_kernel) and add (addition) compute each term and partial sum.
__global__ void mac_kernel(Data64* out, MacArgs a, const Modulus64* modulus, int n_power, int limbs)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    const Modulus64 q = modulus[y];
    const std::size_t p = idx + (static_cast<std::size_t>(y) << n_power);
    const std::size_t second = static_cast<std::size_t>(limbs) << n_power;
    Data64 acc0 = 0, acc1 = 0;
    for (int b = 0; b < a.count; b++)
    {
        const Data64 pt = a.pt[b][p];
        acc0 = OPERATOR_GPU_64::add(acc0, OPERATOR_GPU_64::mult(a.ct[b][p], pt, q), q);
        acc1 = OPERATOR_GPU_64::add(acc1, OPERATOR_GPU_64::mult(a.ct[b][p + second], pt, q), q);
    }
    out[p] = acc0;
    out[p + second] = acc1;
}

} // namespace

struct Matrix
{
    void* W = nullptr;
    Dtype t = Dtype::f64;
    long rows = 0, ld = 0;
    int *rsrc = nullptr, *csrc = nullptr;
    double *rscale = nullptr, *cscale = nullptr;
    int stride = 1;
    std::size_t bytes = 0;

    MatrixView view() const { return {W, t, ld, rsrc, csrc, rscale, cscale, stride}; }

    ~Matrix()
    {
        for (void* p : {W, static_cast<void*>(rsrc), static_cast<void*>(csrc), static_cast<void*>(rscale),
                        static_cast<void*>(cscale)})
            cudaFree(p);
    }
};

struct Jit::Impl
{
    Session& s;
    cudaStream_t stream;
    int n, n_power, slots, log_slots, q_size;
    double two_pow_64 = std::pow(2.0, 64);
    Modulus64* modulus = nullptr;
    Data64* ntt_table = nullptr;
    Complex64* ifft_roots = nullptr;
    int* reverse_order = nullptr;
    Complex64* cbuf = nullptr;
    Data64* pbuf = nullptr;
    std::size_t cbuf_diagonals = 0, pbuf_words = 0, table_bytes = 0;
    std::map<int, Plain> templates;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> encode_events, mac_events;
    std::vector<cudaEvent_t> free_events;

    explicit Impl(Session& session) : s(session), stream(session.stream())
    {
        auto ctx = s.context();
        n = ctx->get_poly_modulus_degree();
        n_power = ctx->get_log_poly_modulus_degree();
        q_size = ctx->get_ciphertext_modulus_count();
        slots = n / 2;
        log_slots = n_power - 1;
        std::vector<Modulus64> primes = ctx->get_key_modulus();
        primes.resize(q_size);
        modulus = device_copy(primes.data(), primes.size(), table_bytes);
        const std::vector<Data64> table =
            heongpu::generate_ntt_table(heongpu::generate_primitive_root_of_unity(n, primes), primes, n_power);
        ntt_table = device_copy(table.data(), table.size(), table_bytes);

        // The inverse special-FFT roots and the bit-reversal order, as HEEncoder<Scheme::CKKS>'s constructor builds them.
        const int fft_length = n * 2;
        const Complex64 special_root =
            static_cast<Complex64>(2.0) * static_cast<Complex64>(M_PI) / static_cast<Complex64>(fft_length);
        const Complex64 j(0.0, 1.0), one(1.0);
        std::vector<Complex64> inverse_roots(fft_length);
        for (int i = 0; i < fft_length; i++)
            inverse_roots[i] = one / complex_arithmetic::exp(j * static_cast<Complex64>(i) * special_root);
        std::vector<int> rot_group{1};
        for (int i = 1; i < slots; i++)
            rot_group.push_back((5 * rot_group[i - 1]) % fft_length);
        std::vector<Complex64> ordered(slots, Complex64(0));
        for (int logm = log_slots; logm > 0; logm--)
        {
            const int idx_mod = 1 << (logm + 2), gap = fft_length / idx_mod, offset = 1 << (logm - 1);
            for (int i = 0; i < (1 << (logm - 1)); ++i)
                ordered[offset + i] = inverse_roots[(rot_group[i] % idx_mod) * gap];
        }
        ifft_roots = device_copy(ordered.data(), ordered.size(), table_bytes);
        std::vector<int> order(slots);
        for (int i = 0; i < slots; i++)
            order[i] = gpuntt::bitreverse(i, log_slots);
        reverse_order = device_copy(order.data(), order.size(), table_bytes);
    }

    ~Impl()
    {
        for (void* p : {static_cast<void*>(modulus), static_cast<void*>(ntt_table), static_cast<void*>(ifft_roots),
                        static_cast<void*>(reverse_order), static_cast<void*>(cbuf), static_cast<void*>(pbuf)})
            cudaFree(p);
        for (auto& [a, b] : encode_events)
            cudaEventDestroy(a), cudaEventDestroy(b);
        for (auto& [a, b] : mac_events)
            cudaEventDestroy(a), cudaEventDestroy(b);
        for (cudaEvent_t e : free_events)
            cudaEventDestroy(e);
    }

    cudaEvent_t event()
    {
        if (free_events.empty())
        {
            cudaEvent_t e;
            cuda_check(cudaEventCreate(&e), "cudaEventCreate");
            return e;
        }
        cudaEvent_t e = free_events.back();
        free_events.pop_back();
        return e;
    }

    std::pair<cudaEvent_t, cudaEvent_t> start_timer()
    {
        std::pair<cudaEvent_t, cudaEvent_t> t{event(), event()};
        cudaEventRecord(t.first, stream);
        return t;
    }

    void reserve(int count, int limbs)
    {
        if (static_cast<std::size_t>(count) > cbuf_diagonals)
        {
            cudaFree(cbuf);
            cuda_check(cudaMalloc(&cbuf, static_cast<std::size_t>(count) * slots * sizeof(Complex64)), "cudaMalloc");
            cbuf_diagonals = count;
        }
        const std::size_t words = static_cast<std::size_t>(count) * limbs * n;
        if (words > pbuf_words)
        {
            cudaFree(pbuf);
            cuda_check(cudaMalloc(&pbuf, words * sizeof(Data64)), "cudaMalloc");
            pbuf_words = words;
        }
    }

    void gather(const Matrix& m, int baby, int first, int count)
    {
        gather_kernel<<<dim3(slots / THREADS, count), THREADS, 0, stream>>>(cbuf, m.view(), slots, first, baby);
        cuda_check(cudaGetLastError(), "gather_kernel");
    }

    // transform encodes the gathered messages in cbuf into pbuf at depth: diagonal k's limbs at k * limbs * n.
    void transform(int count, int depth)
    {
        const int limbs = q_size - depth;
        const double scale = s.context()->get_level_scale(q_size - 1 - depth);
        gpufft::fft_configuration<Float64> cfg_ifft{};
        cfg_ifft.n_power = log_slots;
        cfg_ifft.fft_type = gpufft::type::INVERSE;
        cfg_ifft.mod_inverse = Complex64(scale / static_cast<double>(slots), 0.0);
        cfg_ifft.stream = stream;
        gpufft::GPU_Special_FFT(cbuf, ifft_roots, cfg_ifft, count);
        conversion_kernel<<<dim3(slots / THREADS, count), THREADS, 0, stream>>>(pbuf, cbuf, modulus, limbs, two_pow_64,
                                                                                reverse_order, n_power);
        cuda_check(cudaGetLastError(), "conversion_kernel");
        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {.n_power = n_power,
                                                         .ntt_type = gpuntt::FORWARD,
                                                         .ntt_layout = gpuntt::PerPolynomial,
                                                         .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
                                                         .stream = stream};
        gpuntt::GPU_NTT_Inplace(pbuf, ntt_table, modulus, cfg_ntt, count * limbs, limbs);
    }

    void encode_batch(const Matrix& m, int baby, int first, int count, int depth)
    {
        reserve(count, q_size - depth);
        auto timer = start_timer();
        gather(m, baby, first, count);
        transform(count, depth);
        cudaEventRecord(timer.second, stream);
        encode_events.push_back(timer);
    }

    const Plain& template_at(int depth)
    {
        auto it = templates.find(depth);
        if (it == templates.end())
            it = templates.emplace(depth, s.encoder().encode(std::vector<double>(slots, 0.0), depth)).first;
        return it->second;
    }

    // mac returns sum_b bab[b] * pts[b]: a product of bab[0] with a plaintext of its depth gives the result its scale,
    // depth and pending rescale, and the fused kernel overwrites its words.
    CT mac(const std::vector<CT>& bab, const std::vector<const Data64*>& pts)
    {
        const int depth = bab[0].depth(), limbs = q_size - depth;
        CT out = s.wrap(s.operators().multiply_plain(bab[0].ciphertext(), template_at(depth)));
        MacArgs a{};
        a.count = static_cast<int>(bab.size());
        for (int b = 0; b < a.count; b++)
        {
            a.ct[b] = bab[b].ciphertext().data();
            a.pt[b] = pts[b];
        }
        auto timer = start_timer();
        mac_kernel<<<dim3(n / THREADS, limbs), THREADS, 0, stream>>>(out.ciphertext().data(), a, modulus, n_power, limbs);
        cuda_check(cudaGetLastError(), "mac_kernel");
        cudaEventRecord(timer.second, stream);
        mac_events.push_back(timer);
        return out;
    }

    std::vector<Data64> download(const Data64* p, std::size_t words)
    {
        std::vector<Data64> out(words);
        cuda_check(cudaMemcpy(out.data(), p, words * sizeof(Data64), cudaMemcpyDeviceToHost), "cudaMemcpy");
        return out;
    }
};

Jit::Jit(Session& s) : impl_(std::make_unique<Impl>(s)) {}
Jit::~Jit() = default;

std::shared_ptr<Matrix> Jit::upload(const void* raw, Dtype t, long rows, long ld, const SlotMaps& maps)
{
    auto m = std::make_shared<Matrix>();
    m->t = t;
    m->rows = rows;
    m->ld = ld;
    m->stride = maps.stride;
    m->W = device_copy(static_cast<const char*>(raw), static_cast<std::size_t>(rows) * ld * dtype_bytes(t), m->bytes);
    m->rsrc = device_copy(maps.rsrc.data(), maps.rsrc.size(), m->bytes);
    m->csrc = device_copy(maps.csrc.data(), maps.csrc.size(), m->bytes);
    m->rscale = device_copy(maps.rscale.data(), maps.rscale.size(), m->bytes);
    m->cscale = device_copy(maps.cscale.data(), maps.cscale.size(), m->bytes);
    return m;
}

std::size_t Jit::bytes(const Matrix& m) const { return m.bytes; }

CT Jit::settled(const CT& c)
{
    if (!c.ciphertext().rescale_required())
        return c;
    heongpu::Ciphertext<heongpu::Scheme::CKKS> r = c.ciphertext();
    impl_->s.operators().rescale_inplace(r);
    return impl_->s.wrap(std::move(r));
}

CT Jit::giant_step(const Matrix& m, int baby, const std::vector<CT>& bab, int first,
                   const std::vector<const Plain*>& cached, StepCounts& counts)
{
    Impl& I = *impl_;
    const int count = static_cast<int>(bab.size()), depth = bab[0].depth(), limbs = I.q_size - depth;
    if (count > MAX_BABY)
        throw std::runtime_error("giant step of " + std::to_string(count) + " diagonals exceeds MAX_BABY");
    for (const CT& c : bab)
        if (c.depth() != depth || c.ciphertext().rescale_required())
            throw std::runtime_error("giant step baby steps at different depths or with a pending rescale");
    const bool all_cached = std::all_of(cached.begin(), cached.end(), [](const Plain* p) { return p != nullptr; });
    std::vector<const Data64*> pts(count);
    if (all_cached)
    {
        for (int b = 0; b < count; b++)
            pts[b] = cached[b]->data();
        counts.cached += count;
    }
    else
    {
        I.encode_batch(m, baby, first, count, depth);
        for (int b = 0; b < count; b++)
            pts[b] = I.pbuf + static_cast<std::size_t>(b) * limbs * I.n;
        counts.encoded += count;
    }
    return I.mac(bab, pts);
}

// giant_steps on HEonGPU runs giant_step per user (the verifier's batched runs are measured on Cheddar).
std::vector<CT> Jit::giant_steps(const Matrix& m, int baby, const std::vector<const std::vector<CT>*>& babs, int first,
                                 const std::vector<const Plain*>& cached, StepCounts& counts)
{
    std::vector<CT> out;
    for (const std::vector<CT>* bab : babs)
        out.push_back(giant_step(m, baby, *bab, first, cached, counts));
    return out;
}

Plain Jit::encode(const Matrix& m, int baby, int i, int depth)
{
    Impl& I = *impl_;
    I.encode_batch(m, baby, i, 1, depth);
    Plain p = I.template_at(depth);
    cuda_check(cudaMemcpyAsync(p.data(), I.pbuf, static_cast<std::size_t>(I.q_size - depth) * I.n * sizeof(Data64),
                               cudaMemcpyDeviceToDevice, I.stream),
               "cudaMemcpyAsync");
    return p;
}

CheckResult Jit::check(const Matrix& m, const void* raw_host, Dtype t, long ld, const SlotMaps& maps, int baby, int first,
                       const std::vector<CT>& bab)
{
    Impl& I = *impl_;
    CheckResult r;
    const int count = static_cast<int>(bab.size()), depth = bab[0].depth(), limbs = I.q_size - depth;
    const std::size_t words = static_cast<std::size_t>(limbs) * I.n;
    r.depths.push_back(depth);
    I.reserve(count, limbs);

    // Diagonal values: the device gather against the host formula on the host copy of the weights.
    std::vector<std::vector<double>> host(count, std::vector<double>(I.slots));
    for (int k = 0; k < count; k++)
    {
        const int i = first + k;
        for (int sl = 0; sl < I.slots; sl++)
            host[k][sl] = diag_value(raw_host, t, ld, maps.rsrc.data(), maps.rscale.data(), maps.csrc.data(),
                                     maps.cscale.data(), I.slots - 1, maps.stride, sl, (i / baby) * baby, i % baby);
    }
    I.gather(m, baby, first, count);
    std::vector<Complex64> gathered(static_cast<std::size_t>(count) * I.slots);
    cuda_check(cudaMemcpy(gathered.data(), I.cbuf, gathered.size() * sizeof(Complex64), cudaMemcpyDeviceToHost),
               "cudaMemcpy");
    for (int k = 0; k < count; k++)
        for (int sl = 0; sl < I.slots; sl++)
        {
            const Complex64 g = gathered[static_cast<std::size_t>(k) * I.slots + sl];
            r.values_compared++;
            r.value_mismatches += g.real() != host[k][sl] || g.imag() != 0.0;
        }

    // Plaintext words: the batched device encode against HEonGPU's encoder at the same depth.
    I.transform(count, depth);
    const std::vector<Data64> mine = I.download(I.pbuf, words * count);
    std::vector<Plain> reference;
    for (int k = 0; k < count; k++)
    {
        reference.push_back(I.s.encoder().encode(host[k], depth));
        const std::vector<Data64> theirs = I.download(reference.back().data(), words);
        for (std::size_t w = 0; w < words; w++)
        {
            r.plaintext_words_compared++;
            r.plaintext_word_mismatches += mine[k * words + w] != theirs[w];
        }
    }

    // Ciphertext words: the fused giant step against multiply_plain and add.
    std::vector<const Data64*> pts(count);
    for (int k = 0; k < count; k++)
        pts[k] = I.pbuf + static_cast<std::size_t>(k) * words;
    CT fused = I.mac(bab, pts);
    CT unfused = I.s.wrap(I.s.operators().multiply_plain(bab[0].ciphertext(), reference[0]));
    for (int k = 1; k < count; k++)
        unfused = unfused + I.s.wrap(I.s.operators().multiply_plain(bab[k].ciphertext(), reference[k]));
    I.s.synchronize();
    if (fused.depth() != unfused.depth() || fused.ciphertext().scale() != unfused.ciphertext().scale())
        r.ciphertext_word_mismatches++;
    const std::vector<Data64> a = I.download(fused.ciphertext().data(), 2 * words);
    const std::vector<Data64> b = I.download(unfused.ciphertext().data(), 2 * words);
    for (std::size_t w = 0; w < 2 * words; w++)
    {
        r.ciphertext_words_compared++;
        r.ciphertext_word_mismatches += a[w] != b[w];
    }
    drain_timing();
    return r;
}

Timing Jit::drain_timing()
{
    Impl& I = *impl_;
    Timing t;
    auto drain = [&](std::vector<std::pair<cudaEvent_t, cudaEvent_t>>& events, double& total) {
        for (auto& [a, b] : events)
        {
            float ms = 0;
            cuda_check(cudaEventSynchronize(b), "cudaEventSynchronize");
            cuda_check(cudaEventElapsedTime(&ms, a, b), "cudaEventElapsedTime");
            total += ms;
            I.free_events.push_back(a);
            I.free_events.push_back(b);
        }
        events.clear();
    };
    t.batches = static_cast<long>(I.encode_events.size());
    drain(I.encode_events, t.encode_ms);
    drain(I.mac_events, t.mac_ms);
    return t;
}

// HEonGPU has no prefetch (Cheddar's, cheddar/session/ws5_jit.cu), so pass marks and idle hints do nothing.
void Jit::begin_pass() {}

void Jit::idle() {}

std::size_t Jit::scratch_bytes() const
{
    const Impl& I = *impl_;
    return I.table_bytes + I.cbuf_diagonals * I.slots * sizeof(Complex64) + I.pbuf_words * sizeof(Data64);
}

// HEonGPU runs on one GPU: the verifier's peer sessions are Cheddar's (cheddar/session/ws5_jit.cu).
int device_count() { return 1; }

void use_device(int device)
{
    if (device != 0)
        throw std::runtime_error("the HEonGPU verifier runs on one GPU");
}

std::unique_ptr<Session> peer_session(const heongpu::CKKSBootstrappingPreset&, const Session&, int)
{
    throw std::runtime_error("the HEonGPU verifier runs on one GPU");
}

CT adopt(const Session&, const CT&, Copied&) { throw std::runtime_error("the HEonGPU verifier runs on one GPU"); }

PeerLinks enable_peer_links(const Session&, int devices)
{
    PeerLinks l;
    l.can_access.assign(devices, std::vector<int>(devices, 0));
    l.gbps_from_0.assign(devices, 0.0);
    l.gbps_to_0.assign(devices, 0.0);
    return l;
}

} // namespace ws5
