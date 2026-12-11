// Jit on Cheddar: see gpu/ws5_jit.hpp. The weights and slot maps stay on the device in the fixture's dtype. A giant
// step gathers its diagonals there, encodes them as one batch with the session's GPU encoder (one batched cuFFT plan,
// then one NTTBatch over every diagonal's limbs) into one buffer, and multiplies and sums them with the
// baby steps in one ElementWiseHandler::PAccum, the kernel behind Cheddar's own Ct x Pt product. check() confirms the
// gathered values against the host formula, the plaintext words against Backend::encode of those values from host
// memory, and the fused giant step against multiply_plain and add.
#include "ws5_jit.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ws5
{
namespace
{

using heongpu::detail::word;
using Ct = heongpu::Ct;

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

constexpr int THREADS = 256;

struct MatrixView
{
    const void* W;
    Dtype t;
    long ld;
    const int *rsrc, *csrc;
    const double *rscale, *cscale;
    int stride;
};

// gather_kernel writes diagonal first + blockIdx.y of the matrix as slot values, diagonal k at out + k * slots.
__global__ void gather_kernel(double* out, MatrixView m, int slots, int first, int baby)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y, i = first + k;
    out[static_cast<std::size_t>(k) * slots + s] =
        diag_value(m.W, m.t, m.ld, m.rsrc, m.rscale, m.csrc, m.cscale, slots - 1, m.stride, s, (i / baby) * baby,
                   i % baby);
}

template <class T> std::vector<T> download(const T* p, std::size_t count)
{
    std::vector<T> out(count);
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    cuda_check(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
    return out;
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
    heongpu::detail::Backend& b;
    int slots;
    double* vbuf = nullptr;
    std::size_t vbuf_diagonals = 0;
    // A giant step's plaintexts in NTT form: diagonal k's limbs at pbuf + k * limbs * N.
    word* pbuf = nullptr;
    std::size_t pbuf_words = 0;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> encode_events, mac_events;
    std::vector<cudaEvent_t> free_events;

    // batched: a giant step's diagonals go through one cuFFT plan and one NTTBatch launch pair instead of one FFT and
    // one NTT per diagonal (WS5_JIT_BATCHED=0 turns it off).
    const bool batched;

    explicit Impl(Session& session)
        : s(session), b(session.backend()), slots(session.slot_count()),
          batched(heongpu::detail::env_or("WS5_JIT_BATCHED", "1") != "0")
    {
    }

    ~Impl()
    {
        cudaFree(vbuf);
        cudaFree(pbuf);
        for (auto& [a, e] : encode_events)
            cudaEventDestroy(a), cudaEventDestroy(e);
        for (auto& [a, e] : mac_events)
            cudaEventDestroy(a), cudaEventDestroy(e);
        for (cudaEvent_t e : free_events)
            cudaEventDestroy(e);
    }

    cudaStream_t stream() const { return cheddar::gpu::stream(); }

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
        cudaEventRecord(t.first, stream());
        return t;
    }

    int level_of(int depth) const { return b.out_level - depth; }

    void gather(const Matrix& m, int baby, int first, int count)
    {
        if (static_cast<std::size_t>(count) > vbuf_diagonals)
        {
            cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            cudaFree(vbuf);
            cuda_check(cudaMalloc(&vbuf, static_cast<std::size_t>(count) * slots * sizeof(double)), "cudaMalloc");
            vbuf_diagonals = count;
        }
        gather_kernel<<<dim3(slots / THREADS, count), THREADS, 0, stream()>>>(vbuf, m.view(), slots, first, baby);
        cuda_check(cudaGetLastError(), "gather_kernel");
    }

    // encode_batch gathers diagonals first .. first + count - 1 and encodes them at level lvl into pbuf, returning
    // their views.
    std::vector<cheddar::DvConstView<word>> encode_batch(const Matrix& m, int baby, int first, int count, int lvl)
    {
        const std::vector<word>& primes = b.level_primes.at(lvl);
        const int words = static_cast<int>(primes.size()) * 2 * slots;
        if (static_cast<std::size_t>(count) * words > pbuf_words)
        {
            cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            cudaFree(pbuf);
            cuda_check(cudaMalloc(&pbuf, static_cast<std::size_t>(count) * words * sizeof(word)), "cudaMalloc");
            pbuf_words = static_cast<std::size_t>(count) * words;
        }
        auto timer = start_timer();
        gather(m, baby, first, count);
        b.enc->coefficients_batch(vbuf, count, b.param->GetScale(lvl), primes, pbuf, stream(), batched);
        const cheddar::NPInfo np = b.param->LevelToNP(lvl);
        if (batched)
            b.ctx->ntt_handler_.NTTBatch(pbuf, np, count, true);
        std::vector<cheddar::DvConstView<word>> out;
        for (int k = 0; k < count; k++)
        {
            cheddar::DvView<word> v(pbuf + static_cast<std::size_t>(k) * words, words);
            if (!batched)
                b.ctx->ntt_handler_.NTT(v, np, cheddar::DvConstView<word>(v), true);
            out.emplace_back(v);
        }
        cudaEventRecord(timer.second, stream());
        encode_events.push_back(timer);
        return out;
    }

    // mac returns sum_k bab[k] * pts[k], unrescaled (pending), as a sum of multiply_plain products is. The plaintexts
    // are at bab's level with that level's scale and every slot.
    CT mac(const std::vector<CT>& bab, const std::vector<cheddar::DvConstView<word>>& pts)
    {
        const Ct& c0 = *bab[0].ciphertext().ct;
        const cheddar::NPInfo np = c0.GetNP();
        const int lvl = b.level(c0);
        std::vector<std::vector<cheddar::DvConstView<word>>> cts;
        for (const CT& c : bab)
            cts.push_back(c.ciphertext().ct->ConstViewVector());
        auto out = std::make_shared<Ct>(np);
        out->SetScale(c0.GetScale() * b.param->GetScale(lvl));
        out->SetNumSlots(std::max(c0.GetNumSlots(), slots));
        auto dst = out->ViewVector();
        auto timer = start_timer();
        b.ctx->elem_handler_.PAccum(dst, np, cts, pts);
        cudaEventRecord(timer.second, stream());
        mac_events.push_back(timer);
        return s.wrap(heongpu::Raw{std::move(out), true});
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

CT Jit::settled(const CT& c) { return impl_->s.wrap(heongpu::Raw{impl_->b.resolve(c.ciphertext())}); }

CT Jit::giant_step(const Matrix& m, int baby, const std::vector<CT>& bab, int first,
                   const std::vector<const Plain*>& cached, StepCounts& counts)
{
    Impl& I = *impl_;
    const int count = static_cast<int>(bab.size()), depth = bab[0].depth();
    for (const CT& c : bab)
        if (c.depth() != depth || c.ciphertext().rescale_required())
            throw std::runtime_error("giant step baby steps at different depths or with a pending rescale");
    const bool all_cached = std::all_of(cached.begin(), cached.end(), [](const Plain* p) { return p != nullptr; });
    if (!all_cached)
    {
        counts.encoded += count;
        return I.mac(bab, I.encode_batch(m, baby, first, count, I.level_of(depth)));
    }
    std::vector<cheddar::DvConstView<word>> pts;
    for (const Plain* p : cached)
        pts.push_back(p->pt.ConstView());
    counts.cached += count;
    return I.mac(bab, pts);
}

std::vector<CT> Jit::giant_steps(const Matrix& m, int baby, const std::vector<const std::vector<CT>*>& babs, int first,
                                 const std::vector<const Plain*>& cached, StepCounts& counts)
{
    Impl& I = *impl_;
    const std::vector<CT>& b0 = *babs.at(0);
    const int count = static_cast<int>(b0.size()), depth = b0[0].depth();
    for (const std::vector<CT>* bab : babs)
        for (const CT& c : *bab)
            if (c.depth() != depth || c.ciphertext().rescale_required() || static_cast<int>(bab->size()) != count)
                throw std::runtime_error("batched giant step baby steps at different depths or counts");
    std::vector<cheddar::DvConstView<word>> pts;
    if (std::all_of(cached.begin(), cached.end(), [](const Plain* p) { return p != nullptr; }))
    {
        for (const Plain* p : cached)
            pts.push_back(p->pt.ConstView());
        counts.cached += static_cast<long>(count) * static_cast<long>(babs.size());
    }
    else
    {
        pts = I.encode_batch(m, baby, first, count, I.level_of(depth));
        counts.encoded += count;
    }
    std::vector<CT> out;
    for (const std::vector<CT>* bab : babs)
        out.push_back(I.mac(*bab, pts));
    return out;
}

Plain Jit::encode(const Matrix& m, int baby, int i, int depth)
{
    Impl& I = *impl_;
    const int lvl = I.level_of(depth);
    auto timer = I.start_timer();
    I.gather(m, baby, i, 1);
    Plain p{I.b.encode_slots(I.vbuf, lvl, true), lvl};
    cudaEventRecord(timer.second, I.stream());
    I.encode_events.push_back(timer);
    return p;
}

CheckResult Jit::check(const Matrix& m, const void* raw_host, Dtype t, long ld, const SlotMaps& maps, int baby, int first,
                       const std::vector<CT>& bab)
{
    Impl& I = *impl_;
    CheckResult r;
    const int count = static_cast<int>(bab.size()), depth = bab[0].depth(), lvl = I.level_of(depth);
    r.depths.push_back(depth);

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
    const std::vector<double> gathered = download(I.vbuf, static_cast<std::size_t>(count) * I.slots);
    for (int k = 0; k < count; k++)
        for (int sl = 0; sl < I.slots; sl++)
        {
            r.values_compared++;
            r.value_mismatches += gathered[static_cast<std::size_t>(k) * I.slots + sl] != host[k][sl];
        }

    // Plaintext words: the batch encode of the gathered diagonals against Backend::encode of the host values.
    const std::vector<cheddar::DvConstView<word>> mine = I.encode_batch(m, baby, first, count, lvl);
    std::vector<Plain> reference;
    for (int k = 0; k < count; k++)
    {
        reference.push_back({I.b.encode(host[k], lvl), lvl});
        const std::vector<word> a = download(mine[k].data(), static_cast<std::size_t>(mine[k].TotalSize()));
        const std::vector<word> c = download(reference.back().pt.mx_.data(), reference.back().pt.mx_.size());
        r.plaintext_words_compared += static_cast<long>(a.size());
        r.plaintext_word_mismatches += a.size() != c.size() ? static_cast<long>(a.size()) : 0;
        for (std::size_t w = 0; w < std::min(a.size(), c.size()); w++)
            r.plaintext_word_mismatches += a[w] != c[w];
    }

    // Ciphertext words: the fused giant step against multiply_plain and add, compared mod each limb's prime.
    CT fused = I.mac(bab, mine);
    CT unfused = I.s.wrap(I.s.operators().multiply_plain(bab[0].ciphertext(), reference[0]));
    for (int k = 1; k < count; k++)
        unfused = unfused + I.s.wrap(I.s.operators().multiply_plain(bab[k].ciphertext(), reference[k]));
    const Ct& f = *fused.ciphertext().ct;
    const Ct& u = *unfused.ciphertext().ct;
    if (!unfused.ciphertext().pending || I.b.level(f) != I.b.level(u) || f.GetScale() != u.GetScale())
        r.ciphertext_word_mismatches++;
    const std::vector<word> fw = heongpu::detail::Backend::words(f), uw = heongpu::detail::Backend::words(u);
    const std::vector<word>& primes = I.b.level_primes.at(I.b.level(f));
    const std::size_t n = static_cast<std::size_t>(I.b.param->degree_);
    r.ciphertext_word_mismatches += fw.size() != uw.size() ? static_cast<long>(fw.size()) : 0;
    for (std::size_t w = 0; w < std::min(fw.size(), uw.size()); w++)
    {
        const word p = primes.at((w / n) % primes.size());
        r.ciphertext_words_compared++;
        r.ciphertext_word_mismatches += fw[w] % p != uw[w] % p;
    }
    drain_timing();
    return r;
}

Timing Jit::drain_timing()
{
    Impl& I = *impl_;
    Timing t;
    auto drain = [&](std::vector<std::pair<cudaEvent_t, cudaEvent_t>>& events, double& total) {
        for (auto& [a, e] : events)
        {
            float ms = 0;
            cuda_check(cudaEventSynchronize(e), "cudaEventSynchronize");
            cuda_check(cudaEventElapsedTime(&ms, a, e), "cudaEventElapsedTime");
            total += ms;
            I.free_events.push_back(a);
            I.free_events.push_back(e);
        }
        events.clear();
    };
    t.batches = static_cast<long>(I.encode_events.size());
    drain(I.encode_events, t.encode_ms);
    drain(I.mac_events, t.mac_ms);
    return t;
}

std::size_t Jit::scratch_bytes() const
{
    return impl_->vbuf_diagonals * impl_->slots * sizeof(double) + impl_->pbuf_words * sizeof(word);
}

int device_count()
{
    int n = 0;
    cuda_check(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
    return n;
}

void use_device(int device) { cuda_check(cudaSetDevice(device), "cudaSetDevice"); }

std::unique_ptr<Session> peer_session(const heongpu::CKKSBootstrappingPreset& preset, const Session& primary,
                                      int devices)
{
    auto s = std::make_unique<Session>(preset, primary);
    s->synchronize();
    s->backend().share_pool(devices);
    return s;
}

CT adopt(const Session& to, const CT& c, Copied& stats) { return to.adopt(c, stats.ms, stats.bytes); }

// enable_peer_links turns on peer access between every pair of devices that has it (NVLink through NVSwitch on an
// H100 SXM node), opens the primary's pool to the others, then times a 256 MiB copy from device 0 to each device and
// back on a fresh stream.
PeerLinks enable_peer_links(const Session& primary, int devices)
{
    PeerLinks l;
    l.can_access.assign(devices, std::vector<int>(devices, 0));
    l.gbps_from_0.assign(devices, 0.0);
    l.gbps_to_0.assign(devices, 0.0);
    int current = 0;
    cuda_check(cudaGetDevice(&current), "cudaGetDevice");
    for (int a = 0; a < devices; a++)
    {
        cuda_check(cudaSetDevice(a), "cudaSetDevice");
        for (int b = 0; b < devices; b++)
        {
            if (a == b)
                continue;
            int can = 0;
            cuda_check(cudaDeviceCanAccessPeer(&can, a, b), "cudaDeviceCanAccessPeer");
            l.can_access[a][b] = can;
            if (can)
            {
                const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled)
                    cudaGetLastError();
                else
                    cuda_check(e, "cudaDeviceEnablePeerAccess");
            }
        }
    }
    cuda_check(cudaSetDevice(current), "cudaSetDevice");
    primary.backend().share_pool(devices);
    const std::size_t bytes = std::size_t(256) << 20;
    l.probe_bytes = static_cast<double>(bytes);
    std::vector<void*> buf(devices, nullptr);
    for (int d = 0; d < devices; d++)
    {
        cuda_check(cudaSetDevice(d), "cudaSetDevice");
        cuda_check(cudaMalloc(&buf[d], bytes), "cudaMalloc");
        cuda_check(cudaMemset(buf[d], 0, bytes), "cudaMemset");
    }
    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cudaStream_t st;
    cudaEvent_t a, b;
    cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto time_copy = [&](int dst, int src) {
        float best = 1e30f;
        for (int rep = 0; rep < 3; rep++)
        {
            cudaEventRecord(a, st);
            cuda_check(cudaMemcpyPeerAsync(buf[dst], dst, buf[src], src, bytes, st), "cudaMemcpyPeerAsync");
            cudaEventRecord(b, st);
            cuda_check(cudaEventSynchronize(b), "cudaEventSynchronize");
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            best = std::min(best, ms);
        }
        return static_cast<double>(bytes) / (best * 1e-3) / 1e9;
    };
    for (int d = 1; d < devices; d++)
    {
        l.gbps_from_0[d] = time_copy(d, 0);
        l.gbps_to_0[d] = time_copy(0, d);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaStreamDestroy(st);
    for (int d = 0; d < devices; d++)
    {
        cuda_check(cudaSetDevice(d), "cudaSetDevice");
        cudaFree(buf[d]);
    }
    cuda_check(cudaSetDevice(current), "cudaSetDevice");
    return l;
}

} // namespace ws5
