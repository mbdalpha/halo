// Jit for the plaintext stand-in: the weights and slot maps stay in host memory, and a giant step builds each diagonal
// with the same diag_value as the GPU and multiplies it through the stand-in's multiply_plain (so the stand-in's
// encoding and rescale noise apply per diagonal, as on the GPU).
#include "../ws5_jit.hpp"

#include <cstdlib>
#include <stdexcept>

namespace ws5
{

struct Matrix
{
    std::vector<char> W;
    Dtype t = Dtype::f64;
    long rows = 0, ld = 0;
    SlotMaps maps;
};

struct Jit::Impl
{
    Session& s;
    int slots;

    std::vector<double> values(const Matrix& m, int baby, int i) const
    {
        std::vector<double> v(slots);
#pragma omp parallel for
        for (int sl = 0; sl < slots; sl++)
            v[sl] = diag_value(m.W.data(), m.t, m.ld, m.maps.rsrc.data(), m.maps.rscale.data(), m.maps.csrc.data(),
                               m.maps.cscale.data(), slots - 1, m.maps.stride, sl, (i / baby) * baby, i % baby);
        return v;
    }
};

Jit::Jit(Session& s) : impl_(std::make_unique<Impl>(Impl{s, s.slot_count()})) {}
Jit::~Jit() = default;

std::shared_ptr<Matrix> Jit::upload(const void* raw, Dtype t, long rows, long ld, const SlotMaps& maps)
{
    auto m = std::make_shared<Matrix>();
    const char* p = static_cast<const char*>(raw);
    m->W.assign(p, p + static_cast<std::size_t>(rows) * ld * dtype_bytes(t));
    m->t = t;
    m->rows = rows;
    m->ld = ld;
    m->maps = maps;
    return m;
}

std::size_t Jit::bytes(const Matrix& m) const { return m.W.size(); }

CT Jit::settled(const CT& c) { return c; }

CT Jit::giant_step(const Matrix& m, int baby, const std::vector<CT>& bab, int first,
                   const std::vector<const Plain*>& cached, StepCounts& counts)
{
    const bool all_cached = std::all_of(cached.begin(), cached.end(), [](const Plain* p) { return p != nullptr; });
    std::unique_ptr<CT> acc;
    for (std::size_t b = 0; b < bab.size(); b++)
    {
        const Plain p = all_cached ? *cached[b] : encode(m, baby, first + static_cast<int>(b), bab[0].depth());
        CT term = impl_->s.wrap(impl_->s.operators().multiply_plain(bab[b].ciphertext(), p));
        acc = acc ? std::make_unique<CT>(*acc + term) : std::make_unique<CT>(term);
    }
    (all_cached ? counts.cached : counts.encoded) += static_cast<long>(bab.size());
    return *acc;
}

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
    return impl_->s.encoder().encode(impl_->values(m, baby, i), depth);
}

CheckResult Jit::check(const Matrix&, const void*, Dtype, long, const SlotMaps&, int, int, const std::vector<CT>& bab)
{
    CheckResult r;
    r.depths.push_back(bab[0].depth());
    return r;
}

Timing Jit::drain_timing() { return {}; }

void Jit::begin_pass() {}

void Jit::idle() {}

std::size_t Jit::scratch_bytes() const { return 0; }

// Peers of the stand-in are sessions on more CPU threads: a ciphertext is its slots, so adopt copies it as it is. The
// device count is WS5_PLAINTEXT_DEVICES (default 8), so the multi-GPU paths run on a CPU.
int device_count()
{
    const char* n = std::getenv("WS5_PLAINTEXT_DEVICES");
    return n && *n ? std::atoi(n) : 8;
}

void use_device(int device) { heongpu::current_device() = device; }

std::unique_ptr<Session> peer_session(const heongpu::CKKSBootstrappingPreset& preset, const Session&, int)
{
    return std::make_unique<Session>(preset);
}

CT adopt(const Session&, const CT& c, Copied& stats)
{
    stats.bytes = static_cast<double>(c.values().size() * sizeof(double));
    return c.adopted();
}

PeerLinks enable_peer_links(const Session&, int devices)
{
    PeerLinks l;
    l.can_access.assign(devices, std::vector<int>(devices, 0));
    l.gbps_from_0.assign(devices, 0.0);
    l.gbps_to_0.assign(devices, 0.0);
    return l;
}

} // namespace ws5
