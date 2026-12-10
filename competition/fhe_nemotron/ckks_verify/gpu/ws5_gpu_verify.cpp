// Evaluates exported polynomial Nemotron-H blocks on CKKS ciphertexts on one NVIDIA GPU with
// HEonGPU (128-bit regular bootstrapping preset, N = 2^16, automatic rescaling), and writes the
// decrypted outputs and a JSON report. The circuits are those of ckks_verify/circuits.go; the
// refreshes sit at fixed sites, each scaled by a power of two from the fixture's refresh_bounds,
// plus a refresh of a Chebyshev argument (in [-1, 1] by calibration) that lacks the levels.
//
// Each run has four phases. prime: one pass on an all-zero token, which generates the Galois keys
// and records the depth of every weight matrix's diagonals. on-the-fly: a timed pass on the real
// token that builds and encodes every diagonal as it multiplies it. setup (offline): builds every
// diagonal on the host and encodes as many as the GPU budget holds, shallowest first. online: timed
// passes (--online-repeats) on the real token with the pre-encoded diagonals; the last one's outputs
// are decrypted. After each online block eval, its carried state (Mamba's SSM state) is refreshed
// for the next token and timed separately; both the new and the refreshed state are decrypted.
//
//   ws5_gpu_verify --mode blocks|stack --fixtures a.json[,b.json...] --out report.json
//                  --decrypted-dir DIR [--usable-levels 14] [--reserve-gb 12] [--precise-refresh 1]
//                  [--online-repeats 1]
//
// A precise refresh bootstraps the first bootstrap's residual a second time, scaled by 2^CORRECTION_LOG2 (doublings, no
// level), which cancels most of the first one's error (about 1e-5 of the range for the regular preset).
#include <heongpu/heongpu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

using json = nlohmann::json;
using Session = heongpu::HESession<heongpu::Scheme::CKKS>;
using CT = heongpu::SessionCiphertext<heongpu::Scheme::CKKS>;
using Plain = heongpu::Plaintext<heongpu::Scheme::CKKS>;
using Vec = std::vector<double>;

namespace
{

double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int next_pow2(int n)
{
    int p = 1;
    while (p < n)
        p <<= 1;
    return p;
}

int choose_baby(int d)
{
    if (d <= 2)
        return d;
    int b = next_pow2(static_cast<int>(std::lround(std::sqrt(static_cast<double>(d)))));
    while (b > d || d % b != 0)
        b >>= 1;
    return b;
}

// cheb_depth is the levels Ops::cheb takes for a degree-deg polynomial: ceil(log2(deg + 1)).
int cheb_depth(int deg)
{
    int d = 0;
    while ((1 << d) < deg + 1)
        d++;
    return d;
}

// CORRECTION_LOG2 scales the residual of a first bootstrap (|e| ~ 1e-5) into the second one's range.
constexpr int CORRECTION_LOG2 = 12;

Vec tile(const Vec& src, int period, int slots)
{
    Vec out(slots, 0.0);
    const int n = std::min<int>(src.size(), period);
    for (int base = 0; base < slots; base += period)
        std::copy(src.begin(), src.begin() + n, out.begin() + base);
    return out;
}

Vec scaled(const Vec& v, double s)
{
    Vec o(v);
    for (double& x : o)
        x *= s;
    return o;
}

double gib(double bytes) { return bytes / (1024.0 * 1024.0 * 1024.0); }

// Fixture is one exported block: the JSON manifest and its little-endian float64 tensors.
struct Fixture
{
    json meta;
    std::vector<char> bin;
    std::string name, type;

    static Fixture load(const std::string& path)
    {
        Fixture f;
        std::ifstream js(path);
        if (!js)
            throw std::runtime_error("cannot read " + path);
        js >> f.meta;
        f.name = f.meta.at("block_name");
        f.type = f.meta.at("block_type");
        std::string dir = path.substr(0, path.find_last_of('/') + 1);
        std::ifstream bs(dir + f.meta.at("weights_file").get<std::string>(), std::ios::binary);
        f.bin.assign(std::istreambuf_iterator<char>(bs), {});
        return f;
    }

    bool has(const std::string& t) const { return meta.at("tensors").contains(t); }

    Vec tensor(const std::string& t) const
    {
        const json& ref = meta.at("tensors").at(t);
        size_t off = ref.at("offset_bytes"), len = ref.at("length");
        if (off + len * 8 > bin.size())
            throw std::runtime_error(name + ": tensor " + t + " exceeds the weights file");
        Vec out(len);
        std::memcpy(out.data(), bin.data() + off, len * 8);
        return out;
    }

    double bound(const std::string& site) const { return meta.at("refresh_bounds").at(site).get<double>(); }
};

struct Counts
{
    long rotations = 0, ct_muls = 0, pt_muls = 0, cached_pt_muls = 0, const_muls = 0, encodes = 0,
         diagonal_encodes = 0, bootstraps = 0, correction_bootstraps = 0;
    double bootstrap_ms = 0, host_diag_ms = 0;

    json to_json() const
    {
        return {{"rotations", rotations},       {"ct_muls", ct_muls},
                {"pt_muls", pt_muls},           {"cached_pt_muls", cached_pt_muls},
                {"const_muls", const_muls},     {"encodes", encodes},
                {"diagonal_encodes", diagonal_encodes}, {"bootstraps", bootstraps},
                {"correction_bootstraps", correction_bootstraps},
                {"bootstrap_ms", bootstrap_ms}, {"host_diag_ms", host_diag_ms}};
    }

    Counts minus(const Counts& o) const
    {
        Counts c;
        c.rotations = rotations - o.rotations;
        c.ct_muls = ct_muls - o.ct_muls;
        c.pt_muls = pt_muls - o.pt_muls;
        c.cached_pt_muls = cached_pt_muls - o.cached_pt_muls;
        c.const_muls = const_muls - o.const_muls;
        c.encodes = encodes - o.encodes;
        c.diagonal_encodes = diagonal_encodes - o.diagonal_encodes;
        c.bootstraps = bootstraps - o.bootstraps;
        c.correction_bootstraps = correction_bootstraps - o.correction_bootstraps;
        c.bootstrap_ms = bootstrap_ms - o.bootstrap_ms;
        c.host_diag_ms = host_diag_ms - o.host_diag_ms;
        return c;
    }
};

// Diagonals are the baby-step giant-step diagonals of one row-major plaintext matrix W [d_out x d_in] for an input
// padded to in_pad and tiled, the result padded to out_pad and tiled. Diagonal g * baby + b is pre-rotated by
// -g * baby. The prime pass records the depth they multiply at; setup keeps each one encoded on the GPU or built on
// the host.
struct Diagonals
{
    std::string name;
    const Vec* W = nullptr;
    int d_out = 0, d_in = 0, in_pad = 0, out_pad = 0, num = 0, baby = 0, giants = 0;
    int depth = -1;
    std::vector<signed char> nonzero; // -1 unknown
    std::vector<Vec> host;
    std::vector<std::unique_ptr<Plain>> gpu;

    Diagonals() = default;
    Diagonals(std::string n, const Vec& w, int dout, int din, int inp, int outp)
        : name(std::move(n)), W(&w), d_out(dout), d_in(din), in_pad(inp), out_pad(outp)
    {
        if (static_cast<long>(w.size()) != static_cast<long>(d_out) * d_in)
            throw std::runtime_error(name + ": weight size mismatch");
        num = std::min(in_pad, out_pad);
        baby = choose_baby(num);
        giants = num / baby;
        nonzero.assign(num, -1);
        host.resize(num);
        gpu.resize(num);
    }

    // build writes diagonal i into diag and returns whether it has a nonzero entry.
    bool build(int i, int slots, Vec& diag) const
    {
        const int shift = (i / baby) * baby, b = i % baby;
        diag.assign(slots, 0.0);
        bool any = false;
        for (int slot = 0; slot < slots; slot++)
        {
            int row = ((slot - shift) & (slots - 1)) & (out_pad - 1);
            int col = (slot + b) & (in_pad - 1);
            double v = (row < d_out && col < d_in) ? (*W)[static_cast<size_t>(row) * d_in + col] : 0.0;
            diag[slot] = v;
            any = any || v != 0.0;
        }
        return any;
    }

    long count_nonzero() const { return std::count(nonzero.begin(), nonzero.end(), 1); }
};

// Ops wraps the session with counters, level tracking and the refresh rule.
struct Ops
{
    Session& s;
    int slots;
    bool precise;
    Counts n;
    json refreshes = json::array();
    int min_levels_left = 1 << 30;

    void track(const CT& c) { min_levels_left = std::min(min_levels_left, c.levels_left()); }

    CT enc(const Vec& v) { return s.encrypt(v); }

    CT rot(const CT& c, int k)
    {
        k = ((k % slots) + slots) % slots;
        if (k == 0)
            return c;
        n.rotations++;
        return c.rotate(k);
    }

    CT mul(const CT& a, const CT& b)
    {
        n.ct_muls++;
        CT r = a * b;
        track(r);
        return r;
    }

    CT mulv(const CT& a, const Vec& v)
    {
        n.pt_muls++;
        n.encodes++;
        CT r = a * v;
        track(r);
        return r;
    }

    CT addv(const CT& a, const Vec& v)
    {
        n.encodes++;
        return a + v;
    }

    CT mulp(const CT& a, const Plain& p)
    {
        n.cached_pt_muls++;
        CT r = s.wrap(s.operators().multiply_plain(a.ciphertext(), p));
        track(r);
        return r;
    }

    CT mulc(const CT& a, double v)
    {
        n.const_muls++;
        CT r = a * v;
        track(r);
        return r;
    }

    // Refreshed is a bootstrapped message m ~ b + e / 2^CORRECTION_LOG2, e the bootstrapped residual when present.
    struct Refreshed
    {
        CT b;
        std::unique_ptr<CT> e;
    };

    CT timed_bootstrap(const CT& c, double& ms)
    {
        s.synchronize();
        double t0 = now_ms();
        CT out = c.bootstrap();
        s.synchronize();
        ms += now_ms() - t0;
        n.bootstraps++;
        return out;
    }

    // boot bootstraps c (|c| <= 0.8). When precise, a second bootstrap of the residual (c - b) * 2^CORRECTION_LOG2
    // cancels most of the first one's error. The residual is scaled by doubling, which takes no level, so a
    // ciphertext with none left is corrected too: an uncorrected refresh of a degree-63 Chebyshev argument costs a
    // stack layer two orders of magnitude of precision.
    Refreshed boot(const CT& c, const std::string& site, const json& log2_range)
    {
        int before = c.levels_left();
        double ms = 0;
        Refreshed r{timed_bootstrap(c, ms), nullptr};
        bool corrected = precise;
        if (corrected)
        {
            CT residual = c - r.b;
            for (int i = 0; i < CORRECTION_LOG2; i++)
                residual = residual + residual;
            r.e = std::make_unique<CT>(timed_bootstrap(residual, ms));
            n.correction_bootstraps++;
        }
        n.bootstrap_ms += ms;
        refreshes.push_back({{"site", site}, {"log2_range", log2_range}, {"levels_left_before", before},
                             {"corrected", corrected}, {"ms", ms}});
        return r;
    }

    // scale returns the refreshed message times post (one level).
    CT scale(const Refreshed& r, double post)
    {
        CT out = mulc(r.b, post);
        return r.e ? out + mulc(*r.e, post * std::ldexp(1.0, -CORRECTION_LOG2)) : out;
    }

    CT scale(const Refreshed& r, const Vec& post)
    {
        CT out = mulv(r.b, post);
        return r.e ? out + mulv(*r.e, scaled(post, std::ldexp(1.0, -CORRECTION_LOG2))) : out;
    }

    // refresh bootstraps c at a named site: c * 2^-k, bootstrap, * 2^k * post, with 2^k >= 1.25 bound.
    // post folds a following constant factor into the same multiplication.
    CT refresh(const CT& c, double bound, const std::string& site, double post = 1.0)
    {
        int k = std::max(0, static_cast<int>(std::ceil(std::log2(1.25 * std::max(bound, 1e-30)))));
        double sc = std::ldexp(1.0, k);
        return scale(boot(mulc(c, 1.0 / sc), site, k), sc * post);
    }

    // ensure refreshes c (|c| <= bound) when it has fewer than levels left.
    CT ensure(const CT& c, int levels, double bound, const std::string& site)
    {
        return c.levels_left() < levels ? refresh(c, bound, "auto:" + site) : c;
    }

    // extract returns tile `tile` of r (tiles of `width` slots in periods of 4 * width) times post, spread over all
    // four tiles: one level, two rotations.
    CT extract(const Refreshed& r, int tile, int width, const Vec& post)
    {
        Vec m(slots, 0.0);
        for (int base = 0; base < slots; base += 4 * width)
            for (int j = 0; j < width; j++)
                m[base + tile * width + j] = post[j];
        CT out = scale(r, m);
        out = out + rot(out, width);
        return out + rot(out, 2 * width);
    }

    // fold adds c rotated left by stride, 2 stride, ... below span: each slot sums the span / stride slots at stride
    // `stride` from it, so over a whole period (span = period, values tiled) every slot holds its residue class's sum.
    CT fold(CT c, int stride, int span)
    {
        for (int s2 = stride; s2 < span; s2 <<= 1)
            c = c + rot(c, s2);
        return c;
    }

    // spread is fold to the right: a value reaches the span / stride slots at stride `stride` after it.
    CT spread(CT c, int stride, int span)
    {
        for (int s2 = stride; s2 < span; s2 <<= 1)
            c = c + rot(c, -s2);
        return c;
    }

    // babies returns rotations 0..baby-1 of c, hoisted.
    std::vector<CT> babies(const CT& c, const Diagonals& D)
    {
        std::vector<int> shifts;
        for (int b = 1; b < D.baby; b++)
            shifts.push_back(b);
        std::vector<CT> out{c};
        if (!shifts.empty())
        {
            std::vector<CT> r = c.rotate_hoisted(shifts);
            n.rotations += shifts.size();
            out.insert(out.end(), r.begin(), r.end());
        }
        return out;
    }

    // matvec computes W x (+ bias) from the baby steps of x: pre-encoded diagonals where setup kept them on the GPU,
    // otherwise encoded now from the host-built diagonal (built now if setup did not build it).
    CT matvec(Diagonals& D, const std::vector<CT>& bab, const Vec* bias)
    {
        if (static_cast<int>(bab.size()) != D.baby)
            throw std::runtime_error(D.name + ": baby-step count mismatch");
        const CT& x0 = bab[0];
        int depth = x0.depth() + (x0.ciphertext().rescale_required() ? 1 : 0);
        if (D.depth < 0)
            D.depth = depth;
        std::vector<std::unique_ptr<CT>> groups(D.giants);
        Vec diag;
        for (int g = 0; g < D.giants; g++)
        {
            std::unique_ptr<CT> acc;
            for (int b = 0; b < D.baby; b++)
            {
                int i = g * D.baby + b;
                if (D.nonzero[i] == 0)
                    continue;
                std::unique_ptr<CT> term;
                if (D.gpu[i] && D.depth == depth)
                    term = std::make_unique<CT>(mulp(bab[b], *D.gpu[i]));
                else
                {
                    const Vec* src = &D.host[i];
                    if (src->empty())
                    {
                        double th = now_ms();
                        D.nonzero[i] = D.build(i, slots, diag) ? 1 : 0;
                        n.host_diag_ms += now_ms() - th;
                        if (!D.nonzero[i])
                            continue;
                        src = &diag;
                    }
                    n.diagonal_encodes++;
                    term = std::make_unique<CT>(mulv(bab[b], *src));
                }
                acc = acc ? std::make_unique<CT>(*acc + *term) : std::move(term);
            }
            groups[g] = std::move(acc);
        }
        std::unique_ptr<CT> total;
        for (int g = D.giants - 1; g >= 0; g--)
        {
            if (total)
                total = std::make_unique<CT>(rot(*total, D.baby));
            if (!groups[g])
                continue;
            total = total ? std::make_unique<CT>(*total + *groups[g]) : std::move(groups[g]);
        }
        if (!total)
            throw std::runtime_error(D.name + ": matvec with an all-zero matrix");
        CT out = *total;
        for (int s2 = D.in_pad / 2; s2 >= D.out_pad; s2 >>= 1)
            out = out + rot(out, s2);
        if (bias && !bias->empty())
            out = addv(out, tile(*bias, D.out_pad, slots));
        track(out);
        return out;
    }

    // cheb evaluates sum_k c_k(slot) T_k(t) on t in [-1, 1] for each coefficient set (coeffs[k] holds one value per
    // slot), sharing T_1, T_2, T_4, ...: p = q + T_m r at the largest power of two m <= deg, since
    // T_{m+j} = 2 T_m T_j - T_{m-j}, recursively. Depth ceil(log2(deg + 1)).
    std::vector<CT> cheb_multi(const CT& t_in, const std::vector<std::vector<Vec>>& sets, const std::string& site)
    {
        int deg = static_cast<int>(sets.at(0).size()) - 1;
        if (deg < 1)
            throw std::runtime_error("cheb needs degree >= 1");
        std::map<int, CT> pw{{1, ensure(t_in, cheb_depth(deg), 1.0, site)}};
        for (int m = 2; m <= deg; m <<= 1)
        {
            CT sq = mul(pw.at(m / 2), pw.at(m / 2));
            pw.emplace(m, sq + sq - 1.0);
        }
        std::vector<CT> out;
        for (const auto& c : sets)
        {
            if (static_cast<int>(c.size()) != deg + 1)
                throw std::runtime_error(site + ": coefficient sets of different degrees");
            CT r = cheb_split(c, pw);
            track(r);
            out.push_back(r);
        }
        return out;
    }

    CT cheb_split(const std::vector<Vec>& c, const std::map<int, CT>& pw)
    {
        int deg = static_cast<int>(c.size()) - 1;
        if (deg == 1)
            return addv(mulv(pw.at(1), c[1]), c[0]);
        int m = 1;
        while (m * 2 <= deg)
            m *= 2;
        std::vector<Vec> q(c.begin(), c.begin() + m), r(c.begin() + m, c.end());
        for (int j = 1; j <= deg - m; j++)
            for (int i = 0; i < slots; i++)
            {
                r[j][i] = 2.0 * c[m + j][i];
                q[m - j][i] -= c[m + j][i];
            }
        CT high = deg == m ? mulv(pw.at(m), r[0]) : mul(pw.at(m), cheb_split(r, pw));
        return cheb_split(q, pw) + high;
    }

    CT cheb(const CT& t, const std::vector<Vec>& coeffs, const std::string& site)
    {
        return cheb_multi(t, {coeffs}, site)[0];
    }

    CT cheb_scalar(const CT& t, const Vec& c, const std::string& site)
    {
        std::vector<Vec> v;
        for (double x : c)
            v.push_back(Vec(slots, x));
        return cheb(t, v, site);
    }
};

Vec coeffs_of(const json& j) { return j.get<Vec>(); }

// A norm's inverse RMS is WS2's soft norm: a Chebyshev series in the variance v over its calibrated domain, then
// newton_steps Newton steps y <- y (3 - v y^2) / 2 = y (1.5 + (h y) y) with h = -v / 2. h y ~ -sqrt(v) / 2 keeps
// every intermediate inside the CKKS range where y^2 ~ 1 / v would not.
int newton_steps(const json& cfg) { return cfg.value("newton_steps", 0); }

CT newton_refine(Ops& o, CT y, const CT& h, int steps)
{
    for (int i = 0; i < steps; i++)
        y = o.mul(y, o.mul(o.mul(h, y), y) + 1.5);
    return y;
}

// norm_input_levels is the levels a norm's input must hold so that the norm needs no refresh inside it (a refresh
// of the Chebyshev argument or of y is ill-conditioned where v sits near the bottom of a wide domain): x^2 and the
// argument (2), the series, the Newton steps (3 each), the final product (1), plus one for the matvec that follows
// and one for the pre-scale of the refresh after it.
int norm_input_levels(const json& cfg, int deg)
{
    return 2 + cheb_depth(deg) + 3 * newton_steps(cfg) + 1 + 2;
}

// rms_norm is gain * x * inv_rms(sum(x^2)/d + eps), x tiled with period tile_size. |x| <= max_abs must keep x^2 inside
// the CKKS range (|m| < 2^19 at scale 2^40 over a 60-bit last prime).
CT rms_norm(Ops& o, const CT& x_in, double max_abs, const Vec& gain, int d, int tile_size, const json& cfg,
            const std::string& site)
{
    if (max_abs > 300.0)
        throw std::runtime_error("rms_norm input bound " + std::to_string(max_abs) + " squares outside the CKKS range");
    const Vec coeffs = coeffs_of(cfg.at("cheb_coeffs"));
    CT x = o.ensure(x_in, norm_input_levels(cfg, static_cast<int>(coeffs.size()) - 1), max_abs, site + ":norm_input");
    double eps = cfg.at("eps"), vmin = cfg.at("v_min"), vmax = cfg.at("v_max");
    double span = vmax - vmin;
    CT sum = o.fold(o.mul(x, x), 1, tile_size);
    CT t = o.mulc(sum, 2.0 / (span * d)) + (2.0 * eps - vmin - vmax) / span;
    CT inv = o.cheb_scalar(t, coeffs, site + ":norm");
    if (newton_steps(cfg) > 0)
        inv = newton_refine(o, inv, o.mulc(sum, -0.5 / d) + (-0.5 * eps), newton_steps(cfg));
    return o.mul(o.mulv(x, tile(gain, tile_size, o.slots)), inv);
}

// group_norm normalizes `groups` groups of group_size channels interleaved at stride `stride` (channel j of group g at
// slot j * stride + g), tiled with period packed_gain.size(), one inverse RMS per group. Folding a whole period at
// stride `stride` leaves each group's sum of squares in every slot of the group. x holds the true input divided by
// 2^log2_down, which keeps its square inside the CKKS range (|x| <= 16); the factor is folded back into the constants.
CT group_norm(Ops& o, const CT& x_in, const Vec& packed_gain, int groups, int group_size, int stride, const json& cfg,
              int log2_down, const std::string& site)
{
    const double up = std::ldexp(1.0, log2_down);
    int slots = o.slots, period = packed_gain.size();
    double eps = cfg.at("eps");
    auto per_slot = [&](auto value) {
        Vec v(slots, 0.0);
        for (int i = 0; i < slots; i++)
            if (i % stride < groups)
                v[i] = value(i % stride);
        return v;
    };
    int deg = static_cast<int>(cfg.at("cheb_coeffs")[0].size()) - 1;
    CT x = o.ensure(x_in, norm_input_levels(cfg, deg), 16.0, site + ":group_norm_input");
    Vec gain = tile(scaled(packed_gain, up), period, slots);
    CT sum = o.fold(o.mul(x, x), stride, period);
    const double v_per_sum = up * up / group_size; // v = v_per_sum * sum + eps
    auto lo = [&](int g) { return cfg.at("v_min")[g].get<double>(); };
    auto hi = [&](int g) { return cfg.at("v_max")[g].get<double>(); };
    std::vector<Vec> coeff;
    for (int k = 0; k <= deg; k++)
        coeff.push_back(per_slot([&](int g) { return cfg.at("cheb_coeffs")[g][k].get<double>(); }));
    CT t = o.addv(o.mulv(sum, per_slot([&](int g) { return 2.0 * v_per_sum / (hi(g) - lo(g)); })),
                  per_slot([&](int g) { return (2.0 * eps - lo(g) - hi(g)) / (hi(g) - lo(g)); }));
    CT inv = o.cheb(t, coeff, site + ":group_norm");
    if (newton_steps(cfg) > 0)
    {
        CT h = o.addv(o.mulv(sum, per_slot([&](int) { return -0.5 * v_per_sum; })),
                      per_slot([&](int) { return -0.5 * eps; }));
        inv = newton_refine(o, inv, h, newton_steps(cfg));
    }
    return o.mul(o.mulv(x, gain), inv);
}

struct Block
{
    virtual ~Block() = default;
    // encrypt_state encrypts the carried state the next pass starts from.
    virtual void encrypt_state(Ops&) {}
    virtual std::vector<CT> eval(Ops&, const std::vector<CT>&, bool refresh_input) = 0;
    // refresh_state refreshes the state the last eval left for the next token and reports it (null: no state).
    virtual json refresh_state(Ops&) { return nullptr; }
    // decrypt_states returns each carried state the last eval (and refresh) left, by name.
    virtual std::vector<std::pair<std::string, Vec>> decrypt_states(Ops&) { return {}; }
    virtual std::string mode() const = 0;
    virtual std::vector<Diagonals*> matrices() = 0;
    json phases = json::object();
};

struct MLP : Block
{
    const Fixture& f;
    int dm, di, ph, pi;
    Vec up, upb, down, downb, gain;
    Diagonals d_up, d_down;

    explicit MLP(const Fixture& fx) : f(fx)
    {
        dm = f.meta.at("hidden_size");
        di = f.meta.at("intermediate_size");
        ph = next_pow2(dm);
        pi = next_pow2(di);
        double inv = 1.0 / f.meta.at("relu2").at("bound").get<double>();
        up = scaled(f.tensor("up_proj"), inv);
        if (f.has("up_bias"))
            upb = scaled(f.tensor("up_bias"), inv);
        down = f.tensor("down_proj");
        if (f.has("down_bias"))
            downb = f.tensor("down_bias");
        gain = f.tensor("norm_weight");
        d_up = Diagonals(f.name + ":up_proj", up, di, dm, ph, pi);
        d_down = Diagonals(f.name + ":down_proj", down, dm, di, pi, ph);
    }

    std::string mode() const override { return "poly_relu2"; }
    std::vector<Diagonals*> matrices() override { return {&d_up, &d_down}; }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        CT x = refresh_input ? o.refresh(xs[0], f.bound("input"), f.name + ":input") : xs[0];
        CT normed = rms_norm(o, x, f.bound("input"), gain, dm, ph, f.meta.at("norm"), f.name);
        CT upc = o.matvec(d_up, o.babies(normed, d_up), &upb);
        CT act = o.cheb_scalar(upc, coeffs_of(f.meta.at("relu2").at("cheb_coeffs")), f.name + ":relu2");
        CT downc = o.matvec(d_down, o.babies(act, d_down), &downb);
        return {downc + x};
    }
};

// log2_range is the k of a refresh site: 2^k >= 1.25 x its calibrated max |value|.
int log2_range(double bound)
{
    return std::max(0, static_cast<int>(std::ceil(std::log2(1.25 * std::max(bound, 1e-30)))));
}

// Mamba is one Mamba-2 step in state-major packing. Every layout interleaves the n_groups groups at stride ngp.
//
// Channel layout, period chan_period, tiled over the slots: channel j of group g at slot j * ngp + g. It carries the
// z gate, x, y, the gated product y z, its group norm (a group is one residue class mod ngp) and out_proj's input.
//
// State layout: the SSM state h[g, j, n] fills nst ciphertexts. Ciphertext k holds the cw channels j = k * cw + c of
// every group at slot n * blk + c * ngp + g (cw = slots / (ngp * dsp), blk = cw * ngp), so nst = ceil(group_size / cw)
// full ciphertexts (Nemotron-3-Nano: 8 x 32 x 128 = 32768 slots, 30 ciphertexts). Block k of the channel layout
// (blk slots) is ciphertext k's slice for one n, so
//   x for ciphertext k is block k of x spread to every block (one mask, log2(chan_period / blk) rotations);
//   B and C, spread over the cw channel positions (log2(cw) rotations each), serve every ciphertext;
//   y for ciphertext k is a fold over n (log2(slots / blk) rotations), which leaves it in every block, so masking
//   block k puts it in the channel layout.
//
// One matvec writes z | x | B,C | dt into four chan_period-slot tiles of every 4 * chan_period slots: z, x and dt in
// the channel layout; in the B,C tile, B[g, q * blocks + l] (blocks = chan_period / blk) at slot l * blk + q * ngp + g
// and C at c-position pieces + q, for each of the pieces = slots / chan_period parts q of the state layout (part q:
// slots q * chan_period onward). A slot-wise convolution (identity on the z and dt tiles), one Chebyshev basis with two
// coefficient sets (gate SiLU | conv SiLU | conv SiLU | dt, and dA on the dt tile), each pre-scaled into the bootstrap
// range, and one refresh (two for poly_selective decay) produce every scan input. Static decay (WS2's P1c) takes dt
// and dA as per-head plaintext constants: the dt tile and the dA refresh drop out.
struct Mamba : Block
{
    enum Tile { Z = 0, X = 1, BC = 2, DT = 3 };

    const Fixture& f;
    int slots, dm, nh, hd, ng, ds, ck, dinner, hpg, gsize, ph;
    int ngp, cw, blk, nst, chan_period, pieces;
    int k_z, k_x, k_bc, k_dt, k_da, down;
    std::vector<int> kg;
    bool static_decay = false;
    Vec gain, wproj, proj_bias, conv_last, conv_bias, wout, gnw, d_chan, gated_scale;
    std::vector<Vec> conv_w, prev, cheb_a, cheb_b;
    // Per state ciphertext k: sel selects block k of the channel layout (times dt under static decay), block_mask
    // selects it alone, decay is static dA in the state layout. bc_mask[q] selects piece q of the B,C tile (B for
    // q < pieces, C after), times the tile's refresh scale.
    std::vector<Vec> sel, block_mask, decay, bc_mask;
    std::vector<CT> conv_prev, ssm_prev, ssm_new, ssm_refreshed;
    Diagonals d_in, d_out;

    int chan(int g, int j) const { return j * ngp + g; }
    int head(int g, int j) const { return g * hpg + j / hd; }
    // channel is the Mamba inner channel h * head_dim + p of group g's channel j.
    int channel(int g, int j) const { return g * gsize + j; }
    int bc_slot(int g, int n, bool c) const
    {
        const int blocks = chan_period / blk;
        return BC * chan_period + (n % blocks) * blk + ((c ? pieces : 0) + n / blocks) * ngp + g;
    }
    // per_chan fills the channel layout's used slots with value(g, j), tiled over `span` slots.
    template <class F> Vec per_chan(int span, F value) const
    {
        Vec v(span, 0.0);
        for (int base = 0; base < span; base += chan_period)
            for (int g = 0; g < ng; g++)
                for (int j = 0; j < gsize; j++)
                    v[base + chan(g, j)] = value(g, j);
        return v;
    }
    // chan_scale is 2^k on every used slot of one channel-layout period (an extract's post-scale).
    Vec chan_scale(int k) const { return per_chan(chan_period, [&](int, int) { return std::ldexp(1.0, k); }); }
    Vec tile_vec(const Vec& v) const { return tile(v, v.size(), slots); }
    // per_block is per_chan on block k only (state ciphertext k's channels).
    template <class F> Vec per_block(int k, F value) const
    {
        return per_chan(slots, [&](int g, int j) { return j / cw == k ? value(g, j) : 0.0; });
    }

    explicit Mamba(const Fixture& fx, int slot_count) : f(fx), slots(slot_count)
    {
        const json& m = f.meta;
        dm = m.at("hidden_size");
        nh = m.at("mamba_num_heads");
        hd = m.at("mamba_head_dim");
        ng = m.at("n_groups");
        ds = m.at("ssm_state_size");
        ck = m.at("conv_kernel");
        const json& dec = m.at("mamba_decay");
        static_decay = dec.at("mode") == "static";
        if (!static_decay && dec.at("mode") != "poly_selective")
            throw std::runtime_error("ws5_gpu_verify implements static and poly_selective decay");
        dinner = nh * hd;
        hpg = nh / ng;
        gsize = hpg * hd;
        const int conv_dim = dinner + 2 * ng * ds;
        ph = next_pow2(dm);
        ngp = next_pow2(ng);
        const int dsp = next_pow2(ds);
        if (static_cast<long>(ngp) * dsp > slots)
            throw std::runtime_error(f.name + ": one state ciphertext cannot hold every group's state indices");
        cw = slots / (ngp * dsp);
        blk = cw * ngp;
        nst = (gsize + cw - 1) / cw;
        chan_period = next_pow2(nst) * blk;
        pieces = slots / chan_period;
        if (4 * chan_period > slots || 2 * pieces > cw)
            throw std::runtime_error(f.name + ": the in_proj tiles or the B,C pieces do not fit the slots");
        const int period = 4 * chan_period;

        gain = f.tensor("norm_weight");
        Vec in_proj = f.tensor("in_proj"), convw_t = f.tensor("conv_weight"), convb_t = f.tensor("conv_bias");
        Vec dt_bias = f.tensor("dt_bias"), conv_state = f.tensor("conv_state"), D = f.tensor("D");
        Vec out_proj = f.tensor("out_proj"), gw = f.tensor("group_norm_weight");
        auto row = [&](int r) { return &in_proj[static_cast<size_t>(r) * dm]; };
        wproj.assign(static_cast<size_t>(period) * dm, 0.0);
        auto pack = [&](int slot, const double* src, double sc) {
            for (int c = 0; c < dm; c++)
                wproj[static_cast<size_t>(slot) * dm + c] = src[c] * sc;
        };
        proj_bias.assign(period, 0.0);
        const double inv_gate = 1.0 / m.at("gate_silu").at("bound").get<double>();
        std::vector<int> cslot(conv_dim); // conv channel -> slot: x in the x tile, B and C in the B,C tile
        for (int g = 0; g < ng; g++)
            for (int j = 0; j < gsize; j++)
            {
                const int ch = channel(g, j), s = chan(g, j), h = head(g, j);
                pack(Z * chan_period + s, row(ch), inv_gate);
                pack(X * chan_period + s, row(dinner + ch), 1.0);
                cslot[ch] = X * chan_period + s;
                if (static_decay)
                    continue;
                double lo = dec.at("u_min")[h], hi = dec.at("u_max")[h], span = hi - lo;
                pack(DT * chan_period + s, row(dinner + conv_dim + h), 2.0 / span);
                proj_bias[DT * chan_period + s] = (2.0 * dt_bias[h] - (hi + lo)) / span;
            }
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < ds; n++)
            {
                cslot[dinner + g * ds + n] = bc_slot(g, n, false);
                cslot[dinner + ng * ds + g * ds + n] = bc_slot(g, n, true);
                pack(bc_slot(g, n, false), row(2 * dinner + g * ds + n), 1.0);
                pack(bc_slot(g, n, true), row(2 * dinner + ng * ds + g * ds + n), 1.0);
            }
        const double inv_conv = 1.0 / m.at("conv_silu").at("bound").get<double>();
        conv_last.assign(period, 0.0);
        conv_bias.assign(period, 0.0);
        conv_w.assign(ck - 1, Vec(period, 0.0));
        prev.assign(ck - 1, Vec(period, 0.0));
        for (int j = 0; j < chan_period; j++)
            conv_last[Z * chan_period + j] = conv_last[DT * chan_period + j] = 1.0;
        for (int ch = 0; ch < conv_dim; ch++)
        {
            int s = cslot[ch];
            conv_bias[s] = convb_t[ch] * inv_conv;
            conv_last[s] = convw_t[static_cast<size_t>(ch) * ck + ck - 1] * inv_conv;
            for (int k = 0; k < ck - 1; k++)
            {
                conv_w[k][s] = convw_t[static_cast<size_t>(ch) * ck + k] * inv_conv;
                prev[k][s] = conv_state[static_cast<size_t>(k) * conv_dim + ch];
            }
        }
        // Refresh scales, folded into the coefficients: every tile reaches the bootstrap at |m| <= 0.8.
        k_z = log2_range(f.bound("z_gate"));
        k_x = log2_range(f.bound("x_act"));
        k_bc = log2_range(std::max(f.bound("b_act"), f.bound("c_act")));
        k_dt = static_decay ? 0 : log2_range(f.bound("dt"));
        k_da = static_decay ? 0 : log2_range(f.bound("dA"));
        Vec gate_c = coeffs_of(m.at("gate_silu").at("cheb_coeffs")), conv_c = coeffs_of(m.at("conv_silu").at("cheb_coeffs"));
        int deg = std::max({static_cast<int>(gate_c.size()), static_cast<int>(conv_c.size()),
                            static_decay ? 0 : static_cast<int>(dec.at("dt_cheb_coeffs")[0].size())}) - 1;
        cheb_a.assign(deg + 1, Vec(slots, 0.0));
        cheb_b.assign(deg + 1, Vec(slots, 0.0));
        auto coef = [](const Vec& c, int k) { return k < static_cast<int>(c.size()) ? c[k] : 0.0; };
        std::vector<Vec> dt_c(nh), da_c(nh);
        for (int h = 0; h < nh && !static_decay; h++)
        {
            dt_c[h] = dec.at("dt_cheb_coeffs")[h].get<Vec>();
            da_c[h] = dec.at("dA_cheb_coeffs")[h].get<Vec>();
        }
        for (int k = 0; k <= deg; k++)
            for (int base = 0; base < slots; base += period)
            {
                for (int g = 0; g < ng; g++)
                    for (int j = 0; j < gsize; j++)
                    {
                        const int s = base + chan(g, j), h = head(g, j);
                        cheb_a[k][s + Z * chan_period] = std::ldexp(coef(gate_c, k), -k_z);
                        cheb_a[k][s + X * chan_period] = std::ldexp(coef(conv_c, k), -k_x);
                        if (static_decay)
                            continue;
                        cheb_a[k][s + DT * chan_period] = std::ldexp(coef(dt_c[h], k), -k_dt);
                        cheb_b[k][s + DT * chan_period] = std::ldexp(coef(da_c[h], k), -k_da);
                    }
                for (int g = 0; g < ng; g++)
                    for (int n = 0; n < ds; n++)
                        for (bool c : {false, true})
                            cheb_a[k][base + bc_slot(g, n, c)] = std::ldexp(coef(conv_c, k), -k_bc);
            }

        // The gated product y z is refreshed with its own range per group (y z spans about 2^20 across groups, and a
        // refresh's error is a fixed fraction of the range it is scaled by), then divided by 2^down so that
        // |y z| / 2^down <= 16 for the group norm's sum of squares. CKKS noise is absolute and a plaintext constant
        // below ~2^-40 encodes as zero, so neither a small factor nor the variance constants may carry its range.
        down = std::max(0, log2_range(f.bound("gated")) - 4);
        const json& gb = m.at("refresh_bounds").at("gated_groups");
        for (int g = 0; g < ng; g++)
            kg.push_back(log2_range(gb.at(g).get<double>()));
        d_chan = per_chan(slots, [&](int g, int j) { return D[head(g, j)]; });
        gated_scale = per_chan(slots, [&](int g, int) { return std::ldexp(1.0, -kg[g]); });
        for (int k = 0; k < nst; k++)
        {
            sel.push_back(per_block(k, [&](int g, int j) {
                return static_decay ? dec.at("static_dt")[head(g, j)].get<double>() : 1.0;
            }));
            block_mask.push_back(per_block(k, [&](int, int) { return 1.0; }));
            if (!static_decay)
                continue;
            Vec da(slots, 0.0);
            for (int n = 0; n < ds; n++)
                for (int c = 0; c < cw && k * cw + c < gsize; c++)
                    for (int g = 0; g < ng; g++)
                        da[n * blk + c * ngp + g] = dec.at("static_dA")[head(g, k * cw + c)].get<double>();
            decay.push_back(da);
        }
        for (int q = 0; q < 2 * pieces; q++)
        {
            Vec mq(slots, 0.0);
            for (int g = 0; g < ng; g++)
                for (int n = 0; n < ds; n++)
                    if (n / (chan_period / blk) == q % pieces)
                        mq[bc_slot(g, n, q >= pieces)] = std::ldexp(1.0, k_bc);
            bc_mask.push_back(mq);
        }
        wout.assign(static_cast<size_t>(dm) * chan_period, 0.0);
        for (int g = 0; g < ng; g++)
            for (int j = 0; j < gsize; j++)
                for (int r = 0; r < dm; r++)
                    wout[static_cast<size_t>(r) * chan_period + chan(g, j)] =
                        out_proj[static_cast<size_t>(r) * dinner + channel(g, j)];
        gnw = per_chan(chan_period, [&](int g, int j) { return gw[channel(g, j)]; });
        d_in = Diagonals(f.name + ":in_proj", wproj, period, dm, ph, period);
        d_out = Diagonals(f.name + ":out_proj", wout, dm, chan_period, chan_period, ph);
    }

    std::string mode() const override { return static_decay ? "static_decay" : "poly_selective"; }
    std::vector<Diagonals*> matrices() override { return {&d_in, &d_out}; }

    // each_state_slot visits every state value: ciphertext k, its slot, and its index (h * head_dim + p) * d_state + n.
    template <class F> void each_state_slot(F visit) const
    {
        for (int k = 0; k < nst; k++)
            for (int n = 0; n < ds; n++)
                for (int c = 0; c < cw && k * cw + c < gsize; c++)
                    for (int g = 0; g < ng; g++)
                        visit(k, n * blk + c * ngp + g, static_cast<size_t>(channel(g, k * cw + c)) * ds + n);
    }

    void encrypt_state(Ops& o) override
    {
        conv_prev.clear();
        for (const Vec& v : prev)
            conv_prev.push_back(o.enc(tile_vec(v)));
        Vec ssm = f.tensor("ssm_state");
        std::vector<Vec> sv(nst, Vec(slots, 0.0));
        each_state_slot([&](int k, int slot, size_t i) { sv[k][slot] = ssm[i]; });
        ssm_prev.clear();
        for (const Vec& v : sv)
            ssm_prev.push_back(o.enc(v));
    }

    Vec state_values(Ops& o, const std::vector<CT>& cts) const
    {
        Vec out(static_cast<size_t>(dinner) * ds);
        std::vector<Vec> dec;
        for (const CT& c : cts)
            dec.push_back(o.s.decrypt(c));
        each_state_slot([&](int k, int slot, size_t i) { out[i] = dec[k][slot]; });
        return out;
    }

    std::vector<std::pair<std::string, Vec>> decrypt_states(Ops& o) override
    {
        std::vector<std::pair<std::string, Vec>> out{{"ssm_state", state_values(o, ssm_new)}};
        if (!ssm_refreshed.empty())
            out.emplace_back("ssm_state_refreshed", state_values(o, ssm_refreshed));
        return out;
    }

    // refresh_state refreshes every new state ciphertext, as the next token would need: the state loses a level per
    // step, so a deployment does this every few tokens (the receipt derives how many from the levels).
    json refresh_state(Ops& o) override
    {
        o.s.synchronize();
        Counts c0 = o.n;
        double t0 = now_ms();
        ssm_refreshed.clear();
        for (const CT& c : ssm_new)
            ssm_refreshed.push_back(o.refresh(c, f.bound("ssm_state"), f.name + ":ssm_state"));
        o.s.synchronize();
        double ms = now_ms() - t0;
        return {{"ms", ms}, {"ciphertexts", ssm_new.size()}, {"log2_range", log2_range(f.bound("ssm_state"))},
                {"levels_left_before", ssm_new[0].levels_left()}, {"levels_left_after", ssm_refreshed[0].levels_left()},
                {"ops", o.n.minus(c0).to_json()}};
    }

    // blocks_of spreads block k of a channel-layout ciphertext (sel[k] masks it) to every block: ciphertext k's slice.
    CT blocks_of(Ops& o, const CT& c, int k) { return o.spread(o.mulv(c, sel[k]), blk, chan_period); }

    // state_rows spreads B (first = 0) or C (first = pieces) from the B,C tile into the state layout, value [g, n] at
    // n * blk + c * ngp + g for every c: piece q rotates to part q at c-position 0, then a spread fills c.
    CT state_rows(Ops& o, const Ops::Refreshed& r, int first)
    {
        std::unique_ptr<CT> acc;
        for (int q = 0; q < pieces; q++)
        {
            CT piece = o.rot(o.scale(r, bc_mask[first + q]), BC * chan_period + (first + q) * ngp - q * chan_period);
            acc = acc ? std::make_unique<CT>(*acc + piece) : std::make_unique<CT>(piece);
        }
        return o.spread(*acc, ngp, blk);
    }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        const std::string pfx = f.name + ":";
        auto mark = [&](const char* phase, double& t, Counts& c) {
            o.s.synchronize();
            phases[std::string(phase) + "_ms"] = now_ms() - t;
            phases[std::string(phase) + "_ops"] = o.n.minus(c).to_json();
            t = now_ms();
            c = o.n;
        };
        double t = now_ms();
        Counts c0 = o.n;
        CT x = refresh_input ? o.refresh(xs[0], f.bound("input"), pfx + "input") : xs[0];
        CT normed = rms_norm(o, x, f.bound("input"), gain, dm, ph, f.meta.at("norm"), f.name);
        CT proj = o.matvec(d_in, o.babies(normed, d_in), &proj_bias);
        mark("norm_in_proj", t, c0);
        CT acc = o.mulv(proj, tile_vec(conv_last));
        for (int k = 0; k < ck - 1; k++)
            acc = acc + o.mulv(conv_prev[k], tile_vec(conv_w[k]));
        acc = o.addv(acc, tile_vec(conv_bias));
        std::vector<std::vector<Vec>> sets{cheb_a};
        if (!static_decay)
            sets.push_back(cheb_b);
        std::vector<CT> pre = o.cheb_multi(acc, sets, pfx + "act");
        phases["pre_refresh_min_levels_left"] = o.min_levels_left;

        // Refresh site: every input of the scan and of the gate, one bootstrap (static decay) or two for all.
        Ops::Refreshed ra = o.boot(pre[0], pfx + (static_decay ? "z|x|BC" : "z|x|BC|dt"),
                                   static_decay ? json::array({k_z, k_x, k_bc}) : json::array({k_z, k_x, k_bc, k_dt}));
        CT zg = o.extract(ra, Z, chan_period, chan_scale(k_z));
        CT xa = o.extract(ra, X, chan_period, chan_scale(k_x));
        CT b_rows = state_rows(o, ra, 0), c_rows = state_rows(o, ra, pieces);
        std::unique_ptr<CT> dA, dtx;
        if (static_decay)
            dtx = std::make_unique<CT>(xa);
        else
        {
            Ops::Refreshed rb = o.boot(pre[1], pfx + "dA", k_da);
            dtx = std::make_unique<CT>(o.mul(o.extract(ra, DT, chan_period, chan_scale(k_dt)), xa));
            dA = std::make_unique<CT>(o.extract(rb, DT, chan_period, chan_scale(k_da)));
        }
        mark("act", t, c0);

        // Scan, per state ciphertext k: h_k = dA h_k + (dt x)_k B, y_k = sum_n h_k C in every block; y_k times z masked
        // to block k is y z's channel block k. Masked slots keep ~1e-9 of noise and y_k is large in every block, so
        // the product is formed at natural scale and only the sum is scaled into the refresh range (2^-kg): scaling z
        // first left that noise, or a 2^-kg-sized z's own rescale noise, at full size in the range (10x the block's
        // output error on the H100 for P1c's kg <= 10, 5x for the relaxed preset's kg <= 18).
        ssm_new.clear();
        std::unique_ptr<CT> yz;
        for (int k = 0; k < nst; k++)
        {
            CT decayed = dA ? o.mul(ssm_prev[k], blocks_of(o, *dA, k)) : o.mulv(ssm_prev[k], decay[k]);
            CT state = decayed + o.mul(blocks_of(o, *dtx, k), b_rows);
            ssm_new.push_back(state);
            CT term = o.mul(o.fold(o.mul(state, c_rows), blk, slots), o.mulv(zg, block_mask[k]));
            yz = yz ? std::make_unique<CT>(*yz + term) : std::make_unique<CT>(term);
        }
        phases["ssm_state_ciphertexts"] = nst;
        phases["ssm_state_levels_left"] = ssm_new[0].levels_left();
        CT gated = o.mulv(*yz + o.mulv(o.mul(xa, zg), d_chan), gated_scale);
        mark("scan", t, c0);

        // Refresh site: y z. The refresh gives the group norm and out_proj fresh levels, so the block's output keeps two
        // for the next layer's precise refresh and the new SSM state only feeds this token's y.
        phases["gated_log2_down"] = down;
        Ops::Refreshed rg = o.boot(gated, pfx + "gated", kg);
        CT gated_in = o.scale(rg, per_chan(slots, [&](int g, int) { return std::ldexp(1.0, kg[g] - down); }));
        CT normed_g = group_norm(o, gated_in, gnw, ng, gsize, ngp, f.meta.at("group_norm"), down, f.name);
        CT branch = o.matvec(d_out, o.babies(normed_g, d_out), nullptr);
        mark("out", t, c0);
        return {branch + x};
    }
};

// Attention is one NoPE block. Prefill: seq_len tokens with causal rows. Decode: one new token whose key and value
// join an encrypted cache of the previous context's keys and values (state), one row over the whole context. One
// matvec writes q | k | v into three pa-slot tiles of every 4 * pa period, pre-scaled for one shared refresh.
struct Attention : Block
{
    const Fixture& f;
    int dm, nh, nkv, hd, seq, dpad, ph, pa, k_q, k_k, k_v;
    bool decode;
    Vec wqkv, wo;
    Diagonals d_qkv, d_o;
    std::vector<CT> k_cache, v_cache;

    explicit Attention(const Fixture& fx, int slots) : f(fx)
    {
        const json& m = f.meta;
        dm = m.at("hidden_size");
        nh = m.at("num_attention_heads");
        nkv = m.at("num_key_value_heads");
        hd = m.at("head_dim");
        seq = m.at("seq_len");
        decode = m.value("decode", false);
        double scaling = m.at("attention_scaling");
        ph = next_pow2(dm);
        dpad = next_pow2(hd);
        pa = next_pow2(nh) * dpad;
        if (4 * pa > slots)
            throw std::runtime_error(f.name + ": four " + std::to_string(pa) + "-slot tiles exceed the slots");
        k_q = log2_range(f.bound("q"));
        k_k = log2_range(f.bound("k"));
        k_v = log2_range(f.bound("v"));
        Vec q = f.tensor("q_proj"), k = f.tensor("k_proj"), v = f.tensor("v_proj"), op = f.tensor("o_proj");
        wqkv.assign(static_cast<size_t>(4 * pa) * dm, 0.0);
        wo.assign(static_cast<size_t>(dm) * pa, 0.0);
        const double sq = scaling * std::ldexp(1.0, -k_q), sk = std::ldexp(1.0, -k_k), sv = std::ldexp(1.0, -k_v);
        int rep = nh / nkv, nq = nh * hd;
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < hd; d++)
            {
                int s = h * dpad + d, kh = h / rep;
                for (int c = 0; c < dm; c++)
                {
                    wqkv[static_cast<size_t>(s) * dm + c] = q[static_cast<size_t>(h * hd + d) * dm + c] * sq;
                    wqkv[static_cast<size_t>(pa + s) * dm + c] = k[static_cast<size_t>(kh * hd + d) * dm + c] * sk;
                    wqkv[static_cast<size_t>(2 * pa + s) * dm + c] = v[static_cast<size_t>(kh * hd + d) * dm + c] * sv;
                }
                for (int r = 0; r < dm; r++)
                    wo[static_cast<size_t>(r) * pa + s] = op[static_cast<size_t>(r) * nq + h * hd + d];
            }
        d_qkv = Diagonals(f.name + ":qkv_proj", wqkv, 4 * pa, dm, ph, 4 * pa);
        d_o = Diagonals(f.name + ":o_proj", wo, dm, pa, pa, ph);
    }

    std::string mode() const override { return f.meta.at("attn").at("mode"); }
    std::vector<Diagonals*> matrices() override { return {&d_qkv, &d_o}; }

    // pack spreads one token's key or value heads [nkv * hd] over the query heads that share them.
    Vec pack(const Vec& kv, size_t row, int slots) const
    {
        Vec out(pa, 0.0);
        int rep = nh / nkv;
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < hd; d++)
                out[h * dpad + d] = kv[row * nkv * hd + (h / rep) * hd + d];
        return tile(out, pa, slots);
    }

    void encrypt_state(Ops& o) override
    {
        k_cache.clear();
        v_cache.clear();
        if (!decode)
            return;
        Vec kc = f.tensor("k_cache"), vc = f.tensor("v_cache");
        for (int j = 0; j + 1 < seq; j++)
        {
            k_cache.push_back(o.enc(pack(kc, j, o.slots)));
            v_cache.push_back(o.enc(pack(vc, j, o.slots)));
        }
    }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        const json& a = f.meta.at("attn");
        const int slots = o.slots;
        double B = a.at("logit_range_B");
        Vec score_scale(slots, 0.0), score_off(slots, 0.0), inv_scale(slots, 0.0), inv_off(slots, 0.0);
        int inv_deg = static_cast<int>(a.at("inv_cheb_coeffs")[0].size()) - 1;
        std::vector<Vec> inv_c(inv_deg + 1, Vec(slots, 0.0));
        for (int base = 0; base < slots; base += pa)
            for (int h = 0; h < nh; h++)
            {
                double lo = a.at("inv_sum_min")[h], hi = a.at("inv_sum_max")[h], zs = hi - lo;
                score_scale[base + h * dpad] = 2.0 / B;
                for (int d = 0; d < dpad; d++)
                {
                    int i = base + h * dpad + d;
                    score_off[i] = (B - 2.0 * a.at("shift_m")[h].get<double>()) / B;
                    inv_scale[i] = 2.0 / zs;
                    inv_off[i] = -(hi + lo) / zs;
                    if (d < hd)
                        for (int k = 0; k <= inv_deg; k++)
                            inv_c[k][i] = a.at("inv_cheb_coeffs")[h][k];
                }
            }
        Counts c0 = o.n;
        double t0 = now_ms();
        std::vector<CT> ins, q, k = k_cache, v = v_cache;
        Vec gain = f.tensor("norm_weight");
        for (size_t i = 0; i < xs.size(); i++)
        {
            std::string t = f.name + ":token" + std::to_string(i) + ":";
            ins.push_back(refresh_input ? o.refresh(xs[i], f.bound("input"), t + "input") : xs[i]);
            CT normed = rms_norm(o, ins[i], f.bound("input"), gain, dm, ph, f.meta.at("norm"), f.name);
            CT qkv = o.matvec(d_qkv, o.babies(normed, d_qkv), nullptr);
            Ops::Refreshed r = o.boot(qkv, t + "q|k|v", json::array({k_q, k_k, k_v}));
            q.push_back(o.extract(r, 0, pa, Vec(pa, std::ldexp(1.0, k_q))));
            k.push_back(o.extract(r, 1, pa, Vec(pa, std::ldexp(1.0, k_k))));
            v.push_back(o.extract(r, 2, pa, Vec(pa, std::ldexp(1.0, k_v))));
        }
        o.s.synchronize();
        phases["project_ms"] = now_ms() - t0;
        phases["project_ops"] = o.n.minus(c0).to_json();

        // Row r is query r against keys 0..last(r): causal in prefill, the whole context in decode.
        const int rows = static_cast<int>(q.size());
        auto last = [&](int r) { return decode ? static_cast<int>(k.size()) - 1 : r; };
        c0 = o.n;
        t0 = now_ms();
        std::vector<std::vector<CT>> w(rows), wvv(rows);
        Vec expc = coeffs_of(a.at("exp_cheb_coeffs"));
        long pairs = 0;
        for (int r = 0; r < rows; r++)
            for (int j = 0; j <= last(r); j++)
            {
                CT hs = o.fold(o.mul(q[r], k[j]), 1, dpad);
                CT t = o.addv(o.spread(o.mulv(hs, score_scale), 1, dpad), score_off);
                CT wt = o.cheb_scalar(t, expc, f.name + ":exp");
                w[r].push_back(wt);
                wvv[r].push_back(o.mul(wt, v[j]));
                pairs++;
            }
        o.s.synchronize();
        phases["pairs_ms"] = now_ms() - t0;
        phases["pairs_ops"] = o.n.minus(c0).to_json();
        phases["pairs"] = pairs;
        phases["tokens"] = rows;
        phases["context"] = static_cast<int>(k.size());

        c0 = o.n;
        t0 = now_ms();
        std::vector<CT> outs;
        for (int r = 0; r < rows; r++)
        {
            CT z = w[r][0], num = wvv[r][0];
            for (size_t j = 1; j < w[r].size(); j++)
            {
                z = z + w[r][j];
                num = num + wvv[r][j];
            }
            CT tz = o.addv(o.mulv(z, inv_scale), inv_off);
            CT invz = o.cheb(tz, inv_c, f.name + ":inv_z");
            CT ctx = o.mul(num, invz);
            CT branch = o.matvec(d_o, o.babies(ctx, d_o), nullptr);
            outs.push_back(branch + ins[r]);
        }
        o.s.synchronize();
        phases["finalize_ms"] = now_ms() - t0;
        phases["finalize_ops"] = o.n.minus(c0).to_json();
        return outs;
    }
};

std::unique_ptr<Block> make_block(const Fixture& f, int slots)
{
    if (f.type == "mlp")
        return std::make_unique<MLP>(f);
    if (f.type == "mamba")
        return std::make_unique<Mamba>(f, slots);
    if (f.type == "attention")
        return std::make_unique<Attention>(f, slots);
    throw std::runtime_error("unsupported block_type " + f.type);
}

std::vector<Vec> token_inputs(const Fixture& f, int slots)
{
    Vec in = f.tensor("input");
    int d = f.meta.at("hidden_size");
    std::vector<Vec> out;
    for (size_t i = 0; (i + 1) * d <= in.size(); i++)
        out.push_back(tile(Vec(in.begin() + i * d, in.begin() + (i + 1) * d), next_pow2(d), slots));
    return out;
}

std::vector<CT> encrypt_all(Ops& o, const std::vector<Vec>& vs)
{
    std::vector<CT> out;
    for (const Vec& v : vs)
        out.push_back(o.enc(v));
    return out;
}

void write_f64(const std::string& path, const Vec& v)
{
    std::ofstream os(path, std::ios::binary);
    os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 8));
}

Vec decrypt_tokens(Ops& o, const std::vector<CT>& cts, int d)
{
    Vec out;
    for (const CT& c : cts)
    {
        Vec dec = o.s.decrypt(c);
        out.insert(out.end(), dec.begin(), dec.begin() + d);
    }
    return out;
}

// self_check verifies the rotation direction and measures one bootstrap's error at |m| <= 0.8.
json self_check(Ops& o)
{
    Vec iota(o.slots), probe(o.slots);
    for (int i = 0; i < o.slots; i++)
    {
        iota[i] = (i % 97) / 100.0;
        probe[i] = 0.8 * std::sin(0.37 * i);
    }
    Vec r = o.s.decrypt(o.s.encrypt(iota).rotate(1));
    double rot_err = 0;
    for (int i = 0; i < o.slots; i++)
        rot_err = std::max(rot_err, std::abs(r[i] - iota[(i + 1) % o.slots]));
    if (rot_err > 1e-3)
        throw std::runtime_error("rotate(1) is not a left rotation");
    CT c = o.s.encrypt(probe);
    o.s.synchronize();
    double t0 = now_ms();
    CT b = c.bootstrap();
    o.s.synchronize();
    double ms = now_ms() - t0;
    Vec d = o.s.decrypt(b);
    double boot_err = 0;
    for (int i = 0; i < o.slots; i++)
        boot_err = std::max(boot_err, std::abs(d[i] - probe[i]));
    Vec e(o.slots, 0.25);
    CT ce = o.s.encrypt(e);
    o.s.synchronize();
    t0 = now_ms();
    const int reps = 20;
    for (int i = 0; i < reps; i++)
        (void) (ce * e);
    o.s.synchronize();
    return {{"rotate_left_max_abs_error", rot_err}, {"bootstrap_max_abs_error_at_0.8", boot_err},
            {"bootstrap_ms_first_call", ms}, {"levels_left_after_bootstrap", b.levels_left()},
            {"levels_left_fresh_encryption", c.levels_left()},
            {"encode_and_ptmul_ms_mean_of_20", (now_ms() - t0) / reps}};
}

json memory_status()
{
    size_t dev_free = 0, dev_total = 0;
    cudaMemGetInfo(&dev_free, &dev_total);
    heongpu::MemoryPool& pool = heongpu::MemoryPool::instance();
    return {{"device_free_gib", gib(dev_free)},
            {"device_total_gib", gib(dev_total)},
            {"pool_used_gib", gib(pool.get_current_device_pool_memory_usage())},
            {"pool_free_gib", gib(pool.get_free_device_pool_memory())}};
}

// setup builds every diagonal the prime pass met and keeps it encoded on the GPU, shallowest (smallest) first,
// while the budget lasts; the rest stay built on the host. Throws if a matrix was never multiplied.
json setup(Ops& o, std::vector<Diagonals*> mats, double budget_bytes)
{
    std::stable_sort(mats.begin(), mats.end(), [](const Diagonals* a, const Diagonals* b) { return a->depth > b->depth; });
    double t0 = now_ms(), build_ms = 0, encode_ms = 0, bytes = 0;
    long cached = 0, host = 0, zero = 0;
    bool full = false;
    json per = json::array();
    Vec diag;
    for (Diagonals* D : mats)
    {
        if (D->depth < 0)
            throw std::runtime_error(D->name + ": the prime pass never multiplied this matrix");
        long dc = 0, dh = 0;
        double db = 0;
        for (int i = 0; i < D->num; i++)
        {
            if (D->nonzero[i] == 0)
            {
                zero++;
                continue;
            }
            double tb = now_ms();
            bool nz = D->build(i, o.slots, diag);
            build_ms += now_ms() - tb;
            D->nonzero[i] = nz ? 1 : 0;
            if (!nz)
            {
                zero++;
                continue;
            }
            if (!full)
            {
                double te = now_ms();
                try
                {
                    auto p = std::make_unique<Plain>(o.s.encoder().encode(diag, D->depth));
                    double pb = static_cast<double>(p->size()) * sizeof(std::uint64_t);
                    if (bytes + pb <= budget_bytes)
                    {
                        bytes += pb;
                        db += pb;
                        D->gpu[i] = std::move(p);
                        dc++;
                        encode_ms += now_ms() - te;
                        continue;
                    }
                }
                catch (const std::exception&)
                {
                }
                full = true;
            }
            D->host[i] = diag;
            dh++;
        }
        cached += dc;
        host += dh;
        per.push_back({{"matrix", D->name}, {"depth", D->depth}, {"diagonals", D->num}, {"gpu_encoded", dc},
                       {"host_built", dh}, {"gpu_gib", gib(db)}});
    }
    o.s.synchronize();
    return {{"setup_ms", now_ms() - t0}, {"host_diag_build_ms", build_ms}, {"gpu_encode_ms", encode_ms},
            {"diagonals_gpu_encoded", cached}, {"diagonals_host_built", host}, {"diagonals_zero", zero},
            {"gpu_encoded_gib", gib(bytes)}, {"budget_gib", gib(budget_bytes)}, {"budget_exhausted", full},
            {"matrices", per}};
}

// Pass is one timed evaluation of a run's blocks (consecutive layers in a stack) on given inputs.
struct PassResult
{
    std::vector<std::vector<CT>> outs;
    json layers = json::array();
    double total_ms = 0;
};

// With refresh_state, each block's carried state is refreshed after its timed eval and timed on its own.
PassResult run_pass(Ops& o, Session& session, std::vector<std::unique_ptr<Block>>& blocks,
                    const std::vector<const Fixture*>& fx, const std::vector<std::vector<CT>>& inputs, bool stack,
                    bool refresh_state = false)
{
    PassResult r;
    for (size_t i = 0; i < blocks.size(); i++)
    {
        blocks[i]->encrypt_state(o);
        blocks[i]->phases = json::object();
        session.synchronize();
        Counts c0 = o.n;
        size_t r0 = o.refreshes.size();
        o.min_levels_left = 1 << 30;
        const std::vector<CT>& xs = stack && i > 0 ? r.outs.back() : inputs[stack ? 0 : i];
        double t0 = now_ms();
        r.outs.push_back(blocks[i]->eval(o, xs, stack && i > 0));
        session.synchronize();
        double ms = now_ms() - t0;
        r.total_ms += ms;
        json refs(o.refreshes.begin() + r0, o.refreshes.end());
        r.layers.push_back({{"block_name", fx[i]->name}, {"block_type", fx[i]->type}, {"mode", blocks[i]->mode()},
                            {"layer_index", fx[i]->meta.at("layer_index")}, {"eval_ms", ms},
                            {"ops", o.n.minus(c0).to_json()}, {"refreshes", refs},
                            {"min_levels_left", o.min_levels_left},
                            {"output_levels_left", r.outs.back()[0].levels_left()}, {"phases", blocks[i]->phases}});
        std::cerr << "[gpu] " << fx[i]->name << " " << ms << " ms, bootstraps " << o.n.minus(c0).bootstraps
                  << ", diagonal encodes " << o.n.minus(c0).diagonal_encodes << std::endl;
        if (!refresh_state)
            continue;
        json st = blocks[i]->refresh_state(o);
        if (!st.is_null())
            r.layers.back()["state_refresh"] = st;
    }
    return r;
}

} // namespace

int main(int argc, char* argv[])
{
    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2)
        args[argv[i]] = argv[i + 1];
    const std::string mode = args.count("--mode") ? args["--mode"] : "blocks";
    const int usable = args.count("--usable-levels") ? std::stoi(args["--usable-levels"]) : 14;
    const double reserve_gib = args.count("--reserve-gb") ? std::stod(args["--reserve-gb"]) : 12.0;
    const bool precise = !args.count("--precise-refresh") || args["--precise-refresh"] != "0";
    const int repeats = args.count("--online-repeats") ? std::max(1, std::stoi(args["--online-repeats"])) : 1;
    const std::string ddir = args.count("--decrypted-dir") ? args["--decrypted-dir"] : ".";
    std::vector<std::string> paths;
    {
        std::stringstream ss(args.at("--fixtures"));
        std::string p;
        while (std::getline(ss, p, ','))
            if (!p.empty())
                paths.push_back(p);
    }
    json report;
    try
    {
        double t0 = now_ms();
        heongpu::CKKSBootstrappingPreset preset = heongpu::CKKSBootstrappingPreset::regular(usable);
        std::vector<Fixture> fixtures;
        for (const auto& p : paths)
            fixtures.push_back(Fixture::load(p));
        Session session(preset);
        session.synchronize();
        report["keygen_ms"] = now_ms() - t0;
        Ops o{session, session.slot_count(), precise};
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        heongpu::BootstrappingLevels lv = session.bootstrapping_levels();
        report["backend"] = {{"library", "HEonGPU"},
                             {"gpu", prop.name},
                             {"preset", "regular(" + std::to_string(usable) + ")"},
                             {"log_n", std::log2(static_cast<double>(preset.poly_modulus_degree))},
                             {"slots", o.slots},
                             {"secret_hamming_weight", preset.secret_key_hamming_weight},
                             {"sparse_secret_hamming_weight", preset.sparse_secret_key_hamming_weight},
                             {"log_scale", std::log2(preset.scale)},
                             {"usable_levels", lv.usable_levels()},
                             {"precise_refresh", precise},
                             {"security", "HEonGPU regular bootstrapping preset in a sec128 context"}};
        report["self_check"] = self_check(o);

        const bool stack = mode == "stack";
        if (!stack && mode != "blocks")
            throw std::runtime_error("--mode is blocks or stack");
        // A stack is one run over all fixtures; blocks are one run per fixture, each with its own setup and budget.
        std::vector<std::vector<size_t>> runs;
        if (stack)
        {
            runs.emplace_back();
            for (size_t i = 0; i < fixtures.size(); i++)
            {
                if (fixtures[i].type == "attention")
                    throw std::runtime_error("the stack runs one token through Mamba and MLP layers; attention is "
                                             "checked per block");
                runs[0].push_back(i);
            }
        }
        else
            for (size_t i = 0; i < fixtures.size(); i++)
                runs.push_back({i});

        for (const auto& run : runs)
        {
            std::vector<std::unique_ptr<Block>> blocks;
            std::vector<const Fixture*> fx;
            std::vector<Diagonals*> mats;
            for (size_t i : run)
            {
                fx.push_back(&fixtures[i]);
                blocks.push_back(make_block(fixtures[i], o.slots));
                for (Diagonals* d : blocks.back()->matrices())
                    mats.push_back(d);
            }
            std::vector<std::vector<Vec>> plain_in;
            for (const Fixture* f : fx)
                plain_in.push_back(token_inputs(*f, o.slots));
            auto encrypt_inputs = [&](bool zero) {
                std::vector<std::vector<CT>> cts;
                for (const auto& toks : plain_in)
                    cts.push_back(zero ? encrypt_all(o, std::vector<Vec>(toks.size(), Vec(o.slots, 0.0)))
                                       : encrypt_all(o, toks));
                return cts;
            };
            json rec;
            size_t r0 = o.refreshes.size();
            double tp = now_ms();
            PassResult prime = run_pass(o, session, blocks, fx, encrypt_inputs(true), stack);
            rec["prime"] = {{"ms", now_ms() - tp}, {"note", "all-zero token; generates the Galois keys, records depths"}};
            prime.outs.clear();

            double te = now_ms();
            std::vector<std::vector<CT>> real = encrypt_inputs(false);
            session.synchronize();
            rec["input_encrypt_ms"] = now_ms() - te;
            PassResult fly = run_pass(o, session, blocks, fx, real, stack);
            rec["on_the_fly"] = {{"total_ms", fly.total_ms}, {"layers", fly.layers}};
            fly.outs.clear();

            json before = memory_status();
            double budget = std::max(0.0, (before["device_free_gib"].get<double>() + before["pool_free_gib"].get<double>() -
                                           reserve_gib)) * 1024.0 * 1024.0 * 1024.0;
            rec["setup"] = setup(o, mats, budget);
            rec["setup"]["memory_before"] = before;
            rec["setup"]["memory_after"] = memory_status();

            // The last online pass is the one recorded and decrypted; every pass's times are kept for their spread.
            PassResult online;
            rec["online_repeats"] = json::array();
            for (int rep = 0; rep < repeats; rep++)
            {
                online = run_pass(o, session, blocks, fx, real, stack, true);
                json times = json::array();
                for (const json& l : online.layers)
                {
                    json refresh_ms = l.contains("state_refresh") ? l["state_refresh"]["ms"] : json();
                    times.push_back({{"block_name", l["block_name"]}, {"eval_ms", l["eval_ms"]}, {"state_refresh_ms", refresh_ms}});
                }
                rec["online_repeats"].push_back({{"total_ms", online.total_ms}, {"layers", times}});
            }
            rec["online"] = {{"total_ms", online.total_ms}, {"layers", online.layers}};
            rec["refreshes_all_passes"] = o.refreshes.size() - r0;

            double td = now_ms();
            for (size_t i = 0; i < blocks.size(); i++)
            {
                std::string stem = ddir + "/" + (stack ? "stack_" : "") + fx[i]->name;
                write_f64(stem + ".output.f64", decrypt_tokens(o, online.outs[i], fx[i]->meta.at("hidden_size")));
                for (const auto& [name, values] : blocks[i]->decrypt_states(o))
                    write_f64(stem + "." + name + ".f64", values);
            }
            rec["decrypt_ms"] = now_ms() - td;
            rec["blocks"] = json::array();
            for (const Fixture* f : fx)
                rec["blocks"].push_back(f->name);
            report["runs"].push_back(rec);
            std::cerr << "[gpu] run " << fx[0]->name << (fx.size() > 1 ? "..." : "") << ": on-the-fly "
                      << fly.total_ms << " ms, online " << online.total_ms << " ms" << std::endl;
        }
        report["ok"] = true;
    }
    catch (const std::exception& e)
    {
        report["ok"] = false;
        report["error"] = e.what();
        std::cerr << "error: " << e.what() << std::endl;
    }
    std::ofstream(args.at("--out")) << report.dump(2) << std::endl;
    return report["ok"].get<bool>() ? 0 : 1;
}
