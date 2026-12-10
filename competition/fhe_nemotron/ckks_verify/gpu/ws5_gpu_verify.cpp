// Evaluates exported polynomial Nemotron-H blocks on CKKS ciphertexts on one NVIDIA GPU with
// HEonGPU (128-bit regular or slim bootstrapping preset, N = 2^16, automatic rescaling), and writes
// the decrypted outputs and a JSON report. The circuits are those of ckks_verify/circuits.go; the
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
//                  --decrypted-dir DIR [--preset regular|slim] [--usable-levels 14] [--reserve-gb 12]
//                  [--correct-sites POLICY[;POLICY...]] [--online-repeats 1]
//
// A precise refresh bootstraps the first bootstrap's residual a second time, scaled by 2^CORRECTION_LOG2 (doublings, no
// level), which cancels most of the first one's error (about 1e-5 of the range for the regular preset). The correction
// policy (see Corrections) names the sites that get one. Each policy after the first runs one more online pass whose
// outputs are decrypted under DIR/variant<i>.
#include <heongpu/heongpu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

// A session header other than HEonGPU's (cheddar/session) names its library and may add backend details.
#ifndef WS5_LIBRARY
#define WS5_LIBRARY "HEonGPU"
#endif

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

// OUTPUT_LEVELS is what a block's output keeps when nothing else bounds it: the next layer's input refresh needs one
// for its pre-scale and two for the slim cubic pre-correction.
constexpr int OUTPUT_LEVELS = 3;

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

// A Layout maps each slot to the index of the vector entry it holds, -1 for none.
using Layout = std::vector<int>;

// tiled_layout: entry slot mod period, for the first n of each period.
Layout tiled_layout(int slots, int period, int n)
{
    Layout l(slots);
    for (int s = 0; s < slots; s++)
        l[s] = s % period < n ? s % period : -1;
    return l;
}

// replicated_layout: block t of `block` slots holds chunk t (entries t * m to t * m + m - 1) in each of its m-slot
// sub-blocks, for a vector of (slots / block) * m entries, the first n of them used.
Layout replicated_layout(int slots, int block, int m, int n)
{
    Layout l(slots);
    for (int s = 0; s < slots; s++)
    {
        int i = (s / block) * m + s % m;
        l[s] = i < n ? i : -1;
    }
    return l;
}

// rotated_copies_layout: a period-p tiling whose copy c (slots c * p onward) is rotated left by c * m.
Layout rotated_copies_layout(int slots, int p, int m, int n)
{
    Layout l(slots);
    for (int s = 0; s < slots; s++)
    {
        int i = (s % p + (s / p) * m) % p;
        l[s] = i < n ? i : -1;
    }
    return l;
}

// Diagonals are the baby-step giant-step diagonals of one row-major plaintext matrix W [d_out x d_in] between two
// layouts: before its giant-step pre-rotation by -g * baby, diagonal i = g * baby + b holds W[rows[s], cols[s + i]] at
// slot s, so summing the num products of the input's rotations by i leaves at each slot a partial dot product of row
// rows[s]. A fold at fold_stride up to fold_span (none when 0) then sums each row's partials. tiled() is the classic
// layout: the input tiled with period in_pad, the output with out_pad, min(in_pad, out_pad) diagonals, so a matrix
// wider than its output tile multiplies each weight several times; replicated input layouts need in_pad * out_pad /
// slots. The prime pass records the depth they multiply at; setup keeps each one encoded on the GPU or built on the
// host.
struct Diagonals
{
    std::string name;
    const Vec* W = nullptr;
    int d_out = 0, d_in = 0, num = 0, baby = 0, giants = 0, fold_stride = 0, fold_span = 0;
    Layout rows, cols;
    int depth = -1;
    std::vector<signed char> nonzero; // -1 unknown
    std::vector<Vec> host;
    std::vector<std::unique_ptr<Plain>> gpu;

    Diagonals() = default;
    Diagonals(std::string n, const Vec& w, int dout, int din, Layout r, Layout c, int count, int fstride, int fspan)
        : name(std::move(n)), W(&w), d_out(dout), d_in(din), num(count), fold_stride(fstride), fold_span(fspan),
          rows(std::move(r)), cols(std::move(c))
    {
        if (static_cast<long>(w.size()) != static_cast<long>(d_out) * d_in)
            throw std::runtime_error(name + ": weight size mismatch");
        baby = choose_baby(num);
        giants = num / baby;
        nonzero.assign(num, -1);
        host.resize(num);
        gpu.resize(num);
    }

    static Diagonals tiled(std::string n, const Vec& w, int dout, int din, int in_pad, int out_pad, int slots)
    {
        return Diagonals(std::move(n), w, dout, din, tiled_layout(slots, out_pad, dout),
                         tiled_layout(slots, in_pad, din), std::min(in_pad, out_pad), in_pad > out_pad ? out_pad : 0,
                         in_pad > out_pad ? in_pad : 0);
    }

    // covers checks that after the fold every slot (sampled every `step`) holds the whole dot product of one row: the
    // folded partials share their row and see every column once.
    bool covers(int step = 7) const
    {
        const int slots = static_cast<int>(rows.size());
        const int parts = fold_stride ? fold_span / fold_stride : 1;
        std::vector<int> seen(d_in);
        for (int s0 = 0; s0 < slots; s0 += step)
        {
            std::fill(seen.begin(), seen.end(), 0);
            const int row = rows[s0];
            for (int k = 0; k < parts; k++)
            {
                const int s = (s0 + k * fold_stride) % slots;
                if (rows[s] != row)
                    return false;
                for (int i = 0; i < num; i++)
                    if (int c = cols[(s + i) % slots]; c >= 0)
                        seen[c]++;
            }
            if (row >= 0 && std::any_of(seen.begin(), seen.end(), [](int v) { return v != 1; }))
                return false;
        }
        return true;
    }

    // pack_out lays a vector indexed like W's rows (a bias) out in the output layout.
    Vec pack_out(const Vec& v) const
    {
        Vec out(rows.size(), 0.0);
        for (size_t s = 0; s < rows.size(); s++)
            if (rows[s] >= 0 && rows[s] < static_cast<int>(v.size()))
                out[s] = v[rows[s]];
        return out;
    }

    // build writes diagonal i into diag and returns whether it has a nonzero entry.
    bool build(int i, int slots, Vec& diag) const
    {
        const int shift = (i / baby) * baby, b = i % baby;
        diag.assign(slots, 0.0);
        bool any = false;
        for (int slot = 0; slot < slots; slot++)
        {
            int row = rows[(slot - shift) & (slots - 1)], col = cols[(slot + b) & (slots - 1)];
            double v = (row >= 0 && col >= 0) ? (*W)[static_cast<size_t>(row) * d_in + col] : 0.0;
            diag[slot] = v;
            any = any || v != 0.0;
        }
        return any;
    }

    // build_many builds diagonals first .. first + count - 1 on every host thread; an all-zero one comes back empty.
    void build_many(int first, int count, int slots, std::vector<Vec>& out) const
    {
        out.resize(count);
#pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < count; k++)
            if (!build(first + k, slots, out[k]))
                out[k].clear();
    }
};

// log2_range is the k of a refresh site: 2^k >= 1.25 x its calibrated max |value|, so it bootstraps at |m| <= 0.8.
int log2_range(double bound)
{
    return std::max(0, static_cast<int>(std::ceil(std::log2(1.25 * std::max(bound, 1e-30)))));
}

// Corrections names the refresh sites whose bootstrap is corrected (precise), by kind, the site's last ':' field:
// input, act, z|x|BC, dA, gated, ssm_state, relu2, q|k|v, norm_input, group_norm_input, exp, inv_z. A policy is a comma
// list of "all", "none", kinds to correct and -kinds not to, applied left to right from none. With "cubic" (slim
// preset), every other site gets the cubic correction of Ops::sine_c instead.
struct Corrections
{
    std::string spec = "all";
    bool all = true, cubic = false;
    std::set<std::string> in, out;

    static Corrections parse(const std::string& spec)
    {
        Corrections c;
        c.spec = spec;
        c.all = false;
        std::stringstream ss(spec);
        std::string tok;
        while (std::getline(ss, tok, ','))
        {
            if (tok == "cubic")
                c.cubic = true;
            else if (tok == "all" || tok == "none")
            {
                c.all = tok == "all";
                c.in.clear();
                c.out.clear();
            }
            else if (!tok.empty() && tok[0] == '-')
                c.out.insert(tok.substr(1)), c.in.erase(tok.substr(1));
            else if (!tok.empty())
                c.in.insert(tok), c.out.erase(tok);
        }
        return c;
    }

    bool operator()(const std::string& site) const
    {
        const std::string kind = site.substr(site.find_last_of(':') + 1);
        return in.count(kind) || (all && !out.count(kind));
    }
};

// Ops wraps the session with counters, level tracking and the refresh rule.
struct Ops
{
    Session& s;
    int slots;
    Corrections corrections;
    // Slim bootstrapping returns (r / 2 pi) sin(2 pi m / r) for its input m, r the preset's message ratio: m - sine_c
    // m^3 to within (2 pi m / r)^4 / 120, sine_c = (2 pi / r)^2 / 6 (6.3e-6, 3.2e-6 at |m| = 0.8). Its gain also
    // depends on the level the input comes from, so the self-check fits gain and cubic per input level on a public
    // probe (boot_fit: m -> gain m - cubic m^3). Bootstrapping c / gain + (cubic / gain^4) c^3 instead of c undoes
    // both to second order in two products and two of the input's levels, which a refresh site usually has spare;
    // else the same map on b afterwards takes two of the output's. A corrected refresh takes a second bootstrap and
    // one output level.
    double sine_c = 0;
    struct BootFit
    {
        double gain = 1, cubic = 0;
    };
    std::vector<BootFit> boot_fit;
    BootFit fit_at(int levels) const
    {
        return levels >= 0 && levels < static_cast<int>(boot_fit.size()) ? boot_fit[levels] : BootFit{1.0, sine_c};
    }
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

    // Refreshed is a bootstrapped message m ~ b + e / 2^CORRECTION_LOG2, e the bootstrapped residual when present,
    // or m ~ b + sine_c b^3 when cubic (b2 caches b^2 for the sites that scale it several ways).
    struct Refreshed
    {
        CT b;
        std::unique_ptr<CT> e;
        bool cubic = false;
        BootFit fit;
        mutable std::shared_ptr<CT> b2;
    };

    const CT& squared(const Refreshed& r)
    {
        if (!r.b2)
            r.b2 = std::make_shared<CT>(mul(r.b, r.b));
        return *r.b2;
    }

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

    // boot bootstraps c (|c| <= 0.8). At a corrected site, a second bootstrap of the residual (c - b) *
    // 2^CORRECTION_LOG2 cancels most of the first one's error. The residual is scaled by doubling, which takes no
    // level, so a ciphertext with none left is corrected too: an uncorrected regular-preset refresh of a degree-63
    // Chebyshev argument cost a stack layer two orders of magnitude of precision.
    Refreshed boot(const CT& c_in, const std::string& site, const json& log2_range)
    {
        const int before = c_in.levels_left();
        const bool corrected = corrections(site);
        std::string cubic = !corrected && corrections.cubic && sine_c > 0 ? (before >= 2 ? "pre" : "post") : "";
        BootFit fit = fit_at(cubic == "pre" ? before - 2 : before);
        const CT c = cubic == "pre" ? mulc(c_in, 1.0 / fit.gain) +
                                          mul(mulc(c_in, fit.cubic / std::pow(fit.gain, 4)), mul(c_in, c_in))
                                    : c_in;
        double ms = 0;
        Refreshed r{timed_bootstrap(c, ms), nullptr};
        r.cubic = cubic == "post";
        r.fit = fit;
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
                             {"corrected", corrected}, {"cubic", cubic}, {"ms", ms}});
        return r;
    }

    // times returns c * v: by doubling (no level) when v is 2^k, k >= 0, else one level.
    CT times(const CT& c, double v)
    {
        int e = 0;
        if (std::frexp(v, &e) != 0.5 || e < 1)
            return mulc(c, v);
        CT out = c;
        for (int i = 1; i < e; i++)
            out = out + out;
        return out;
    }

    // scale returns the refreshed message times post: no level for an uncorrected refresh and a power of two >= 1,
    // one for a corrected refresh or another post, two with the cubic correction.
    CT scale(const Refreshed& r, double post)
    {
        CT out = times(r.b, post);
        if (r.e)
            return out + mulc(*r.e, post * std::ldexp(1.0, -CORRECTION_LOG2));
        if (!r.cubic)
            return out;
        const double g = r.fit.gain, k = r.fit.cubic / std::pow(r.fit.gain, 4);
        return mulc(r.b, post / g) + mul(mulc(r.b, post * k), squared(r));
    }

    CT scale(const Refreshed& r, const Vec& post)
    {
        CT out = mulv(r.b, post);
        if (r.e)
            return out + mulv(*r.e, scaled(post, std::ldexp(1.0, -CORRECTION_LOG2)));
        if (!r.cubic)
            return out;
        const double g = r.fit.gain, k = r.fit.cubic / std::pow(r.fit.gain, 4);
        return mulv(r.b, scaled(post, 1.0 / g)) + mul(mulv(r.b, scaled(post, k)), squared(r));
    }

    // refresh bootstraps c at a named site: c * 2^-k, bootstrap, * 2^k * post, with 2^k >= 1.25 bound.
    // post folds a following constant factor into the same multiplication.
    CT refresh(const CT& c, double bound, const std::string& site, double post = 1.0)
    {
        int k = log2_range(bound);
        double sc = std::ldexp(1.0, k);
        return scale(boot(mulc(c, 1.0 / sc), site, k), sc * post);
    }

    // drop_to brings c down to `levels` levels left (a product with 1.0 per level), so the matvec that follows works on
    // fewer RNS limbs: its plaintext products and rotations cost about in proportion, and so does its diagonals' memory.
    CT drop_to(CT c, int levels)
    {
        while (c.levels_left() > levels)
            c = mulc(c, 1.0);
        return c;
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

    // matvec computes W x (+ bias, a vector in the output layout) from the baby steps of x: pre-encoded diagonals
    // where setup kept them on the GPU, otherwise encoded now from the host-built diagonal (built now, a giant step's
    // worth at a time on every host thread, if setup did not build it).
    CT matvec(Diagonals& D, const std::vector<CT>& bab, const Vec* bias)
    {
        if (static_cast<int>(bab.size()) != D.baby)
            throw std::runtime_error(D.name + ": baby-step count mismatch");
        const CT& x0 = bab[0];
        int depth = x0.depth() + (x0.ciphertext().rescale_required() ? 1 : 0);
        if (D.depth < 0)
            D.depth = depth;
        std::vector<std::unique_ptr<CT>> groups(D.giants);
        std::vector<Vec> built;
        for (int g = 0; g < D.giants; g++)
        {
            built.clear();
            auto missing = [&](int i) { return D.nonzero[i] != 0 && !(D.gpu[i] && D.depth == depth) && D.host[i].empty(); };
            bool any_missing = false;
            for (int b = 0; b < D.baby && !any_missing; b++)
                any_missing = missing(g * D.baby + b);
            if (any_missing)
            {
                double th = now_ms();
                D.build_many(g * D.baby, D.baby, slots, built);
                n.host_diag_ms += now_ms() - th;
            }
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
                        D.nonzero[i] = built[b].empty() ? 0 : 1;
                        if (!D.nonzero[i])
                            continue;
                        src = &built[b];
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
        CT out = D.fold_stride ? fold(*total, D.fold_stride, D.fold_span) : *total;
        if (bias && !bias->empty())
            out = addv(out, *bias);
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

// A norm's inverse RMS is WS2's soft norm: a Chebyshev series y in the variance v over its calibrated domain, then
// newton_steps Newton steps y <- y (3 - v y^2) / 2 = y (1.5 + (h y) y) with h = -v / 2. h y ~ -sqrt(v) / 2 keeps
// every intermediate inside the CKKS range where y^2 ~ 1 / v would not. The norm's gain is folded into the matrix
// that consumes it, and the last Newton step into the product with x: x y (1.5 + (h y) y), with x y formed beside
// h y. So a step takes 3 levels and the last one with the product 2, where the gain and the product took 1 + 3 + 1.
int newton_steps(const json& cfg) { return cfg.value("newton_steps", 0); }

// normalize returns x times the refined inverse RMS of the series y.
CT normalize(Ops& o, const CT& x, CT y, const CT& h, int steps)
{
    if (steps == 0)
        return o.mul(x, y);
    for (int i = 1; i < steps; i++)
        y = o.mul(y, o.mul(o.mul(h, y), y) + 1.5);
    return o.mul(o.mul(x, y), o.mul(o.mul(h, y), y) + 1.5);
}

// norm_input_levels is the levels a norm's input must hold so that the norm needs no refresh inside it (a refresh
// of the Chebyshev argument or of y is ill-conditioned where v sits near the bottom of a wide domain): x^2 and the
// argument (2), the series, the Newton steps with the product (see normalize), plus one for the matvec that follows
// and one for the pre-scale of the refresh after it.
int norm_input_levels(const json& cfg, int deg)
{
    const int steps = newton_steps(cfg);
    return 2 + cheb_depth(deg) + (steps ? 3 * (steps - 1) + 2 : 1) + 2;
}

// rms_norm is x * inv_rms(sum(x^2)/d + eps), x tiled with period tile_size; the gain is the caller's. |x| <= max_abs
// must keep x^2 inside the CKKS range (|m| < 2^19 at scale 2^40 over a 60-bit last prime).
CT rms_norm(Ops& o, const CT& x_in, double max_abs, int d, int tile_size, const json& cfg, const std::string& site)
{
    if (max_abs > 300.0)
        throw std::runtime_error("rms_norm input bound " + std::to_string(max_abs) + " squares outside the CKKS range");
    const Vec coeffs = coeffs_of(cfg.at("cheb_coeffs"));
    CT x = o.ensure(x_in, norm_input_levels(cfg, static_cast<int>(coeffs.size()) - 1), max_abs, site + ":norm_input");
    double eps = cfg.at("eps"), vmin = cfg.at("v_min"), vmax = cfg.at("v_max");
    double span = vmax - vmin;
    CT sum = o.fold(o.mul(x, x), 1, tile_size);
    CT t = o.mulc(sum, 2.0 / (span * d)) + (2.0 * eps - vmin - vmax) / span;
    CT y = o.cheb_scalar(t, coeffs, site + ":norm");
    return normalize(o, x, y, o.mulc(sum, -0.5 / d) + (-0.5 * eps), newton_steps(cfg));
}

// group_norm normalizes `groups` groups of group_size channels interleaved at stride `stride` (group g on the slots
// = g mod stride), one inverse RMS per group; the gain is the caller's. x holds `copies` copies of every channel in
// its span (a fold over span at stride `stride` leaves copies x each group's sum of squares in every slot of the
// group), each group g divided by in_scale[g] (|x| <= 1, so x^2 stays well inside the CKKS range). Normalization is
// scale-free up to eps, so the norm runs on x as it is: the series argument t is that of the true variance, and the
// series times in_scale gives y' = in_scale / sqrt(v) = 1 / sqrt(v / in_scale^2), the inverse RMS of x, of order one.
// Keeping y at 1 / sqrt(v) (2^-10 for some groups) and in_scale in out_proj's weights cost the H100 10x output error:
// CKKS noise is absolute, so every product after the refresh lost in_scale in relative precision.
CT group_norm(Ops& o, const CT& x_in, const Vec& in_scale, int groups, int group_size, int stride, int span, int copies,
              const json& cfg, const std::string& site)
{
    int slots = o.slots;
    double eps = cfg.at("eps");
    auto per_slot = [&](auto value) {
        Vec v(slots, 0.0);
        for (int i = 0; i < slots; i++)
            if (i % stride < groups)
                v[i] = value(i % stride);
        return v;
    };
    int deg = static_cast<int>(cfg.at("cheb_coeffs")[0].size()) - 1;
    CT x = o.ensure(x_in, norm_input_levels(cfg, deg), 1.0, site + ":group_norm_input");
    CT sum = o.fold(o.mul(x, x), stride, span);
    // v = v_per_sum[g] * sum + eps
    auto v_per_sum = [&](int g) { return in_scale[g] * in_scale[g] / (static_cast<double>(group_size) * copies); };
    auto lo = [&](int g) { return cfg.at("v_min")[g].get<double>(); };
    auto hi = [&](int g) { return cfg.at("v_max")[g].get<double>(); };
    std::vector<Vec> coeff;
    for (int k = 0; k <= deg; k++)
        coeff.push_back(per_slot([&](int g) { return cfg.at("cheb_coeffs")[g][k].get<double>() * in_scale[g]; }));
    CT t = o.addv(o.mulv(sum, per_slot([&](int g) { return 2.0 * v_per_sum(g) / (hi(g) - lo(g)); })),
                  per_slot([&](int g) { return (2.0 * eps - lo(g) - hi(g)) / (hi(g) - lo(g)); }));
    CT y = o.cheb(t, coeff, site + ":group_norm");
    // h' = -v / (2 in_scale^2), the Newton constant for y'.
    CT h = o.addv(o.mulv(sum, per_slot([&](int) { return -0.5 / (static_cast<double>(group_size) * copies); })),
                  per_slot([&](int g) { return -0.5 * eps / (in_scale[g] * in_scale[g]); }));
    return normalize(o, x, y, h, newton_steps(cfg));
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

// scale_columns returns row-major W [rows x cols] with column c times s[c] (a norm gain folded into its consumer).
Vec scale_columns(const Vec& W, const Vec& s)
{
    Vec out(W);
    const size_t cols = s.size();
    for (size_t i = 0; i < out.size(); i++)
        out[i] *= s[i % cols];
    return out;
}

// MLP: up_proj writes the replicated layout down_proj reads (each 4096-slot block holds one 2048-entry chunk of the
// intermediate vector twice), so down_proj needs pi * ph / slots diagonals (2048) instead of min(pi, ph) (4096). A
// shape for which that layout does not cover the matrix keeps the tiled layouts.
struct MLP : Block
{
    const Fixture& f;
    int dm, di, ph, pi;
    Vec up, upb, down, downb;
    Diagonals d_up, d_down;
    bool replicated = false;

    MLP(const Fixture& fx, int slots) : f(fx)
    {
        dm = f.meta.at("hidden_size");
        di = f.meta.at("intermediate_size");
        ph = next_pow2(dm);
        pi = next_pow2(di);
        double inv = 1.0 / f.meta.at("relu2").at("bound").get<double>();
        up = scaled(scale_columns(f.tensor("up_proj"), f.tensor("norm_weight")), inv);
        down = f.tensor("down_proj");
        const long m = static_cast<long>(pi) * ph / slots;
        if (pi > ph && m >= 1 && ph % m == 0 && static_cast<long>(pi) * ph % slots == 0)
        {
            Layout inter = replicated_layout(slots, ph, static_cast<int>(m), di);
            d_up = Diagonals(f.name + ":up_proj", up, di, dm, inter, tiled_layout(slots, ph, dm), ph, 0, 0);
            d_down = Diagonals(f.name + ":down_proj", down, dm, di, tiled_layout(slots, ph, dm), inter,
                               static_cast<int>(m), ph, slots);
            replicated = d_up.covers() && d_down.covers();
        }
        if (!replicated)
        {
            d_up = Diagonals::tiled(f.name + ":up_proj", up, di, dm, ph, pi, slots);
            d_down = Diagonals::tiled(f.name + ":down_proj", down, dm, di, pi, ph, slots);
        }
        if (f.has("up_bias"))
            upb = d_up.pack_out(scaled(f.tensor("up_bias"), inv));
        if (f.has("down_bias"))
            downb = d_down.pack_out(f.tensor("down_bias"));
    }

    std::string mode() const override { return "poly_relu2"; }
    std::vector<Diagonals*> matrices() override { return {&d_up, &d_down}; }

    // The ReLU^2 argument is refreshed unless it holds the series, down_proj and the next refresh's pre-scale. Its
    // series leaves more levels than the block needs after it, so down_proj runs at OUTPUT_LEVELS + 1: the next layer's
    // input refresh takes a pre-scale and the slim cubic pre-correction. The residual adds the input as it came: a
    // refreshed input feeds only the norm (see run_pass).
    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        phases["down_proj_diagonals"] = d_down.num;
        CT x = refresh_input ? o.refresh(xs[0], f.bound("input"), f.name + ":input") : xs[0];
        CT normed = rms_norm(o, x, f.bound("input"), dm, ph, f.meta.at("norm"), f.name);
        CT upc = o.matvec(d_up, o.babies(normed, d_up), &upb);
        const Vec coeffs = coeffs_of(f.meta.at("relu2").at("cheb_coeffs"));
        upc = o.ensure(upc, cheb_depth(static_cast<int>(coeffs.size()) - 1) + OUTPUT_LEVELS + 1, 1.0, f.name + ":relu2");
        CT act = o.drop_to(o.cheb_scalar(upc, coeffs, f.name + ":relu2"), OUTPUT_LEVELS + 1);
        CT downc = o.matvec(d_down, o.babies(act, d_down), &downb);
        return {downc + xs[0]};
    }
};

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
//
// The gated product y z enters its refresh in the rotated-copies layout (copy c of the channel layout rotated left by
// c * m, m = chan_period * ph / slots), built by masks that also carry the refresh scales and three rotations. In it
// out_proj needs m diagonals (1024) instead of min(chan_period, ph) (4096), and the group norm folds the whole
// ciphertext. The group-norm gain folds into out_proj's columns.
struct Mamba : Block
{
    enum Tile { Z = 0, X = 1, BC = 2, DT = 3 };

    const Fixture& f;
    int slots, dm, nh, hd, ng, ds, ck, dinner, hpg, gsize, ph;
    int ngp, cw, blk, nst, chan_period, pieces;
    int k_z, k_x, k_bc, k_dt, k_da;
    int out_m = 0, out_span = 0;
    std::vector<int> kg;
    bool static_decay = false;
    Vec wproj, proj_bias, conv_last, conv_bias, wout, d_chan, gated_scale, gated_in_scale;
    std::vector<Vec> conv_w, prev, cheb_a, cheb_b;
    // Per state ciphertext k: sel selects block k of the channel layout (times dt under static decay), block_mask
    // selects it in out_proj's input layout, decay is static dA in the state layout. bc_mask[q] selects piece q of the
    // B,C tile (B for q < pieces, C after), times the tile's refresh scale. out_mask[c] picks the channel-layout slots
    // that copy c of the rotated-copies layout takes. d_chan and gated_scale are in out_proj's input layout too.
    std::vector<Vec> sel, block_mask, decay, bc_mask, out_mask;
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

        const Vec gain = f.tensor("norm_weight");
        Vec in_proj = f.tensor("in_proj"), convw_t = f.tensor("conv_weight"), convb_t = f.tensor("conv_bias");
        Vec dt_bias = f.tensor("dt_bias"), conv_state = f.tensor("conv_state"), D = f.tensor("D");
        Vec out_proj = f.tensor("out_proj"), gw = f.tensor("group_norm_weight");
        auto row = [&](int r) { return &in_proj[static_cast<size_t>(r) * dm]; };
        wproj.assign(static_cast<size_t>(period) * dm, 0.0);
        auto pack = [&](int slot, const double* src, double sc) {
            for (int c = 0; c < dm; c++)
                wproj[static_cast<size_t>(slot) * dm + c] = src[c] * sc * gain[c];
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
        // refresh's error is a fixed fraction of the range it is scaled by). The group norm takes it in that range
        // (|y z| 2^-kg <= 0.8; see group_norm), and its gain goes into out_proj's columns.
        const json& gb = m.at("refresh_bounds").at("gated_groups");
        for (int g = 0; g < ng; g++)
        {
            kg.push_back(log2_range(gb.at(g).get<double>()));
            gated_in_scale.push_back(std::ldexp(1.0, kg[g]));
        }
        for (int k = 0; k < nst; k++)
        {
            sel.push_back(per_block(k, [&](int g, int j) {
                return static_decay ? dec.at("static_dt")[head(g, j)].get<double>() : 1.0;
            }));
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
                        out_proj[static_cast<size_t>(r) * dinner + channel(g, j)] * gw[channel(g, j)];
        d_in = Diagonals::tiled(f.name + ":in_proj", wproj, period, dm, ph, period, slots);
        proj_bias = d_in.pack_out(proj_bias);
        const long om = static_cast<long>(chan_period) * ph / slots;
        if (chan_period > ph && om >= 1 && static_cast<long>(chan_period) * ph % slots == 0)
        {
            d_out = Diagonals(f.name + ":out_proj", wout, dm, chan_period, tiled_layout(slots, ph, dm),
                              rotated_copies_layout(slots, chan_period, static_cast<int>(om), chan_period),
                              static_cast<int>(om), ph, slots);
            if (d_out.covers())
            {
                out_m = static_cast<int>(om);
                out_span = slots;
            }
        }
        if (!out_m)
        {
            d_out = Diagonals::tiled(f.name + ":out_proj", wout, dm, chan_period, chan_period, ph, slots);
            out_span = chan_period;
        }
        // out_mask[c] keeps the slots w (channel layout, tiled) with (w - c m) / chan_period == c: rotated left by
        // c m, they fill copy c of the rotated-copies layout.
        for (int c = 0; out_m && c < slots / chan_period; c++)
        {
            Vec mask(slots, 0.0);
            for (int w = 0; w < slots; w++)
                if (((w - c * out_m) % slots + slots) % slots / chan_period == c)
                    mask[w] = 1.0;
            out_mask.push_back(mask);
        }
        auto per_out = [&](auto value) {
            Vec v(slots, 0.0);
            for (int w = 0; w < slots; w++)
                if (int c = d_out.cols[w]; c >= 0 && c % ngp < ng && c / ngp < gsize)
                    v[w] = value(c % ngp, c / ngp);
            return v;
        };
        d_chan = per_out([&](int g, int j) { return D[head(g, j)]; });
        gated_scale = per_out([&](int g, int) { return std::ldexp(1.0, -kg[g]); });
        for (int k = 0; k < nst; k++)
            block_mask.push_back(per_out([&](int, int j) { return j / cw == k ? 1.0 : 0.0; }));
    }

    // to_out moves a channel-layout ciphertext into out_proj's input layout: one level and three rotations (none for
    // the tiled layout). The masks meet z and x, of order 2^k_z and 2^k_x; masking y z itself (up to 2^10) put that
    // much more of the masks' encoding noise past the gated refresh's correction (2x the block's output error in the
    // noisy plaintext stand-in).
    CT to_out(Ops& o, const CT& c)
    {
        if (!out_m)
            return c;
        std::unique_ptr<CT> acc;
        for (size_t r = 0; r < out_mask.size(); r++)
        {
            CT part = o.rot(o.mulv(c, out_mask[r]), static_cast<int>(r) * out_m);
            acc = acc ? std::make_unique<CT>(*acc + part) : std::make_unique<CT>(part);
        }
        return *acc;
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
        CT normed = rms_norm(o, x, f.bound("input"), dm, ph, f.meta.at("norm"), f.name);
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
        // to block k is y z's channel block k, here in out_proj's input layout (y_k fills every block, and that
        // layout keeps a channel's offset within its block). Masked slots keep ~1e-9 of noise and y_k is large in
        // every block, so the product is formed at natural scale and only the sum is scaled into the refresh range
        // (2^-kg): scaling z first left that noise, or a 2^-kg-sized z's own rescale noise, at full size in the range
        // (10x the block's output error on the H100 for P1c's kg <= 10, 5x for the relaxed preset's kg <= 18).
        CT zg_out = to_out(o, zg);
        ssm_new.clear();
        std::unique_ptr<CT> yz;
        for (int k = 0; k < nst; k++)
        {
            CT decayed = dA ? o.mul(ssm_prev[k], blocks_of(o, *dA, k)) : o.mulv(ssm_prev[k], decay[k]);
            CT state = decayed + o.mul(blocks_of(o, *dtx, k), b_rows);
            ssm_new.push_back(state);
            CT term = o.mul(o.fold(o.mul(state, c_rows), blk, slots), o.mulv(zg_out, block_mask[k]));
            yz = yz ? std::make_unique<CT>(*yz + term) : std::make_unique<CT>(term);
        }
        phases["ssm_state_ciphertexts"] = nst;
        phases["ssm_state_levels_left"] = ssm_new[0].levels_left();
        phases["out_proj_diagonals"] = d_out.num;
        CT gated = o.mulv(*yz + o.mulv(o.mul(to_out(o, xa), zg_out), d_chan), gated_scale);
        mark("scan", t, c0);

        // Refresh site: y z. The refresh gives the group norm and out_proj fresh levels, so the block's output keeps two
        // for the next layer's precise refresh and the new SSM state only feeds this token's y.
        Ops::Refreshed rg = o.boot(gated, pfx + "gated", kg);
        CT normed_g = group_norm(o, o.scale(rg, 1.0), gated_in_scale, ng, gsize, ngp, out_span, out_span / chan_period,
                                 f.meta.at("group_norm"), f.name);
        CT branch = o.matvec(d_out, o.babies(normed_g, d_out), nullptr);
        mark("out", t, c0);
        return {branch + xs[0]};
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
        const Vec gain = f.tensor("norm_weight");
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
                    wqkv[static_cast<size_t>(s) * dm + c] = q[static_cast<size_t>(h * hd + d) * dm + c] * sq * gain[c];
                    wqkv[static_cast<size_t>(pa + s) * dm + c] = k[static_cast<size_t>(kh * hd + d) * dm + c] * sk * gain[c];
                    wqkv[static_cast<size_t>(2 * pa + s) * dm + c] =
                        v[static_cast<size_t>(kh * hd + d) * dm + c] * sv * gain[c];
                }
                for (int r = 0; r < dm; r++)
                    wo[static_cast<size_t>(r) * pa + s] = op[static_cast<size_t>(r) * nq + h * hd + d];
            }
        d_qkv = Diagonals::tiled(f.name + ":qkv_proj", wqkv, 4 * pa, dm, ph, 4 * pa, slots);
        d_o = Diagonals::tiled(f.name + ":o_proj", wo, dm, pa, pa, ph, slots);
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
        for (size_t i = 0; i < xs.size(); i++)
        {
            std::string t = f.name + ":token" + std::to_string(i) + ":";
            ins.push_back(refresh_input ? o.refresh(xs[i], f.bound("input"), t + "input") : xs[i]);
            CT normed = rms_norm(o, ins[i], f.bound("input"), dm, ph, f.meta.at("norm"), f.name);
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
            outs.push_back(branch + xs[r]);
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
        return std::make_unique<MLP>(f, slots);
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

// self_check verifies the rotation direction and measures one bootstrap's error at |m| <= 0.8 (max and RMS).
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
    double boot_err = 0, boot_sq = 0;
    for (int i = 0; i < o.slots; i++)
    {
        boot_err = std::max(boot_err, std::abs(d[i] - probe[i]));
        boot_sq += (d[i] - probe[i]) * (d[i] - probe[i]);
    }
    // The error at |m| <= 0.1 (systematic sine error 1/512 of that at 0.8), and at 0.8 after the cubic correction.
    auto max_err = [&](const Vec& got, const Vec& want) {
        double e = 0;
        for (int i = 0; i < o.slots; i++)
            e = std::max(e, std::abs(got[i] - want[i]));
        return e;
    };
    Vec small = scaled(probe, 0.125);
    double small_err = max_err(o.s.decrypt(o.s.encrypt(small).bootstrap()), small);
    double cubic_err = -1;
    if (o.sine_c > 0)
        cubic_err = max_err(o.s.decrypt(b + (b * o.sine_c) * (b * b)), probe);
    // Slim: fit the bootstrap of the probe from every input level as gain m - cubic m^3 (least squares).
    json fits = json::array();
    if (o.sine_c > 0)
    {
        CT cl = o.s.encrypt(probe);
        o.boot_fit.assign(cl.levels_left() + 1, {});
        for (int L = cl.levels_left();; L--)
        {
            Vec got = o.s.decrypt(cl.bootstrap());
            double a11 = 0, a12 = 0, a22 = 0, r1 = 0, r2 = 0;
            for (int i = 0; i < o.slots; i++)
            {
                const double m = probe[i], f2 = -m * m * m;
                a11 += m * m, a12 += m * f2, a22 += f2 * f2, r1 += got[i] * m, r2 += got[i] * f2;
            }
            const double det = a11 * a22 - a12 * a12, g = (r1 * a22 - r2 * a12) / det, c3 = (a11 * r2 - a12 * r1) / det;
            double resid = 0;
            for (int i = 0; i < o.slots; i++)
                resid = std::max(resid, std::abs(got[i] - (g * probe[i] - c3 * probe[i] * probe[i] * probe[i])));
            o.boot_fit[L] = {g, c3};
            fits.push_back({{"levels_left", L}, {"gain_minus_1", g - 1}, {"cubic", c3}, {"max_abs_residual", resid}});
            if (L == 0)
                break;
            cl = cl * 1.0;
        }
    }
    Vec e(o.slots, 0.25);
    CT ce = o.s.encrypt(e);
    o.s.synchronize();
    t0 = now_ms();
    const int reps = 20;
    for (int i = 0; i < reps; i++)
        (void) (ce * e);
    o.s.synchronize();
    return {{"rotate_left_max_abs_error", rot_err}, {"bootstrap_max_abs_error_at_0.8", boot_err},
            {"bootstrap_rms_error_at_0.8", std::sqrt(boot_sq / o.slots)},
            {"bootstrap_max_abs_error_at_0.1", small_err}, {"sine_c", o.sine_c},
            {"bootstrap_cubic_corrected_max_abs_error_at_0.8", cubic_err}, {"bootstrap_fit_by_input_level", fits},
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

// setup builds every diagonal the prime pass met (in batches, on every host thread) and keeps it encoded on the GPU,
// shallowest (smallest) first, while the budget lasts; the rest stay built on the host. Throws if a matrix was never
// multiplied.
json setup(Ops& o, std::vector<Diagonals*> mats, double budget_bytes)
{
    std::stable_sort(mats.begin(), mats.end(), [](const Diagonals* a, const Diagonals* b) { return a->depth > b->depth; });
    double t0 = now_ms(), build_ms = 0, encode_ms = 0, bytes = 0;
    long cached = 0, host = 0, zero = 0;
    bool full = false;
    json per = json::array();
    constexpr int batch = 256;
    std::vector<Vec> built;
    for (Diagonals* D : mats)
    {
        if (D->depth < 0)
            throw std::runtime_error(D->name + ": the prime pass never multiplied this matrix");
        long dc = 0, dh = 0;
        double db = 0;
        for (int i = 0; i < D->num; i++)
        {
            if (i % batch == 0)
            {
                double tb = now_ms();
                D->build_many(i, std::min(batch, D->num - i), o.slots, built);
                build_ms += now_ms() - tb;
            }
            Vec& diag = built[i % batch];
            D->nonzero[i] = diag.empty() ? 0 : 1;
            if (diag.empty())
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
            D->host[i] = std::move(diag);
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

// With refresh_state, each block's carried state is refreshed after its timed eval and timed on its own. A stack
// layer refreshes its input for its norm, which needs most of a refresh's levels, but adds the residual from the
// unrefreshed input: the residual stream never passes through a bootstrap, so a refresh's error reaches the output
// only through the normalized branch, and the stream keeps the levels its last branch left (two or more).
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
    const std::string preset_name = args.count("--preset") ? args["--preset"] : "regular";
    // --correct-sites: policies separated by ';', the first for the recorded passes; --precise-refresh 0 is "none".
    std::vector<Corrections> policies;
    {
        const bool precise = !args.count("--precise-refresh") || args["--precise-refresh"] != "0";
        std::stringstream ss(args.count("--correct-sites") ? args["--correct-sites"] : (precise ? "all" : "none"));
        std::string p;
        while (std::getline(ss, p, ';'))
            if (!p.empty())
                policies.push_back(Corrections::parse(p));
    }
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
        if (preset_name != "regular" && preset_name != "slim")
            throw std::runtime_error("--preset is regular or slim");
        heongpu::CKKSBootstrappingPreset preset = preset_name == "slim"
                                                      ? heongpu::CKKSBootstrappingPreset::slim(usable)
                                                      : heongpu::CKKSBootstrappingPreset::regular(usable);
        std::vector<Fixture> fixtures;
        for (const auto& p : paths)
            fixtures.push_back(Fixture::load(p));
        Session session(preset);
        session.synchronize();
        report["keygen_ms"] = now_ms() - t0;
        Ops o{session, session.slot_count(), policies.at(0)};
        if (preset_name == "slim")
            o.sine_c = std::pow(2.0 * M_PI / preset.config.eval_mod_config_.message_ratio_, 2) / 6.0;
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        heongpu::BootstrappingLevels lv = session.bootstrapping_levels();
        report["backend"] = {{"library", WS5_LIBRARY},
                             {"gpu", prop.name},
                             {"preset", preset_name + "(" + std::to_string(lv.usable_levels()) + ")"},
                             {"log_n", std::log2(static_cast<double>(preset.poly_modulus_degree))},
                             {"slots", o.slots},
                             {"secret_hamming_weight", preset.secret_key_hamming_weight},
                             {"sparse_secret_hamming_weight", preset.sparse_secret_key_hamming_weight},
                             {"log_scale", std::log2(preset.scale)},
                             {"usable_levels", lv.usable_levels()},
                             {"corrected_sites", policies[0].spec},
                             {"bootstrap_input_level", lv.input_level},
                             {"bootstrap_output_level", lv.output_level},
                             {"security", std::string(WS5_LIBRARY) + " " + preset_name +
                                              " bootstrapping preset in a sec128 context"}};
#ifdef WS5_BACKEND_DETAILS
        report["backend"]["details"] = WS5_BACKEND_DETAILS(session, preset);
#endif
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

            // decrypt_pass writes a pass's outputs, and the states its blocks were left with, under dir.
            auto decrypt_pass = [&](const PassResult& pass, const std::string& dir) {
                std::filesystem::create_directories(dir);
                for (size_t i = 0; i < blocks.size(); i++)
                {
                    std::string stem = dir + "/" + (stack ? "stack_" : "") + fx[i]->name;
                    write_f64(stem + ".output.f64", decrypt_tokens(o, pass.outs[i], fx[i]->meta.at("hidden_size")));
                    for (const auto& [name, values] : blocks[i]->decrypt_states(o))
                        write_f64(stem + "." + name + ".f64", values);
                }
            };
            double td = now_ms();
            decrypt_pass(online, ddir);
            rec["decrypt_ms"] = now_ms() - td;

            // One more online pass per further correction policy. Its matvecs reuse the diagonals encoded at the
            // first policy's depths; a policy that moves a matvec to another depth encodes that matrix online
            // (ops.diagonal_encodes), so only its errors compare, not its time.
            rec["correction_variants"] = json::array();
            for (size_t v = 1; v < policies.size(); v++)
            {
                o.corrections = policies[v];
                PassResult pass = run_pass(o, session, blocks, fx, real, stack, true);
                std::string dir = ddir + "/variant" + std::to_string(v);
                decrypt_pass(pass, dir);
                rec["correction_variants"].push_back(
                    {{"policy", policies[v].spec}, {"decrypted_dir", dir}, {"total_ms", pass.total_ms}, {"layers", pass.layers}});
            }
            o.corrections = policies[0];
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
