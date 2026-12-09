// Evaluates exported polynomial Nemotron-H blocks on CKKS ciphertexts on one NVIDIA GPU with
// HEonGPU (128-bit regular bootstrapping preset, N = 2^16, automatic rescaling), and writes the
// decrypted outputs and a JSON report. The circuits are those of ckks_verify/circuits.go; the
// refreshes sit at fixed sites, each scaled by a power of two from the fixture's refresh_bounds.
//
//   ws5_gpu_verify --mode blocks|stack --fixtures a.json[,b.json...] --out report.json
//                  --decrypted-dir DIR [--usable-levels 14]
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
    long rotations = 0, ct_muls = 0, pt_muls = 0, const_muls = 0, bootstraps = 0;
    double bootstrap_ms = 0, host_diag_ms = 0;

    json to_json() const
    {
        return {{"rotations", rotations}, {"ct_muls", ct_muls}, {"pt_muls", pt_muls}, {"const_muls", const_muls},
                {"bootstraps", bootstraps}, {"bootstrap_ms", bootstrap_ms}, {"host_diag_ms", host_diag_ms}};
    }

    Counts minus(const Counts& o) const
    {
        Counts c;
        c.rotations = rotations - o.rotations;
        c.ct_muls = ct_muls - o.ct_muls;
        c.pt_muls = pt_muls - o.pt_muls;
        c.const_muls = const_muls - o.const_muls;
        c.bootstraps = bootstraps - o.bootstraps;
        c.bootstrap_ms = bootstrap_ms - o.bootstrap_ms;
        c.host_diag_ms = host_diag_ms - o.host_diag_ms;
        return c;
    }
};

// Ops wraps the session with counters, level tracking and the refresh rule.
struct Ops
{
    Session& s;
    int slots;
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
        CT r = a * v;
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

    // refresh bootstraps c at a named site: c * 2^-k, bootstrap, * 2^k * post, with 2^k >= 1.25 bound.
    // post folds a following constant factor into the same multiplication.
    CT refresh(const CT& c, double bound, const std::string& site, double post = 1.0)
    {
        int k = std::max(0, static_cast<int>(std::ceil(std::log2(1.25 * std::max(bound, 1e-30)))));
        double scale = std::ldexp(1.0, k);
        int before = c.levels_left();
        CT in = mulc(c, 1.0 / scale);
        s.synchronize();
        double t0 = now_ms();
        CT out = in.bootstrap();
        s.synchronize();
        double dt = now_ms() - t0;
        n.bootstraps++;
        n.bootstrap_ms += dt;
        refreshes.push_back({{"site", site}, {"log2_range", k}, {"levels_left_before", before}, {"ms", dt}});
        return scale * post == 1.0 ? out : mulc(out, scale * post);
    }

    CT sum_blocks(CT c, int block)
    {
        for (int s2 = 1; s2 < block; s2 <<= 1)
            c = c + rot(c, s2);
        return c;
    }

    CT replicate(CT c, int block)
    {
        for (int s2 = 1; s2 < block; s2 <<= 1)
            c = c + rot(c, -s2);
        return c;
    }

    // babies returns rotations 0..baby-1 of c, hoisted.
    std::vector<CT> babies(const CT& c, int in_pad, int out_pad)
    {
        int baby = choose_baby(std::min(in_pad, out_pad));
        std::vector<int> shifts;
        for (int b = 1; b < baby; b++)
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

    // matvec computes W x (+ bias) by baby-step giant-step diagonals, W row-major [d_out x d_in],
    // x padded to in_pad and tiled, the result padded to out_pad and tiled.
    CT matvec(const std::vector<CT>& bab, const Vec& W, int d_out, int d_in, int in_pad, int out_pad, const Vec* bias)
    {
        if (static_cast<long>(W.size()) != static_cast<long>(d_out) * d_in)
            throw std::runtime_error("matvec weight size mismatch");
        int num = std::min(in_pad, out_pad), baby = choose_baby(num), giants = num / baby;
        if (static_cast<int>(bab.size()) != baby)
            throw std::runtime_error("matvec baby-step count mismatch");
        std::vector<std::unique_ptr<CT>> groups(giants);
        Vec diag(slots);
        for (int g = 0; g < giants; g++)
        {
            int shift = g * baby;
            std::unique_ptr<CT> acc;
            for (int b = 0; b < baby; b++)
            {
                double th = now_ms();
                bool nonzero = false;
                for (int slot = 0; slot < slots; slot++)
                {
                    int row = ((slot - shift) & (slots - 1)) & (out_pad - 1);
                    int col = (slot + b) & (in_pad - 1);
                    double v = (row < d_out && col < d_in) ? W[static_cast<size_t>(row) * d_in + col] : 0.0;
                    diag[slot] = v;
                    nonzero = nonzero || v != 0.0;
                }
                n.host_diag_ms += now_ms() - th;
                if (!nonzero)
                    continue;
                CT term = mulv(bab[b], diag);
                acc = acc ? std::make_unique<CT>(*acc + term) : std::make_unique<CT>(term);
            }
            groups[g] = std::move(acc);
        }
        std::unique_ptr<CT> total;
        for (int g = giants - 1; g >= 0; g--)
        {
            if (total)
                total = std::make_unique<CT>(rot(*total, baby));
            if (!groups[g])
                continue;
            total = total ? std::make_unique<CT>(*total + *groups[g]) : std::move(groups[g]);
        }
        if (!total)
            throw std::runtime_error("matvec with an all-zero matrix");
        CT out = *total;
        for (int s2 = in_pad / 2; s2 >= out_pad; s2 >>= 1)
            out = out + rot(out, s2);
        if (bias && !bias->empty())
            out = out + tile(*bias, out_pad, slots);
        track(out);
        return out;
    }

    // cheb evaluates sum_k c_k(slot) T_k(t) on t in [-1, 1]; coeffs[k] holds one value per slot.
    // T_k = 2 T_a T_b - T_{a-b} with a the largest power of two below k: depth ceil(log2 deg) + 1.
    CT cheb(const CT& t, const std::vector<Vec>& coeffs)
    {
        int deg = static_cast<int>(coeffs.size()) - 1;
        if (deg < 1)
            throw std::runtime_error("cheb needs degree >= 1");
        std::vector<std::unique_ptr<CT>> T(deg + 1);
        T[1] = std::make_unique<CT>(t);
        for (int k = 2; k <= deg; k++)
        {
            int a = 1;
            while (a * 2 < k)
                a *= 2;
            int b = k - a;
            CT prod = mul(*T[a], *T[b]);
            CT two = prod + prod;
            int d = a - b;
            T[k] = std::make_unique<CT>(d == 0 ? two - 1.0 : two - *T[d]);
        }
        std::unique_ptr<CT> acc;
        for (int k = 1; k <= deg; k++)
        {
            CT term = mulv(*T[k], coeffs[k]);
            acc = acc ? std::make_unique<CT>(*acc + term) : std::make_unique<CT>(term);
        }
        CT out = *acc + coeffs[0];
        track(out);
        return out;
    }

    CT cheb_scalar(const CT& t, const Vec& c)
    {
        std::vector<Vec> v;
        for (double x : c)
            v.push_back(Vec(slots, x));
        return cheb(t, v);
    }
};

Vec coeffs_of(const json& j) { return j.get<Vec>(); }

// rms_norm is gain * x * p(sum(x^2)/d + eps), x tiled with period tile_size. |x| <= max_abs must keep
// x^2 inside the CKKS range (|m| < 2^19 at scale 2^40 over a 60-bit last prime).
CT rms_norm(Ops& o, const CT& x, double max_abs, const Vec& gain, int d, int tile_size, const json& cfg)
{
    if (max_abs > 300.0)
        throw std::runtime_error("rms_norm input bound " + std::to_string(max_abs) + " squares outside the CKKS range");
    double vmin = cfg.at("v_min"), vmax = cfg.at("v_max"), eps = cfg.at("eps");
    double span = vmax - vmin;
    CT sum = o.sum_blocks(o.mul(x, x), tile_size);
    CT t = o.mulc(sum, 2.0 / (span * d)) + (2.0 * eps - vmin - vmax) / span;
    CT inv = o.cheb_scalar(t, coeffs_of(cfg.at("cheb_coeffs")));
    return o.mul(o.mulv(x, tile(gain, tile_size, o.slots)), inv);
}

// group_norm normalizes groups of group_size channels packed at g * group_pad, tiled with period
// packed_gain.size(), one polynomial per group. x holds the true input divided by 2^log2_down, which
// keeps its square inside the CKKS range; the factor is folded back into the constants.
CT group_norm(Ops& o, const CT& x, const Vec& packed_gain, int groups, int group_size, int group_pad, const json& cfg,
              int log2_down)
{
    const double up = std::ldexp(1.0, log2_down);
    int slots = o.slots, period = packed_gain.size();
    double eps = cfg.at("eps");
    CT sum = o.sum_blocks(o.mul(x, x), group_pad);
    int deg = static_cast<int>(cfg.at("cheb_coeffs")[0].size()) - 1;
    Vec mask(slots, 0.0), offset(slots, 0.0);
    std::vector<Vec> coeff(deg + 1, Vec(slots, 0.0));
    for (int base = 0; base < slots; base += period)
        for (int g = 0; g < groups; g++)
        {
            double lo = cfg.at("v_min")[g], hi = cfg.at("v_max")[g], span = hi - lo;
            mask[base + g * group_pad] = 2.0 * up * up / (span * group_size);
            for (int j = 0; j < group_pad; j++)
                offset[base + g * group_pad + j] = (2.0 * eps - lo - hi) / span;
            for (int k = 0; k <= deg; k++)
                for (int j = 0; j < group_size; j++)
                    coeff[k][base + g * group_pad + j] = cfg.at("cheb_coeffs")[g][k].get<double>();
        }
    CT t = o.replicate(o.mulv(sum, mask), group_pad) + offset;
    CT inv = o.cheb(t, coeff);
    return o.mul(o.mulv(x, tile(scaled(packed_gain, up), period, slots)), inv);
}

struct Block
{
    virtual ~Block() = default;
    virtual void encrypt_state(Ops&) {}
    virtual std::vector<CT> eval(Ops&, const std::vector<CT>&, bool refresh_input) = 0;
    virtual Vec decrypt_state(Ops&) { return {}; }
    virtual std::string mode() const = 0;
    json phases = json::object();
};

struct MLP : Block
{
    const Fixture& f;
    int dm, di, ph, pi;
    Vec up, upb, down, downb, gain;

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
    }

    std::string mode() const override { return "poly_relu2"; }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        CT x = refresh_input ? o.refresh(xs[0], f.bound("input"), f.name + ":input") : xs[0];
        CT normed = rms_norm(o, x, f.bound("input"), gain, dm, ph, f.meta.at("norm"));
        CT upc = o.matvec(o.babies(normed, ph, pi), up, di, dm, ph, pi, &upb);
        CT act = o.cheb_scalar(upc, coeffs_of(f.meta.at("relu2").at("cheb_coeffs")));
        CT downc = o.matvec(o.babies(act, pi, ph), down, dm, di, pi, ph, &downb);
        return {downc + x};
    }
};

struct Mamba : Block
{
    const Fixture& f;
    int dm, nh, hd, ng, ds, ck, dinner, hpg, gsize, gpad, ph, pin;
    Vec wz, wx, wb, wc, wdt, dt_off, dpk, gnw, wout, gain;
    Vec convb[3];
    std::vector<Vec> convw[3], prev[3];
    std::vector<CT> conv_prev[3], ssm_prev, ssm_new;

    int inner_slot(int h, int p) const { return (h / hpg) * gpad + (h % hpg) * hd + p; }

    explicit Mamba(const Fixture& fx) : f(fx)
    {
        const json& m = f.meta;
        dm = m.at("hidden_size");
        nh = m.at("mamba_num_heads");
        hd = m.at("mamba_head_dim");
        ng = m.at("n_groups");
        ds = m.at("ssm_state_size");
        ck = m.at("conv_kernel");
        if (m.at("mamba_decay").at("mode") != "poly_selective")
            throw std::runtime_error("ws5_gpu_verify implements poly_selective decay only");
        dinner = nh * hd;
        hpg = nh / ng;
        gsize = hpg * hd;
        int conv_dim = dinner + 2 * ng * ds;
        ph = next_pow2(dm);
        gpad = std::max(next_pow2(gsize), next_pow2(ds));
        pin = next_pow2(ng) * gpad;
        gain = f.tensor("norm_weight");
        Vec in_proj = f.tensor("in_proj"), convw_t = f.tensor("conv_weight"), convb_t = f.tensor("conv_bias");
        Vec dt_bias = f.tensor("dt_bias"), conv_state = f.tensor("conv_state");
        const json& dec = m.at("mamba_decay");
        auto row = [&](int r) { return &in_proj[static_cast<size_t>(r) * dm]; };
        auto pack = [&](Vec& dst, int slot, const double* src, double s) {
            for (int c = 0; c < dm; c++)
                dst[static_cast<size_t>(slot) * dm + c] = src[c] * s;
        };
        for (Vec* w : {&wz, &wx, &wb, &wc, &wdt})
            w->assign(static_cast<size_t>(pin) * dm, 0.0);
        dt_off.assign(pin, 0.0);
        double inv_gate = 1.0 / m.at("gate_silu").at("bound").get<double>();
        for (int h = 0; h < nh; h++)
            for (int p = 0; p < hd; p++)
            {
                int ch = h * hd + p, s = inner_slot(h, p);
                pack(wz, s, row(ch), inv_gate);
                pack(wx, s, row(dinner + ch), 1.0);
                double lo = dec.at("u_min")[h], hi = dec.at("u_max")[h], span = hi - lo;
                pack(wdt, s, row(dinner + conv_dim + h), 2.0 / span);
                dt_off[s] = (2.0 * dt_bias[h] - (hi + lo)) / span;
            }
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < ds; n++)
            {
                pack(wb, g * gpad + n, row(2 * dinner + g * ds + n), 1.0);
                pack(wc, g * gpad + n, row(2 * dinner + ng * ds + g * ds + n), 1.0);
            }
        std::vector<int> part(conv_dim, 0), cslot(conv_dim, 0);
        for (int h = 0; h < nh; h++)
            for (int p = 0; p < hd; p++)
                cslot[h * hd + p] = inner_slot(h, p);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < ds; n++)
            {
                part[dinner + g * ds + n] = 1;
                cslot[dinner + g * ds + n] = g * gpad + n;
                part[dinner + ng * ds + g * ds + n] = 2;
                cslot[dinner + ng * ds + g * ds + n] = g * gpad + n;
            }
        double inv_conv = 1.0 / m.at("conv_silu").at("bound").get<double>();
        for (int q = 0; q < 3; q++)
        {
            convb[q].assign(pin, 0.0);
            convw[q].assign(ck, Vec(pin, 0.0));
            prev[q].assign(ck - 1, Vec(pin, 0.0));
        }
        for (int ch = 0; ch < conv_dim; ch++)
        {
            int q = part[ch], s = cslot[ch];
            convb[q][s] = convb_t[ch] * inv_conv;
            for (int k = 0; k < ck; k++)
                convw[q][k][s] = convw_t[static_cast<size_t>(ch) * ck + k] * inv_conv;
            for (int k = 0; k < ck - 1; k++)
                prev[q][k][s] = conv_state[static_cast<size_t>(k) * conv_dim + ch];
        }
        Vec D = f.tensor("D"), gw = f.tensor("group_norm_weight"), out_proj = f.tensor("out_proj");
        dpk.assign(pin, 0.0);
        gnw.assign(pin, 0.0);
        wout.assign(static_cast<size_t>(dm) * pin, 0.0);
        for (int h = 0; h < nh; h++)
            for (int p = 0; p < hd; p++)
            {
                int ch = h * hd + p, s = inner_slot(h, p);
                dpk[s] = D[h];
                gnw[s] = gw[ch];
                for (int r = 0; r < dm; r++)
                    wout[static_cast<size_t>(r) * pin + s] = out_proj[static_cast<size_t>(r) * dinner + ch];
            }
    }

    std::string mode() const override { return "poly_selective"; }

    void encrypt_state(Ops& o) override
    {
        for (int q = 0; q < 3; q++)
        {
            conv_prev[q].clear();
            for (int k = 0; k < ck - 1; k++)
                conv_prev[q].push_back(o.enc(tile(prev[q][k], pin, o.slots)));
        }
        Vec ssm = f.tensor("ssm_state");
        ssm_prev.clear();
        for (int n = 0; n < ds; n++)
        {
            Vec sv(pin, 0.0);
            for (int h = 0; h < nh; h++)
                for (int p = 0; p < hd; p++)
                    sv[inner_slot(h, p)] = ssm[(static_cast<size_t>(h) * hd + p) * ds + n];
            ssm_prev.push_back(o.enc(tile(sv, pin, o.slots)));
        }
    }

    Vec decrypt_state(Ops& o) override
    {
        Vec out(static_cast<size_t>(dinner) * ds);
        for (int n = 0; n < ds; n++)
        {
            Vec dec = o.s.decrypt(ssm_new[n]);
            for (int h = 0; h < nh; h++)
                for (int p = 0; p < hd; p++)
                    out[(static_cast<size_t>(h) * hd + p) * ds + n] = dec[inner_slot(h, p)];
        }
        return out;
    }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        const int slots = o.slots;
        const json& m = f.meta;
        CT x = refresh_input ? o.refresh(xs[0], f.bound("input"), f.name + ":input") : xs[0];
        CT normed = rms_norm(o, x, f.bound("input"), gain, dm, ph, m.at("norm"));
        std::vector<CT> bab = o.babies(normed, ph, pin);
        auto project = [&](const Vec& w, const Vec* bias) { return o.matvec(bab, w, pin, dm, ph, pin, bias); };
        CT znorm = project(wz, nullptr);
        std::vector<CT> act;
        Vec silu = coeffs_of(m.at("conv_silu").at("cheb_coeffs"));
        for (const Vec* w : {&wx, &wb, &wc})
        {
            int q = static_cast<int>(act.size());
            CT raw = project(*w, nullptr);
            CT acc = o.mulv(raw, tile(convw[q][ck - 1], pin, slots));
            for (int k = 0; k < ck - 1; k++)
                acc = acc + o.mulv(conv_prev[q][k], tile(convw[q][k], pin, slots));
            acc = acc + tile(convb[q], pin, slots);
            act.push_back(o.cheb_scalar(acc, silu));
        }
        CT zgate = o.cheb_scalar(znorm, coeffs_of(m.at("gate_silu").at("cheb_coeffs")));
        CT unorm = project(wdt, &dt_off);
        const json& dec = m.at("mamba_decay");
        int deg = static_cast<int>(dec.at("dt_cheb_coeffs")[0].size()) - 1;
        std::vector<Vec> cdt(deg + 1, Vec(slots, 0.0)), cda(deg + 1, Vec(slots, 0.0));
        for (int base = 0; base < slots; base += pin)
            for (int h = 0; h < nh; h++)
                for (int k = 0; k <= deg; k++)
                {
                    double qd = dec.at("dt_cheb_coeffs")[h][k], pd = dec.at("dA_cheb_coeffs")[h][k];
                    for (int p = 0; p < hd; p++)
                    {
                        cdt[k][base + inner_slot(h, p)] = qd;
                        cda[k][base + inner_slot(h, p)] = pd;
                    }
                }
        CT dt = o.cheb(unorm, cdt), dA = o.cheb(unorm, cda);
        phases["pre_refresh_min_levels_left"] = o.min_levels_left;

        // Refresh site: every input of the scan and of the gated norm.
        const std::string pfx = f.name + ":";
        CT xa = o.refresh(act[0], f.bound("x_act"), pfx + "x_act");
        CT ba = o.refresh(act[1], f.bound("b_act"), pfx + "b_act");
        CT ca = o.refresh(act[2], f.bound("c_act"), pfx + "c_act");
        // y * z feeds a sum of squares: divide it by 2^down (folded into the z refresh) so |y z| / 2^down <= 16.
        const int down = std::max(0, static_cast<int>(std::ceil(std::log2(1.25 * f.bound("gated")))) - 4);
        phases["gated_log2_down"] = down;
        CT zg = o.refresh(zgate, f.bound("z_gate"), pfx + "z_gate", std::ldexp(1.0, -down));
        CT dtr = o.refresh(dt, f.bound("dt"), pfx + "dt");
        CT dAr = o.refresh(dA, f.bound("dA"), pfx + "dA");

        CT dtx = o.mul(dtr, xa);
        Vec head_mask(slots, 0.0);
        for (int base = 0; base < slots; base += pin)
            for (int g = 0; g < ng; g++)
                head_mask[base + g * gpad] = 1.0;
        CT sb = ba, sc = ca;
        ssm_new.clear();
        std::unique_ptr<CT> hc;
        for (int n = 0; n < ds; n++)
        {
            if (n > 0)
            {
                sb = o.rot(sb, 1);
                sc = o.rot(sc, 1);
            }
            CT rb = o.replicate(o.mulv(sb, head_mask), gpad);
            CT rc = o.replicate(o.mulv(sc, head_mask), gpad);
            CT state = o.mul(ssm_prev[n], dAr) + o.mul(dtx, rb);
            ssm_new.push_back(state);
            CT contrib = o.mul(state, rc);
            hc = hc ? std::make_unique<CT>(*hc + contrib) : std::make_unique<CT>(contrib);
        }
        CT y = o.mulv(xa, tile(dpk, pin, slots)) + *hc;
        CT gated = o.mul(y, zg);
        CT normed_g = group_norm(o, gated, gnw, ng, gsize, gpad, m.at("group_norm"), down);
        CT branch = o.matvec(o.babies(normed_g, pin, ph), wout, dm, pin, pin, ph, nullptr);
        return {branch + x};
    }
};

struct Attention : Block
{
    const Fixture& f;
    int dm, nh, hd, seq, dpad, ph, pa;
    Vec wq, wk, wv, wo;

    explicit Attention(const Fixture& fx) : f(fx)
    {
        const json& m = f.meta;
        dm = m.at("hidden_size");
        nh = m.at("num_attention_heads");
        int nkv = m.at("num_key_value_heads");
        hd = m.at("head_dim");
        seq = m.at("seq_len");
        double scaling = m.at("attention_scaling");
        ph = next_pow2(dm);
        dpad = next_pow2(hd);
        pa = next_pow2(nh) * dpad;
        Vec q = f.tensor("q_proj"), k = f.tensor("k_proj"), v = f.tensor("v_proj"), op = f.tensor("o_proj");
        wq.assign(static_cast<size_t>(pa) * dm, 0.0);
        wk = wq;
        wv = wq;
        wo.assign(static_cast<size_t>(dm) * pa, 0.0);
        int rep = nh / nkv, nq = nh * hd;
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < hd; d++)
            {
                int s = h * dpad + d, kh = h / rep;
                for (int c = 0; c < dm; c++)
                {
                    wq[static_cast<size_t>(s) * dm + c] = q[static_cast<size_t>(h * hd + d) * dm + c] * scaling;
                    wk[static_cast<size_t>(s) * dm + c] = k[static_cast<size_t>(kh * hd + d) * dm + c];
                    wv[static_cast<size_t>(s) * dm + c] = v[static_cast<size_t>(kh * hd + d) * dm + c];
                }
                for (int r = 0; r < dm; r++)
                    wo[static_cast<size_t>(r) * pa + s] = op[static_cast<size_t>(r) * nq + h * hd + d];
            }
    }

    std::string mode() const override { return f.meta.at("attn").at("mode"); }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool) override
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
        std::vector<CT> q, k, v;
        Vec gain = f.tensor("norm_weight");
        for (int i = 0; i < seq; i++)
        {
            CT normed = rms_norm(o, xs[i], f.bound("input"), gain, dm, ph, f.meta.at("norm"));
            std::vector<CT> bab = o.babies(normed, ph, pa);
            std::string t = f.name + ":token" + std::to_string(i) + ":";
            q.push_back(o.refresh(o.matvec(bab, wq, pa, dm, ph, pa, nullptr), f.bound("q"), t + "q"));
            k.push_back(o.refresh(o.matvec(bab, wk, pa, dm, ph, pa, nullptr), f.bound("k"), t + "k"));
            v.push_back(o.refresh(o.matvec(bab, wv, pa, dm, ph, pa, nullptr), f.bound("v"), t + "v"));
        }
        o.s.synchronize();
        phases["project_ms"] = now_ms() - t0;
        phases["project_ops"] = o.n.minus(c0).to_json();

        c0 = o.n;
        t0 = now_ms();
        std::vector<std::vector<CT>> w(seq), wvv(seq);
        Vec expc = coeffs_of(a.at("exp_cheb_coeffs"));
        for (int i = 0; i < seq; i++)
            for (int j = 0; j <= i; j++)
            {
                CT hs = o.sum_blocks(o.mul(q[i], k[j]), dpad);
                CT t = o.replicate(o.mulv(hs, score_scale), dpad) + score_off;
                CT wt = o.cheb_scalar(t, expc);
                w[i].push_back(wt);
                wvv[i].push_back(o.mul(wt, v[j]));
            }
        o.s.synchronize();
        phases["pairs_ms"] = now_ms() - t0;
        phases["pairs_ops"] = o.n.minus(c0).to_json();
        phases["pairs"] = seq * (seq + 1) / 2;
        phases["tokens"] = seq;

        c0 = o.n;
        t0 = now_ms();
        std::vector<CT> outs;
        for (int i = 0; i < seq; i++)
        {
            CT z = w[i][0], num = wvv[i][0];
            for (int j = 1; j <= i; j++)
            {
                z = z + w[i][j];
                num = num + wvv[i][j];
            }
            CT tz = o.mulv(z, inv_scale) + inv_off;
            CT invz = o.cheb(tz, inv_c);
            CT ctx = o.mul(num, invz);
            CT branch = o.matvec(o.babies(ctx, pa, ph), wo, dm, pa, pa, ph, nullptr);
            outs.push_back(branch + xs[i]);
        }
        o.s.synchronize();
        phases["finalize_ms"] = now_ms() - t0;
        phases["finalize_ops"] = o.n.minus(c0).to_json();
        return outs;
    }
};

std::unique_ptr<Block> make_block(const Fixture& f)
{
    if (f.type == "mlp")
        return std::make_unique<MLP>(f);
    if (f.type == "mamba")
        return std::make_unique<Mamba>(f);
    if (f.type == "attention")
        return std::make_unique<Attention>(f);
    throw std::runtime_error("unsupported block_type " + f.type);
}

std::vector<CT> encrypt_tokens(Ops& o, const Fixture& f)
{
    Vec in = f.tensor("input");
    int d = f.meta.at("hidden_size");
    std::vector<CT> out;
    for (size_t i = 0; (i + 1) * d <= in.size(); i++)
        out.push_back(o.enc(tile(Vec(in.begin() + i * d, in.begin() + (i + 1) * d), next_pow2(d), o.slots)));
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
    return {{"rotate_left_max_abs_error", rot_err}, {"bootstrap_max_abs_error_at_0.8", boot_err},
            {"bootstrap_ms_first_call", ms}, {"levels_left_after_bootstrap", b.levels_left()}};
}

} // namespace

int main(int argc, char* argv[])
{
    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2)
        args[argv[i]] = argv[i + 1];
    const std::string mode = args.count("--mode") ? args["--mode"] : "blocks";
    const int usable = args.count("--usable-levels") ? std::stoi(args["--usable-levels"]) : 14;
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
        Ops o{session, session.slot_count()};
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
                             {"security", "HEonGPU regular bootstrapping preset in a sec128 context"}};
        report["self_check"] = self_check(o);

        if (mode == "blocks")
        {
            for (const Fixture& f : fixtures)
            {
                auto blk = make_block(f);
                o.min_levels_left = 1 << 30;
                Counts c0 = o.n;
                size_t r0 = o.refreshes.size();
                double ta = now_ms();
                std::vector<CT> xs = encrypt_tokens(o, f);
                blk->encrypt_state(o);
                session.synchronize();
                double tb = now_ms();
                std::vector<CT> outs = blk->eval(o, xs, false);
                session.synchronize();
                double tc = now_ms();
                write_f64(ddir + "/" + f.name + ".output.f64", decrypt_tokens(o, outs, f.meta.at("hidden_size")));
                Vec st = blk->decrypt_state(o);
                if (!st.empty())
                    write_f64(ddir + "/" + f.name + ".ssm_state.f64", st);
                json refs(o.refreshes.begin() + r0, o.refreshes.end());
                report["blocks"].push_back({{"block_name", f.name}, {"block_type", f.type}, {"mode", blk->mode()},
                                            {"encrypt_ms", tb - ta}, {"eval_ms", tc - tb}, {"decrypt_ms", now_ms() - tc},
                                            {"ops", o.n.minus(c0).to_json()}, {"refreshes", refs},
                                            {"min_levels_left", o.min_levels_left},
                                            {"output_levels_left", outs[0].levels_left()}, {"phases", blk->phases}});
                std::cerr << "[gpu] " << f.name << " eval " << (tc - tb) << " ms, bootstraps "
                          << o.n.minus(c0).bootstraps << std::endl;
            }
        }
        else
        {
            std::vector<std::unique_ptr<Block>> blocks;
            for (const Fixture& f : fixtures)
            {
                if (f.type == "attention")
                    throw std::runtime_error("the stack runs one token; attention is checked per block");
                blocks.push_back(make_block(f));
            }
            double ta = now_ms();
            std::vector<CT> xs = encrypt_tokens(o, fixtures[0]);
            session.synchronize();
            report["input_encrypt_ms"] = now_ms() - ta;
            std::vector<std::vector<CT>> outs;
            double total = 0;
            for (size_t i = 0; i < blocks.size(); i++)
            {
                double tse = now_ms();
                blocks[i]->encrypt_state(o);
                session.synchronize();
                double tsd = now_ms();
                Counts c0 = o.n;
                size_t r0 = o.refreshes.size();
                o.min_levels_left = 1 << 30;
                outs.push_back(blocks[i]->eval(o, xs, i > 0));
                session.synchronize();
                double ev = now_ms() - tsd;
                total += ev;
                json refs(o.refreshes.begin() + r0, o.refreshes.end());
                report["layers"].push_back({{"block_name", fixtures[i].name}, {"block_type", fixtures[i].type},
                                            {"layer_index", fixtures[i].meta.at("layer_index")},
                                            {"state_encrypt_ms", tsd - tse}, {"eval_ms", ev},
                                            {"ops", o.n.minus(c0).to_json()}, {"refreshes", refs},
                                            {"min_levels_left", o.min_levels_left},
                                            {"output_levels_left", outs.back()[0].levels_left()},
                                            {"phases", blocks[i]->phases}});
                std::cerr << "[gpu stack] " << fixtures[i].name << " eval " << ev << " ms" << std::endl;
                xs = outs.back();
            }
            report["eval_total_ms"] = total;
            double td = now_ms();
            for (size_t i = 0; i < blocks.size(); i++)
            {
                write_f64(ddir + "/stack_" + fixtures[i].name + ".output.f64",
                          decrypt_tokens(o, outs[i], fixtures[i].meta.at("hidden_size")));
                Vec st = blocks[i]->decrypt_state(o);
                if (!st.empty())
                    write_f64(ddir + "/stack_" + fixtures[i].name + ".ssm_state.f64", st);
            }
            report["decrypt_ms"] = now_ms() - td;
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
