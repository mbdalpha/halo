// Evaluates exported polynomial Nemotron-H blocks on CKKS ciphertexts on one NVIDIA GPU with
// HEonGPU (128-bit regular or slim bootstrapping preset, N = 2^16, automatic rescaling), and writes
// the decrypted outputs and a JSON report. The circuits are those of ckks_verify/circuits.go; the
// refreshes sit at fixed sites, each scaled by a power of two from the fixture's refresh_bounds,
// plus a refresh of a Chebyshev argument (in [-1, 1] by calibration) that lacks the levels.
//
// Every weight matrix stays on the GPU in its fixture dtype, and its diagonals are built and encoded there as a matvec
// needs them (ws5_jit.hpp). Each run has three phases. prime: one pass on the real token, which generates the Galois
// keys and records the depth of every matvec and the level each carried state is consumed at. setup (offline,
// optional): encodes as many diagonals as --cache-gb (and the free memory past --reserve-gb) holds, shallowest first.
// online: timed passes (--online-repeats) on the same token, every diagonal not cached encoded just in time; the last
// pass's outputs are decrypted. A pass encrypts every block's carried state first (Mamba's conv and SSM states,
// attention's key/value cache, each dropped to the level it is consumed at), then runs the blocks back to back: a
// stack's latency is one wall-clock interval over all its layers. After the last pass every carried state (Mamba's new
// SSM state) is refreshed for the next token, timed per block; both the new and the refreshed state are decrypted.
//
//   ws5_gpu_verify --mode blocks|stack --fixtures a.json[,b.json...] --out report.json
//                  --decrypted-dir DIR [--preset regular|slim] [--usable-levels 14] [--reserve-gb 12] [--cache-gb G]
//                  [--correct-sites POLICY[;POLICY...]] [--online-repeats 1] [--gpus G]
//
// --gpus G (or WS5_GPUS) runs on G GPUs of one node, with Cheddar's session only (cheddar/session): each matvec's giant
// steps split into one contiguous range per GPU, and each Mamba SSM state ciphertext lives on one GPU, which runs its
// scan update and refresh. Everything else runs on GPU 0 (see Ops, Peer and Fleet).
//
// A precise refresh bootstraps the first bootstrap's residual a second time, scaled by 2^CORRECTION_LOG2 (doublings, no
// level), which cancels most of the first one's error (about 1e-5 of the range for the regular preset). The correction
// policy (see Corrections) names the sites that get one. Each policy after the first runs one more online pass whose
// outputs are decrypted under DIR/variant<i>.
#include <heongpu/heongpu.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "json.hpp"
#include "ws5_jit.hpp"

// A session header other than HEonGPU's (cheddar/session) names its library and may add backend details.
#ifndef WS5_LIBRARY
#define WS5_LIBRARY "HEonGPU"
#endif

using json = nlohmann::json;
using ws5::CT;
using ws5::Plain;
using ws5::Session;
using Vec = std::vector<double>;

namespace
{

double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// setup_log prints a setup phase to stderr at once, with the seconds since the first call, so a setup that stalls
// shows where and when.
double unix_s()
{
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void setup_log(const std::string& what)
{
    static const double start = now_ms();
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    std::fprintf(stderr, "[setup] %8.1f s %s\n", (now_ms() - start) / 1000, what.c_str());
    std::fflush(stderr);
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

// HOISTED_ROTATION_COST is one hoisted baby-step rotation's cost in full rotations: Cheddar on an H100 forms 31 hoisted
// rotations in 4.8 ms at level 18, against 8.1 ms one by one (results/ckks/cheddar_primitives_hoisted_h100.json).
constexpr double HOISTED_ROTATION_COST = 0.6;

// choose_baby_split is the baby step of n diagonals whose giant steps split over `ranks` devices. Every device forms
// all baby - 1 (hoisted) baby steps and the rotations of its n / (baby ranks) giant steps, so the baby step that
// minimizes their sum (a power of two dividing n) shrinks as devices are added: about sqrt(n / (0.6 ranks)). One device
// keeps choose_baby.
int choose_baby_split(int n, int ranks)
{
    if (ranks <= 1)
        return choose_baby(n);
    int best = choose_baby(n);
    double best_cost = 1e300;
    for (int b = 1; b <= n; b <<= 1)
    {
        if (n % b != 0)
            continue;
        const int giants = n / b, used = std::min(ranks, giants);
        const double cost = HOISTED_ROTATION_COST * (b - 1) + (giants + used - 1) / used;
        if (cost < best_cost)
            best = b, best_cost = cost;
    }
    return best;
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

// exact_key names a double exactly (a constant's name part).
std::string exact_key(double v)
{
    char buf[40];
    std::snprintf(buf, sizeof buf, "%a", v);
    return buf;
}

// extract_mask is Ops::extract's post-scale vector: tile `tile_index` (of width slots, in periods of 4 * width) holds
// post, every other slot zero.
Vec extract_mask(int slots, int tile_index, int width, const Vec& post)
{
    Vec m(slots, 0.0);
    for (int base = 0; base < slots; base += 4 * width)
        for (int j = 0; j < width; j++)
            m[base + tile_index * width + j] = post[j];
    return m;
}

// Fixture is one exported block: the JSON manifest and its little-endian tensors, float64 unless the manifest gives
// a tensor's dtype (the export stores weights in the narrowest dtype that holds them exactly).
struct Fixture
{
    json meta;
    std::vector<char> bin;
    std::string name, type;

    struct Raw
    {
        const char* data;
        ws5::Dtype dtype;
        size_t length;
    };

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
        const std::string bin_path = dir + f.meta.at("weights_file").get<std::string>();
        std::ifstream bs(bin_path, std::ios::binary | std::ios::ate);
        if (!bs)
            throw std::runtime_error("cannot read " + bin_path);
        f.bin.resize(static_cast<size_t>(bs.tellg()));
        bs.seekg(0);
        bs.read(f.bin.data(), static_cast<std::streamsize>(f.bin.size()));
        return f;
    }

    bool has(const std::string& t) const { return meta.at("tensors").contains(t); }

    Raw raw(const std::string& t) const
    {
        const json& ref = meta.at("tensors").at(t);
        const size_t off = ref.at("offset_bytes"), len = ref.at("length");
        const ws5::Dtype dt = ws5::parse_dtype(ref.value("dtype", "f64"));
        if (off + len * ws5::dtype_bytes(dt) > bin.size())
            throw std::runtime_error(name + ": tensor " + t + " exceeds the weights file");
        return {bin.data() + off, dt, len};
    }

    Vec tensor(const std::string& t) const
    {
        const Raw r = raw(t);
        Vec out(r.length);
        for (size_t i = 0; i < r.length; i++)
            out[i] = ws5::load_value(r.data, r.dtype, i);
        return out;
    }

    double bound(const std::string& site) const { return meta.at("refresh_bounds").at(site).get<double>(); }
};

// Counts are one device's operations, or every device's: a peer's are folded into the primary's after each join (so a
// phase's counts include the work its matvecs and refreshes sent to other GPUs). bootstrap_ms and transfer_ms add
// device time over devices; matvec_ms is the primary's wall time inside matvecs (with their joins).
struct Counts
{
    // encodes: vectors encoded at use; constant_encodes: constants encoded into a device's cache (Ops::plain), once
    // per level; cached_constant_muls and cached_constant_adds use one.
    long rotations = 0, ct_muls = 0, pt_muls = 0, cached_pt_muls = 0, const_muls = 0, encodes = 0,
         diagonal_encodes = 0, bootstraps = 0, correction_bootstraps = 0, matvecs = 0, transfers = 0,
         constant_encodes = 0, cached_constant_muls = 0, cached_constant_adds = 0;
    double bootstrap_ms = 0, matvec_ms = 0, transfer_ms = 0, transfer_bytes = 0;

    json to_json() const
    {
        return {{"rotations", rotations},       {"ct_muls", ct_muls},
                {"pt_muls", pt_muls},           {"cached_pt_muls", cached_pt_muls},
                {"const_muls", const_muls},     {"encodes", encodes},
                {"diagonal_encodes", diagonal_encodes}, {"bootstraps", bootstraps},
                {"correction_bootstraps", correction_bootstraps},
                {"bootstrap_ms", bootstrap_ms}, {"matvecs", matvecs}, {"matvec_ms", matvec_ms},
                {"transfers", transfers}, {"transfer_ms", transfer_ms}, {"transfer_bytes", transfer_bytes},
                {"constant_encodes", constant_encodes}, {"cached_constant_muls", cached_constant_muls},
                {"cached_constant_adds", cached_constant_adds}};
    }

    // combine applies op to every field of this and o.
    template <class Op> Counts combine(const Counts& o, Op op) const
    {
        Counts c;
        c.rotations = op(rotations, o.rotations);
        c.ct_muls = op(ct_muls, o.ct_muls);
        c.pt_muls = op(pt_muls, o.pt_muls);
        c.cached_pt_muls = op(cached_pt_muls, o.cached_pt_muls);
        c.const_muls = op(const_muls, o.const_muls);
        c.encodes = op(encodes, o.encodes);
        c.diagonal_encodes = op(diagonal_encodes, o.diagonal_encodes);
        c.bootstraps = op(bootstraps, o.bootstraps);
        c.correction_bootstraps = op(correction_bootstraps, o.correction_bootstraps);
        c.matvecs = op(matvecs, o.matvecs);
        c.transfers = op(transfers, o.transfers);
        c.bootstrap_ms = op(bootstrap_ms, o.bootstrap_ms);
        c.matvec_ms = op(matvec_ms, o.matvec_ms);
        c.transfer_ms = op(transfer_ms, o.transfer_ms);
        c.transfer_bytes = op(transfer_bytes, o.transfer_bytes);
        c.constant_encodes = op(constant_encodes, o.constant_encodes);
        c.cached_constant_muls = op(cached_constant_muls, o.cached_constant_muls);
        c.cached_constant_adds = op(cached_constant_adds, o.cached_constant_adds);
        return c;
    }

    Counts minus(const Counts& o) const
    {
        return combine(o, [](auto a, auto b) { return a - b; });
    }
    Counts plus(const Counts& o) const
    {
        return combine(o, [](auto a, auto b) { return a + b; });
    }
};

// Peer is one more GPU of the node: a thread bound to its device (Cheddar binds one device to each CPU thread) that runs
// posted tasks in order. Whatever lives on that device is made and released by its tasks, since a Cheddar allocation
// returns to its own device's pool and stream. Defined after Ops.
class Peer;
void dispose_on(Peer& p, std::shared_ptr<void> v);

// OnPeer holds an object that lives on a peer's device; its last reference is dropped on that peer's thread.
template <class T> class OnPeer
{
  public:
    OnPeer() = default;
    OnPeer(std::shared_ptr<T> v, Peer* p) : v_(std::move(v)), p_(p) {}
    OnPeer(OnPeer&& o) noexcept : v_(std::move(o.v_)), p_(o.p_) {}
    OnPeer& operator=(OnPeer&& o) noexcept
    {
        reset();
        v_ = std::move(o.v_);
        p_ = o.p_;
        return *this;
    }
    OnPeer(const OnPeer&) = delete;
    OnPeer& operator=(const OnPeer&) = delete;
    ~OnPeer() { reset(); }

    void reset()
    {
        if (v_ && p_)
            dispose_on(*p_, std::move(v_));
        v_.reset();
    }
    T& operator*() const { return *v_; }
    T* operator->() const { return v_.get(); }
    explicit operator bool() const { return static_cast<bool>(v_); }

  private:
    std::shared_ptr<T> v_;
    Peer* p_ = nullptr;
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

// Packing reads a d_out x d_in matrix of packed indices from a raw row-major weight tensor [raw_rows x raw_cols] (a
// fixture's, or `owned`): packed row r is raw row row_src[r] (-1: zero) times row_scale[r], packed column c raw column
// col_src[c] times col_scale[c]. It carries a block's row placement, its scales and the norm gain folded into it.
struct Packing
{
    const char* raw = nullptr;
    std::vector<char> owned;
    ws5::Dtype dtype = ws5::Dtype::f64;
    long raw_rows = 0, raw_cols = 0;
    std::vector<int> row_src, col_src;
    std::vector<double> row_scale, col_scale;

    // of reads the raw tensor [rows x cols] as is.
    static Packing of(const Fixture::Raw& w, long rows, long cols)
    {
        if (static_cast<long>(w.length) != rows * cols)
            throw std::runtime_error("weight tensor of " + std::to_string(w.length) + " values is not " +
                                     std::to_string(rows) + " x " + std::to_string(cols));
        Packing p;
        p.raw = w.data;
        p.dtype = w.dtype;
        p.raw_rows = rows;
        p.raw_cols = cols;
        p.row_src.resize(rows);
        p.col_src.resize(cols);
        for (long r = 0; r < rows; r++)
            p.row_src[r] = static_cast<int>(r);
        for (long c = 0; c < cols; c++)
            p.col_src[c] = static_cast<int>(c);
        p.row_scale.assign(rows, 1.0);
        p.col_scale.assign(cols, 1.0);
        return p;
    }

    // packed_rows makes the packing `rows` packed rows of zeros, for the caller to place raw rows in.
    Packing& packed_rows(int rows)
    {
        row_src.assign(rows, -1);
        row_scale.assign(rows, 0.0);
        return *this;
    }

    Packing& packed_cols(int cols)
    {
        col_src.assign(cols, -1);
        col_scale.assign(cols, 0.0);
        return *this;
    }

    Packing& scale_rows(double s)
    {
        for (double& v : row_scale)
            v *= s;
        return *this;
    }

    Packing& scale_cols(const Vec& s)
    {
        for (size_t c = 0; c < col_scale.size(); c++)
            col_scale[c] *= s.at(col_src[c] >= 0 ? col_src[c] : 0);
        return *this;
    }
};

// Diagonals are the baby-step giant-step diagonals of one packed weight matrix [d_out x d_in] between two layouts:
// before its giant-step pre-rotation by -g * baby, diagonal i = g * baby + b holds W[rows[s], cols[s + i]] at slot s,
// so summing the num products of the input's rotations by i leaves at each slot a partial dot product of row rows[s].
// A fold at fold_stride up to fold_span (none when 0) then sums each row's partials. tiled() is the classic layout: the
// input tiled with period in_pad, the output with out_pad, min(in_pad, out_pad) diagonals, so a matrix wider than its
// output tile multiplies each weight several times; replicated input layouts need in_pad * out_pad / slots. The raw
// weights and the layouts' slot maps live on the device (dev); the prime pass records the depth the diagonals multiply
// at, and setup may keep some encoded there (gpu). Diagonal i pairs slot s with input slot s + i * stride, so the baby
// steps, giant steps and fold rotate by multiples of stride (see interleave).
struct Diagonals
{
    std::string name;
    Packing pack;
    int d_out = 0, d_in = 0, num = 0, baby = 0, giants = 0, fold_stride = 0, fold_span = 0, stride = 1;
    Layout rows, cols;
    int depth = -1;
    // Copy is the matrix on one device: its weights and the diagonals setup pre-encoded there (only those of the giant
    // steps that device computes). local is the primary GPU's; peers[r - 1] lives on peer r.
    struct Copy
    {
        std::shared_ptr<ws5::Matrix> dev;
        std::vector<std::unique_ptr<Plain>> gpu;
    };
    Copy local;
    std::vector<OnPeer<Copy>> peers;
    Copy& on(int rank) { return rank == 0 ? local : *peers.at(rank - 1); }

    Diagonals() = default;
    Diagonals(std::string n, Packing p, int dout, int din, Layout r, Layout c, int count, int fstride, int fspan)
        : name(std::move(n)), pack(std::move(p)), d_out(dout), d_in(din), num(count), fold_stride(fstride),
          fold_span(fspan), rows(std::move(r)), cols(std::move(c))
    {
        if (static_cast<int>(pack.row_src.size()) != d_out || static_cast<int>(pack.col_src.size()) != d_in)
            throw std::runtime_error(name + ": packing size mismatch");
        if (!pack.owned.empty())
            pack.raw = pack.owned.data();
        baby = choose_baby(num);
        giants = num / baby;
        local.gpu.resize(num);
    }

    // split_baby re-chooses the baby step for giant steps split over `ranks` devices (choose_baby_split), before any
    // diagonal is encoded.
    void split_baby(int ranks)
    {
        baby = choose_baby_split(num, ranks);
        giants = num / baby;
    }

    static Diagonals tiled(std::string n, Packing p, int dout, int din, int in_pad, int out_pad, int slots)
    {
        return Diagonals(std::move(n), std::move(p), dout, din, tiled_layout(slots, out_pad, dout),
                         tiled_layout(slots, in_pad, din), std::min(in_pad, out_pad), in_pad > out_pad ? out_pad : 0,
                         in_pad > out_pad ? in_pad : 0);
    }

    // maps folds the layouts into the packing: per slot, the raw row and column it reads and their scales.
    ws5::SlotMaps maps() const
    {
        const size_t slots = rows.size();
        ws5::SlotMaps m;
        m.stride = stride;
        m.rsrc.assign(slots, -1);
        m.csrc.assign(slots, -1);
        m.rscale.assign(slots, 0.0);
        m.cscale.assign(slots, 0.0);
        for (size_t s = 0; s < slots; s++)
        {
            if (rows[s] >= 0 && rows[s] < d_out)
            {
                m.rsrc[s] = pack.row_src[rows[s]];
                m.rscale[s] = pack.row_scale[rows[s]];
            }
            if (cols[s] >= 0 && cols[s] < d_in)
            {
                m.csrc[s] = pack.col_src[cols[s]];
                m.cscale[s] = pack.col_scale[cols[s]];
            }
        }
        return m;
    }

    std::shared_ptr<ws5::Matrix> upload(ws5::Jit& jit, const ws5::SlotMaps& m) const
    {
        return jit.upload(pack.raw, pack.dtype, pack.raw_rows, pack.raw_cols, m);
    }

    // interleave turns this matvec on a batch's virtual slots (the layouts' slots) into the same matvec on every user
    // of a batch of B whose slots interleave: user u's virtual slot v is physical slot v * B + u. Each layout entry
    // repeats over the B users' slots, and every rotation (diagonal, giant step, fold) steps B physical slots per
    // virtual one, so no product pairs two users' slots.
    void interleave(int B)
    {
        auto spread = [B](const Layout& l) {
            Layout o(l.size() * B);
            for (size_t p = 0; p < o.size(); p++)
                o[p] = l[p / B];
            return o;
        };
        rows = spread(rows);
        cols = spread(cols);
        stride *= B;
        fold_stride *= B;
        fold_span *= B;
    }

    // covers checks that after the fold every slot (sampled every `step`, from slot 0) holds the whole dot product of
    // one row: the folded partials share their row and see every column once.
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
                    if (int c = cols[(s + static_cast<long>(i) * stride) % slots]; c >= 0)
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

// Const is a plaintext constant of the circuit: a mask, a scale, a bias or a Chebyshev coefficient vector, its slot
// values built once with its block. A uniform one (every slot equal) is one value, multiplied in as a scalar with no
// plaintext. Each device's Ops encodes a vector constant once per level it meets it at and keeps the plaintext
// (Ops::plain), so a token encodes no constant after the first.
struct Const
{
    std::shared_ptr<const Vec> values;
    double value = 0;
    std::uint64_t id = 0;
    // transient: rebuilt every decode step (a staged attention constant that depends on the key count), so its encoded
    // plaintexts come from the backend's stream-ordered pool where it has one (WS5_SESSION_TRANSIENT_ENCODE) instead of
    // exact allocations, whose cudaFree at every step synchronized the device.
    bool transient = false;

    Const() = default;
    explicit Const(Vec v)
    {
        if (!v.empty() && std::all_of(v.begin(), v.end(), [&](double x) { return x == v[0]; }))
        {
            value = v[0];
            return;
        }
        static std::atomic<std::uint64_t> next{1};
        id = next++;
        values = std::make_shared<const Vec>(std::move(v));
    }
    static Const uniform(double x)
    {
        Const c;
        c.value = x;
        return c;
    }
    static Const transient_of(Vec v)
    {
        Const c(std::move(v));
        c.transient = true;
        return c;
    }
    bool is_uniform() const { return !values; }
};

// A ChebSeries is sum_k c_k(slot) T_k(t) on t in [-1, 1], split once for evaluation (Ops::cheb): p = q + T_m r at the
// largest power of two m <= deg, since T_{m+j} = 2 T_m T_j - T_{m-j}, recursively, down to leaves c_1 T_1 + c_0. A
// node of exact degree m keeps r as one constant (top). Every coefficient a node meets is a Const.
struct ChebNode
{
    int m = 0; // 0: a leaf
    Const c0, c1, top;
    std::unique_ptr<ChebNode> q, r;
};

struct ChebSeries
{
    int deg = 0;
    std::shared_ptr<const ChebNode> root;

    // of splits per-slot coefficient vectors (coeffs[k] holds T_k's coefficient for every slot); scalar splits one
    // coefficient per T_k, the same in every slot. transient marks every coefficient Const transient.
    static ChebSeries of(const std::vector<Vec>& coeffs, bool transient = false)
    {
        if (coeffs.size() < 2)
            throw std::runtime_error("cheb needs degree >= 1");
        return {static_cast<int>(coeffs.size()) - 1, split(coeffs, transient)};
    }
    static ChebSeries scalar(const Vec& coeffs)
    {
        std::vector<Vec> c;
        for (double x : coeffs)
            c.push_back(Vec{x});
        return of(c);
    }

    // depth is the levels Ops::cheb_node takes: T_m holds log2 m products, a leaf or a top coefficient one more, and the
    // product of T_m with a subtree one more than the deeper of the two (at most cheb_depth(deg)).
    int depth() const { return node_depth(*root); }
    static int node_depth(const ChebNode& n)
    {
        if (!n.m)
            return 1;
        int lm = 0;
        while ((1 << lm) < n.m)
            lm++;
        return std::max(node_depth(*n.q), (n.r ? std::max(lm, node_depth(*n.r)) : lm) + 1);
    }

  private:
    static Const constant(Vec v, bool transient)
    {
        if (v.size() == 1)
            return Const::uniform(v[0]);
        return transient ? Const::transient_of(std::move(v)) : Const(std::move(v));
    }

    static std::unique_ptr<ChebNode> split(const std::vector<Vec>& c, bool transient)
    {
        auto node = std::make_unique<ChebNode>();
        const int deg = static_cast<int>(c.size()) - 1;
        if (deg == 1)
        {
            node->c0 = constant(c[0], transient);
            node->c1 = constant(c[1], transient);
            return node;
        }
        int m = 1;
        while (m * 2 <= deg)
            m *= 2;
        std::vector<Vec> q(c.begin(), c.begin() + m), r(c.begin() + m, c.end());
        for (int j = 1; j <= deg - m; j++)
            for (size_t i = 0; i < c[0].size(); i++)
            {
                r[j][i] = 2.0 * c[m + j][i];
                q[m - j][i] -= c[m + j][i];
            }
        node->m = m;
        if (deg == m)
            node->top = constant(r[0], transient);
        else
            node->r = split(r, transient);
        node->q = split(q, transient);
        return node;
    }
};

// Constants are a block's constants and series that depend on the circuit only, each built on first use under a
// name unique in the block and reused by every later pass and user (from any device's thread: a batch's users run on
// several GPUs at once).
struct Constants
{
    std::map<std::string, Const> vecs;
    std::map<std::string, ChebSeries> series;
    std::mutex mutex;

    template <class F> const Const& vec(const std::string& name, F build)
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = vecs.find(name);
        if (it == vecs.end())
            it = vecs.emplace(name, Const(build())).first;
        return it->second;
    }
    template <class F> const ChebSeries& cheb(const std::string& name, F build)
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = series.find(name);
        if (it == series.end())
            it = series.emplace(name, build()).first;
        return it->second;
    }
};

struct Fleet;

// Held is a ciphertext that lives on device `rank` (a carried state stays on the GPU that updates it); its last
// reference is released on that device's thread.
struct Held
{
    std::shared_ptr<const CT> ct;
    int rank = 0;
};

// primary_giants: whether GPU 0 takes a share of a split matvec's giant steps (--primary-giants, default 1). With 0 the
// peers split them all: GPU 0 is the serial critical path, and peers encode their diagonals ahead (ws5_jit.cu), so its
// share costs more there than a seventh more on each peer.
bool primary_giants = true;

// op_sync: timing synchronizes the device around every bootstrap, matvec and phase and after every layer (--op-sync 1,
// the default: the per-operation breakdown of every receipt). With --op-sync 0 the host waits only where it needs a
// result (a decryption, a join with another GPU, a carried-state refresh), so it issues the next operations while the
// device still runs the last ones (a bootstrap takes ~17 ms). Bootstrap, matvec and phase times are then host times
// and a layer's eval_ms is the time the host took to issue it; a pass's total stays a synchronized wall clock.
bool op_sync = true;

// drop_early: every ciphertext drops the levels nothing downstream uses before the operations that would carry them
// (--drop-early 1, the default; 0 keeps them until the refresh that discards them). A matvec, a Chebyshev series or a
// norm costs about in proportion to its RNS limbs, and a drop is a rescale (exact in the plaintext stand-in).
bool drop_early = true;

// ssm_head_scales: a Mamba layer whose refresh bounds hold each head's largest state scales its carried state per head
// (Mamba::head_exp; --ssm-head-scales 1, the default; 0 keeps one range for the layer, the earlier receipts' circuit).
bool ssm_head_scales = true;

// REFRESH_IN is the most levels a refresh takes from its input before its bootstrap: the pre-scale into the bootstrap
// range and the slim preset's cubic pre-correction (two).
constexpr int REFRESH_IN = 3;

// giant_range is rank r's contiguous share [first, end) of n giant steps over `ranks` devices (rank 0's share is empty
// when !primary_giants and there is another rank).
std::pair<int, int> giant_range(int n, int ranks, int r)
{
    if (primary_giants || ranks < 2)
        return {r * n / ranks, (r + 1) * n / ranks};
    if (r == 0)
        return {0, 0};
    return {(r - 1) * n / (ranks - 1), r * n / (ranks - 1)};
}

// Ops wraps the session with counters, level tracking, the memory high-water mark and the refresh rule. With a fleet
// (more GPUs), matvecs and the carried-state refresh spread over its devices; each peer runs its share through its
// own Ops.
struct Ops
{
    Session& s;
    ws5::Jit& jit;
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
    // pool_peak is the most memory HEonGPU's device pool held in use at any sample (after every product and giant step).
    size_t pool_peak = 0;
    // Lanes: with lanes = B > 1 the phys slots hold a batch of B users interleaved, user u's virtual slot v at physical
    // slot v * B + u, and slots is the virtual count phys / B. rot, fold and spread then rotate every user's virtual
    // slots alike, and a vector of `slots` entries applies to every user alike (expand); prot rotates physical slots.
    // Physical scopes the B = 1 view of the whole ciphertext, which a batch's per-user circuits run in.
    int lanes = 1, phys = 0;

    void set_lanes(int B)
    {
        lanes = B;
        slots = phys / B;
    }

    // WithLanes scopes another lane count (a peer evaluating the primary's work in the primary's batch layout).
    struct WithLanes
    {
        Ops& o;
        int saved;
        WithLanes(Ops& ops, int B) : o(ops), saved(ops.lanes) { o.set_lanes(B); }
        ~WithLanes() { o.set_lanes(saved); }
    };

    struct Physical : WithLanes
    {
        explicit Physical(Ops& ops) : WithLanes(ops, 1) {}
    };

    Vec expand(const Vec& v) const
    {
        if (lanes == 1 || static_cast<int>(v.size()) == phys)
            return v;
        if (static_cast<int>(v.size()) != slots)
            throw std::runtime_error("a vector of " + std::to_string(v.size()) + " entries in a batch of " +
                                     std::to_string(lanes) + " x " + std::to_string(slots) + " slots");
        Vec out(phys);
        for (int p = 0; p < phys; p++)
            out[p] = v[p / lanes];
        return out;
    }

    // lane_mask is 1 on user u's slots.
    Vec lane_mask(int u) const
    {
        Vec m(phys, 0.0);
        for (int p = u; p < phys; p += lanes)
            m[p] = 1.0;
        return m;
    }

    void sample_memory()
    {
        pool_peak = std::max(pool_peak, heongpu::MemoryPool::instance().get_current_device_pool_memory_usage());
    }

    void track(const CT& c)
    {
        min_levels_left = std::min(min_levels_left, c.levels_left());
        sample_memory();
    }

    CT enc(const Vec& v) { return s.encrypt(expand(v)); }

    CT prot(const CT& c, int k)
    {
        k = ((k % phys) + phys) % phys;
        if (k == 0)
            return c;
        n.rotations++;
        return c.rotate(k);
    }

    CT rot(const CT& c, int k) { return prot(c, (((k % slots) + slots) % slots) * lanes); }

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
        CT r = a * expand(v);
        track(r);
        return r;
    }

    CT addv(const CT& a, const Vec& v)
    {
        n.encodes++;
        return a + expand(v);
    }

    // The constant cache (see Const): every vector constant this device encoded, by (id, lanes it was expanded over,
    // depth), within constant_budget bytes of device memory (constants met once it is spent are encoded at use), and
    // the constants derived from others (a refresh's post vector times its correction factor), by (id, factor).
    // Without cache_constants (--const-cache 0), every vector constant is encoded at use.
    bool cache_constants = true, constants_full = false;
    double constant_budget = 1e300, constant_bytes = 0;
    std::map<std::tuple<std::uint64_t, int, int>, Plain> plains;
    std::map<std::pair<std::uint64_t, double>, Const> derived;
    std::map<std::pair<int, int>, Const> lane_consts;

    void forget_constants()
    {
        plains.clear();
        derived.clear();
        lane_consts.clear();
        constant_bytes = 0;
        constants_full = false;
    }

    // forget drops the encoded plaintexts of the constants in ids and of the constants derived from them (a decode
    // step's attention constants, which depend on the context length, are rebuilt every step).
    void forget(std::set<std::uint64_t> ids)
    {
        for (auto it = derived.begin(); it != derived.end();)
            if (ids.count(it->first.first))
            {
                ids.insert(it->second.id);
                it = derived.erase(it);
            }
            else
                ++it;
        for (auto it = plains.begin(); it != plains.end();)
            if (ids.count(std::get<0>(it->first)))
            {
                constant_bytes -= static_cast<double>(it->second.size()) * sizeof(std::uint64_t);
                it = plains.erase(it);
            }
            else
                ++it;
        constants_full = false;
    }

    // plain is k encoded at x's depth on this device, encoded on first use; null once the budget is spent and k is
    // not cached (the caller encodes it at use).
    const Plain* plain(const Const& k, const CT& x)
    {
        const bool expanded = lanes > 1 && static_cast<int>(k.values->size()) != phys;
        const auto key = std::make_tuple(k.id, expanded ? lanes : 1, x.depth());
        if (auto it = plains.find(key); it != plains.end())
            return &it->second;
        if (constants_full)
            return nullptr;
#ifdef WS5_SESSION_TRANSIENT_ENCODE
        Plain p = k.transient ? s.encoder().encode_transient(expand(*k.values), x.depth())
                              : s.encoder().encode(expand(*k.values), x.depth());
#else
        Plain p = s.encoder().encode(expand(*k.values), x.depth());
#endif
        const double bytes = static_cast<double>(p.size()) * sizeof(std::uint64_t);
        if (constant_bytes + bytes > constant_budget)
        {
            constants_full = true;
            return nullptr;
        }
        n.constant_encodes++;
        constant_bytes += bytes;
        const Plain* out = &plains.emplace(key, std::move(p)).first->second;
        sample_memory();
        return out;
    }

    // mulk is a times the constant k: a scalar product when k is uniform, else a product with k's cached plaintext.
    CT mulk(const CT& a, const Const& k)
    {
        if (k.is_uniform())
            return mulc(a, k.value);
        const CT x = jit.settled(a);
        const Plain* p = cache_constants ? plain(k, x) : nullptr;
        if (!p)
            return mulv(x, *k.values);
        n.pt_muls++;
        n.cached_constant_muls++;
        CT r = jit.settled(s.wrap(s.operators().multiply_plain(x.ciphertext(), *p)));
        track(r);
        return r;
    }

    // addk is a plus the constant k.
    CT addk(const CT& a, const Const& k)
    {
        if (k.is_uniform())
            return k.value == 0 ? a : a + k.value;
#ifdef WS5_SESSION_ADD_PLAIN
        const CT x = jit.settled(a);
        if (const Plain* p = cache_constants ? plain(k, x) : nullptr)
        {
            n.cached_constant_adds++;
            return s.wrap(s.operators().add_plain(x.ciphertext(), *p));
        }
        return addv(x, *k.values);
#else
        return addv(a, *k.values);
#endif
    }

    // scaled_const is k times factor, built once on this device.
    const Const& scaled_const(const Const& k, double factor)
    {
        if (k.is_uniform())
            throw std::runtime_error("scaled_const of a uniform constant");
        const auto key = std::make_pair(k.id, factor);
        auto it = derived.find(key);
        if (it == derived.end())
        {
            Const c(scaled(*k.values, factor));
            c.transient = k.transient;
            it = derived.emplace(key, std::move(c)).first;
        }
        return it->second;
    }

    // lane_const is lane_mask(u) as a constant.
    const Const& lane_const(int u)
    {
        auto it = lane_consts.find({lanes, u});
        if (it == lane_consts.end())
            it = lane_consts.emplace(std::make_pair(lanes, u), Const(lane_mask(u))).first;
        return it->second;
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
        n.bootstraps++;
        if (!op_sync)
            return c.bootstrap();
        s.synchronize();
        double t0 = now_ms();
        CT out = c.bootstrap();
        s.synchronize();
        ms += now_ms() - t0;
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
        if (r.e)
            return times(r.b, post) + mulc(*r.e, post * std::ldexp(1.0, -CORRECTION_LOG2));
        if (!r.cubic)
            return times(r.b, post);
        const double g = r.fit.gain, k = r.fit.cubic / std::pow(r.fit.gain, 4);
        return mulc(r.b, post / g) + mul(mulc(r.b, post * k), squared(r));
    }

    CT scale(const Refreshed& r, const Const& post)
    {
        if (post.is_uniform())
            return scale(r, post.value);
        if (r.e)
            return mulk(r.b, post) + mulk(*r.e, scaled_const(post, std::ldexp(1.0, -CORRECTION_LOG2)));
        if (!r.cubic)
            return mulk(r.b, post);
        const double g = r.fit.gain, k = r.fit.cubic / std::pow(r.fit.gain, 4);
        return mulk(r.b, scaled_const(post, 1.0 / g)) + mul(mulk(r.b, scaled_const(post, k)), squared(r));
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

    // extract returns one tile of r (tiles of `width` slots in periods of 4 * width) times its post-scale, spread over
    // all four tiles: one level, two rotations. mask is extract_mask's.
    CT extract(const Refreshed& r, const Const& mask, int width)
    {
        CT out = scale(r, mask);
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

    // pfold is fold over physical slots (a matvec's own fold, in its layouts' slots).
    CT pfold(CT c, int stride, int span)
    {
        for (int s2 = stride; s2 < span; s2 <<= 1)
            c = c + prot(c, s2);
        return c;
    }

    // unpack takes user u's slots of a batch (B users) ciphertext that holds nothing else (lane-masked) to the
    // physical slots of a B = 1 layout: user u's virtual slot v fills physical slots v * B .. v * B + B - 1 (rotated to
    // user 0, then spread right). A strided matvec (strided_input) reads it as the B = 1 input layout.
    CT unpack(const CT& c, int u, int B)
    {
        CT out = prot(c, u);
        for (int s2 = 1; s2 < B; s2 <<= 1)
            out = out + prot(out, -s2);
        return out;
    }

    // babies returns rotations 0..baby-1 of c, hoisted, at the depth their products take (c's pending rescale applied).
    std::vector<CT> babies(const CT& c, const Diagonals& D)
    {
        std::vector<int> shifts;
        for (int b = 1; b < D.baby; b++)
            shifts.push_back(b * D.stride);
        std::vector<CT> out{jit.settled(c)};
        if (!shifts.empty())
        {
            std::vector<CT> r = out[0].rotate_hoisted(shifts);
            n.rotations += shifts.size();
            out.insert(out.end(), r.begin(), r.end());
        }
        return out;
    }

    // adopt copies c, a settled ciphertext of another device's session, to this one.
    CT adopt(const CT& c)
    {
        ws5::Copied st;
        CT out = ws5::adopt(s, c, st);
        n.transfers++;
        n.transfer_ms += st.ms;
        n.transfer_bytes += st.bytes;
        return out;
    }

    // giant_group is giant step g of D for each user's baby steps (one fused pass each), with the diagonals
    // pre-encoded where setup kept the whole step's at this depth in `on` (D on this device), otherwise encoded now on
    // the device from the resident weights, once for every user.
    std::vector<CT> giant_group(const Diagonals& D, Diagonals::Copy& on, const std::vector<const std::vector<CT>*>& babs,
                                int g)
    {
        for (const std::vector<CT>* bab : babs)
            if (static_cast<int>(bab->size()) != D.baby)
                throw std::runtime_error(D.name + ": baby-step count mismatch");
        const int depth = (*babs[0])[0].depth();
        std::vector<const Plain*> cached(D.baby);
        for (int b = 0; b < D.baby; b++)
        {
            const int i = g * D.baby + b;
            cached[b] = on.gpu[i] && D.depth == depth ? on.gpu[i].get() : nullptr;
        }
        ws5::StepCounts sc;
        std::vector<CT> out = babs.size() == 1
                                  ? std::vector<CT>{jit.giant_step(*on.dev, D.baby, *babs[0], g * D.baby, cached, sc)}
                                  : jit.giant_steps(*on.dev, D.baby, babs, g * D.baby, cached, sc);
        n.diagonal_encodes += sc.encoded;
        n.cached_pt_muls += sc.cached;
        sample_memory();
        return out;
    }

    // A matvec job: Sum is sum_k Ds[k] xs[k], one result, the products summed before the giant-step rotations (one
    // matvec's rotations for the sum); Users is one matrix times each user's x, the diagonals encoded once for them
    // all; Matrices is each matrix times one x, from one set of baby steps.
    enum class Job { Sum, Users, Matrices };

    // giant_steps runs giant steps g0 <= g < g1 of a matvec job on this device (`rank`), from each x's hoisted baby
    // steps. Each result is its giant steps summed Horner-wise, rotated into place, settled.
    std::vector<CT> giant_steps(const std::vector<Diagonals*>& Ds, int rank, const std::vector<CT>& xs, Job job, int g0,
                                int g1)
    {
        const Diagonals& D0 = *Ds.at(0);
        std::vector<std::vector<CT>> babs;
        for (const CT& x : xs)
            babs.push_back(babies(x, D0));
        std::vector<const std::vector<CT>*> ptrs;
        for (const std::vector<CT>& b : babs)
            ptrs.push_back(&b);
        const size_t results = job == Job::Sum ? 1 : job == Job::Users ? xs.size() : Ds.size();
        std::vector<std::vector<std::unique_ptr<CT>>> groups(results);
        for (auto& gr : groups)
            gr.resize(g1 - g0);
        for (int g = g0; g < g1; g++)
        {
            if (job == Job::Users)
            {
                std::vector<CT> parts = giant_group(D0, Ds[0]->on(rank), ptrs, g);
                for (size_t u = 0; u < parts.size(); u++)
                    groups[u][g - g0] = std::make_unique<CT>(parts[u]);
                continue;
            }
            for (size_t k = 0; k < Ds.size(); k++)
            {
                CT part = giant_group(*Ds[k], Ds[k]->on(rank), {ptrs[job == Job::Sum ? k : 0]}, g)[0];
                std::unique_ptr<CT>& acc = groups[job == Job::Sum ? 0 : k][g - g0];
                acc = acc ? std::make_unique<CT>(*acc + part) : std::make_unique<CT>(part);
            }
        }
        std::vector<CT> out;
        for (auto& gr : groups)
        {
            std::unique_ptr<CT> total;
            for (int g = g1 - 1; g >= g0; g--)
            {
                if (total)
                    total = std::make_unique<CT>(prot(*total, D0.baby * D0.stride));
                total = total ? std::make_unique<CT>(*total + *gr[g - g0]) : std::move(gr[g - g0]);
            }
            out.push_back(jit.settled(g0 > 0 ? prot(*total, g0 * D0.baby * D0.stride) : *total));
        }
        return out;
    }

    // run_matvec computes a matvec job, each result's row partials folded and its bias (a vector in the output layout,
    // biases[i] for result i, or biases[0] for all; null for none) added. With a fleet, the giant steps split into one
    // contiguous range per device (sharded_giant_steps). matvec_ms is its wall time, joins included.
    std::vector<CT> run_matvec(const std::vector<Diagonals*>& Ds, const std::vector<CT>& xs_in, Job job,
                               const std::vector<const Const*>& biases)
    {
        const Diagonals& D0 = *Ds.at(0);
        if (xs_in.empty() || (job == Job::Sum && Ds.size() != xs_in.size()) || (job == Job::Users && Ds.size() != 1) ||
            (job == Job::Matrices && xs_in.size() != 1))
            throw std::runtime_error(D0.name + ": matvec job with mismatched matrices and inputs");
        for (const Diagonals* D : Ds)
            if (D->num != D0.num || D->baby != D0.baby || D->stride != D0.stride || D->fold_stride != D0.fold_stride ||
                D->fold_span != D0.fold_span)
                throw std::runtime_error(D->name + ": one matvec over matrices of different shapes");
        if (op_sync)
            s.synchronize();
        const double t0 = now_ms();
        std::vector<CT> xs;
        for (const CT& x : xs_in)
            xs.push_back(jit.settled(x));
        for (size_t k = 0; k < Ds.size(); k++)
            if (Ds[k]->depth < 0)
                Ds[k]->depth = xs.at(job == Job::Sum ? k : 0).depth();
        const int ranks = std::min(fleet_size(), D0.giants);
        std::vector<CT> totals =
            ranks > 1 ? sharded_giant_steps(Ds, xs, job, ranks) : giant_steps(Ds, 0, xs, job, 0, D0.giants);
        std::vector<CT> out;
        for (size_t i = 0; i < totals.size(); i++)
        {
            CT r = D0.fold_stride ? pfold(totals[i], D0.fold_stride, D0.fold_span) : totals[i];
            const Const* bias = biases.size() == 1 ? biases[0] : biases.at(i);
            if (bias)
                r = addk(r, *bias);
            track(r);
            out.push_back(r);
        }
        if (op_sync)
            s.synchronize();
        n.matvecs++;
        n.matvec_ms += now_ms() - t0;
        return out;
    }

    // matvec computes W x (+ bias).
    CT matvec(Diagonals& D, const CT& x, const Const* bias) { return run_matvec({&D}, {x}, Job::Sum, {bias})[0]; }

    // matvec_sum computes sum_k W_k x_k (+ bias) for matrices of one shape (diagonal count, stride, fold).
    CT matvec_sum(const std::vector<Diagonals*>& Ds, const std::vector<CT>& xs, const Const* bias)
    {
        return run_matvec(Ds, xs, Job::Sum, {bias})[0];
    }

    // matvec_users computes W x_u (+ bias) for every user's x_u, the diagonals encoded once for them all.
    std::vector<CT> matvec_users(Diagonals& D, const std::vector<CT>& xs, const Const* bias)
    {
        return run_matvec({&D}, xs, Job::Users, {bias});
    }

    // matvec_each computes W_k x (+ biases[k]) for matrices of one shape, from one set of x's baby steps.
    std::vector<CT> matvec_each(const std::vector<Diagonals*>& Ds, const CT& x, const std::vector<const Const*>& biases)
    {
        return run_matvec(Ds, {x}, Job::Matrices, biases);
    }

    // fan_out_users: a batch's users run their own circuits on several GPUs at once (fan_out); else one after another,
    // each spread over the fleet.
    bool fan_out_users = true;
    // fan_rank is the rank fan_out gives item i of n.
    int fan_rank(size_t i, size_t n) const
    {
        return static_cast<int>(i % static_cast<size_t>(std::min<long>(fleet_size(), static_cast<long>(n))));
    }

    // Defined after Fleet.
    int fleet_size() const;
    template <class F> std::vector<CT> fan_out(const std::vector<CT>& xs, F f);
    // A Seal is one carried-state vector to encrypt on device `rank`, dropped to `level` levels left.
    struct Seal
    {
        const Vec* v;
        int rank, level;
    };
    std::vector<Held> encrypt_on(const std::vector<Seal>& seals);
    std::map<const ChebNode*, CT> cheb_fleet(const std::vector<const ChebNode*>& subtrees, const std::map<int, CT>& pw,
                                             int need, const std::function<void()>& meanwhile);
    std::vector<CT> sharded_giant_steps(const std::vector<Diagonals*>& Ds, const std::vector<CT>& xs, Job job,
                                        int ranks);
    Held hold(const CT& c);
    std::vector<Held> refresh_held(const std::vector<Held>& cts, double bound, const std::string& site);
    std::vector<Vec> decrypt_held(const std::vector<Held>& cts);

    // cheb_multi evaluates each series of sets (all of one degree) at t (in [-1, 1] by calibration), sharing the
    // powers T_1, T_2, T_4, ... (see ChebSeries): depth ceil(log2(deg + 1)). On several GPUs a long series splits
    // (cheb_split_depth): every subtree `depth` splits below the root goes to one device, which evaluates it from its
    // copies of the powers it needs, and GPU 0 joins the subtrees' results with the powers above them (cheb_fleet).
    // keep >= 0: the results need only that many levels, so the argument drops to the series' depth plus keep first.
    std::vector<CT> cheb_multi(const CT& t_in, const std::vector<const ChebSeries*>& sets, const std::string& site,
                               int keep = -1)
    {
        const int deg = sets.at(0)->deg;
        for (const ChebSeries* c : sets)
            if (c->deg != deg)
                throw std::runtime_error(site + ": series of different degrees");
        CT t = ensure(t_in, cheb_depth(deg), 1.0, site);
        if (drop_early && keep >= 0)
            t = drop_to(t, cheb_depth(deg) + keep);
        std::map<int, CT> pw{{1, t}};
        auto powers = [&](int up_to) {
            for (int m = 2; m <= up_to; m <<= 1)
                if (!pw.count(m))
                {
                    CT sq = mul(pw.at(m / 2), pw.at(m / 2));
                    pw.emplace(m, sq + sq - 1.0);
                }
        };
        const int depth = cheb_split_depth(deg);
        std::map<const ChebNode*, CT> done;
        if (depth > 0)
        {
            std::vector<const ChebNode*> subtrees;
            for (const ChebSeries* c : sets)
                frontier(*c->root, depth, subtrees);
            int need = 1;
            for (const ChebNode* n : subtrees)
                need = std::max(need, top_power(*n));
            powers(need);
            done = cheb_fleet(subtrees, pw, need, [&] { powers(deg); });
        }
        powers(deg);
        std::vector<CT> out;
        for (const ChebSeries* c : sets)
        {
            CT r = cheb_node(*c->root, pw, done);
            track(r);
            out.push_back(r);
        }
        return out;
    }

    // cheb_split_min is the smallest subtree degree a series splits into over several GPUs (0: no split).
    int cheb_split_min = 15;

    // cheb_split_depth is how many times a degree-deg series halves over the fleet: as long as both halves have a
    // device each and keep degree >= cheb_split_min.
    int cheb_split_depth(int deg) const
    {
        if (cheb_split_min <= 0)
            return 0;
        int depth = 0;
        while ((2 << depth) <= fleet_size() && ((deg + 1) >> (depth + 1)) >= cheb_split_min + 1)
            depth++;
        return depth;
    }

    // frontier lists the nodes `depth` splits below node (or the leaves above that).
    static void frontier(const ChebNode& node, int depth, std::vector<const ChebNode*>& out)
    {
        if (depth == 0 || !node.m)
        {
            out.push_back(&node);
            return;
        }
        frontier(*node.q, depth - 1, out);
        if (node.r)
            frontier(*node.r, depth - 1, out);
    }

    // top_power is the largest power of T a subtree multiplies by (1 for a leaf).
    static int top_power(const ChebNode& node) { return node.m ? node.m : 1; }

    // cheb_node evaluates node from the powers pw; a subtree in done is already evaluated.
    CT cheb_node(const ChebNode& node, const std::map<int, CT>& pw, const std::map<const ChebNode*, CT>& done = {})
    {
        if (auto it = done.find(&node); it != done.end())
            return it->second;
        if (!node.m)
            return addk(mulk(pw.at(1), node.c1), node.c0);
        CT high = node.r ? mul(pw.at(node.m), cheb_node(*node.r, pw, done)) : mulk(pw.at(node.m), node.top);
        return cheb_node(*node.q, pw, done) + high;
    }

    CT cheb(const CT& t, const ChebSeries& c, const std::string& site, int keep = -1)
    {
        return cheb_multi(t, {&c}, site, keep)[0];
    }

    Fleet* fleet = nullptr;
    // A peer's own Ops: its Peer and rank (the primary's: none, 0).
    Peer* self = nullptr;
    int rank = 0;
};

class Peer
{
  public:
    explicit Peer(int device) : device_(device), thread_([this] { loop(); }) {}
    ~Peer()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    Peer(const Peer&) = delete;
    Peer& operator=(const Peer&) = delete;

    // run posts f to the peer's thread; its result (or exception) arrives through the future.
    template <class F> auto run(F f) -> std::future<decltype(f())>
    {
        using R = decltype(f());
        auto task = std::make_shared<std::packaged_task<R()>>(std::move(f));
        std::future<R> out = task->get_future();
        post([task] { (*task)(); });
        return out;
    }

    void post(std::function<void()> f)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(f));
        }
        cv_.notify_one();
    }

    int device() const { return device_; }

    // The peer's session, Jit and Ops, made and released by tasks on its thread. folded totals the counts folded into
    // the primary's (this device's share of the work).
    std::unique_ptr<Session> session;
    std::unique_ptr<ws5::Jit> jit;
    std::unique_ptr<Ops> ops;
    Counts folded;

  private:
    void loop()
    {
        ws5::use_device(device_);
        for (;;)
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty())
                    return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            // The task, and whatever it captured, is released here, on this device's thread.
            task();
            bool idle;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                idle = queue_.empty();
            }
            if (idle && jit)
                jit->idle();
        }
    }

    int device_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    bool stop_ = false;
    std::thread thread_;
};

void dispose_on(Peer& p, std::shared_ptr<void> v)
{
    p.post([v = std::move(v)] {});
}

// Fleet is the primary GPU (rank 0, the main thread's) and its peers (ranks 1..size-1, device r on rank r).
struct Fleet
{
    std::vector<std::unique_ptr<Peer>> peers;

    int size() const { return static_cast<int>(peers.size()) + 1; }
    Peer& peer(int rank) { return *peers.at(rank - 1); }

    // fold moves peer r's counts (and refresh log) since the last fold into the primary's.
    void fold(Ops& primary, int r)
    {
        Peer& p = peer(r);
        primary.n = primary.n.plus(p.ops->n);
        p.folded = p.folded.plus(p.ops->n);
        p.ops->n = Counts{};
        for (const json& e : p.ops->refreshes)
            primary.refreshes.push_back(e);
        p.ops->refreshes = json::array();
    }

    // gather waits for every peer's part (so none still reads the caller's data when one failed), hands each to take
    // in rank order (parts[i] from rank i + 1), and releases each on its own device's thread.
    template <class T, class F> void gather(std::vector<std::future<T>>& parts, F take)
    {
        for (auto& f : parts)
            f.wait();
        std::exception_ptr error;
        for (size_t i = 0; i < parts.size(); i++)
        {
            try
            {
                auto v = std::make_shared<T>(parts[i].get());
                if (!error)
                    take(i, *v);
                dispose_on(peer(static_cast<int>(i) + 1), std::move(v));
            }
            catch (...)
            {
                if (!error)
                    error = std::current_exception();
            }
        }
        if (error)
            std::rethrow_exception(error);
    }

    ~Fleet()
    {
        for (auto& p : peers)
        {
            Peer* q = p.get();
            q->run([q] {
                 q->ops.reset();
                 q->jit.reset();
                 q->session.reset();
             }).wait();
        }
    }
};

// WaitAll waits, when it goes out of scope, for every future still pending (peer tasks that read the caller's data).
template <class T> struct WaitAll
{
    std::vector<std::future<T>>& futures;
    ~WaitAll()
    {
        for (auto& f : futures)
            if (f.valid())
                f.wait();
    }
};

int Ops::fleet_size() const { return fleet ? fleet->size() : 1; }

// sharded_giant_steps splits a matvec job's giant steps into one contiguous range per rank: each peer copies the
// inputs, forms its own baby steps and returns its range's results (rotated into place), which the primary copies back
// and adds to its own.
// A peer copies device memory only once the device that wrote it has finished: each fork synchronizes the primary
// first, and each peer task synchronizes its device before it returns what it made.
std::vector<CT> Ops::sharded_giant_steps(const std::vector<Diagonals*>& Ds, const std::vector<CT>& xs, Job job,
                                         int ranks)
{
    const int giants = Ds.at(0)->giants;
    s.synchronize();
    std::vector<std::future<std::vector<CT>>> parts;
    for (int r = 1; r < ranks; r++)
    {
        Peer& p = fleet->peer(r);
        const std::pair<int, int> g = giant_range(giants, ranks, r);
        parts.push_back(p.run([&Ds, &xs, job, &p, r, g] {
            Ops& po = *p.ops;
            std::vector<CT> mine;
            for (const CT& x : xs)
                mine.push_back(po.adopt(x));
            std::vector<CT> part = po.giant_steps(Ds, r, mine, job, g.first, g.second);
            po.s.synchronize();
            return part;
        }));
    }
    std::vector<CT> total;
    try
    {
        const std::pair<int, int> g = giant_range(giants, ranks, 0);
        if (g.first < g.second)
            total = giant_steps(Ds, 0, xs, job, g.first, g.second);
    }
    catch (...)
    {
        try
        {
            fleet->gather(parts, [](size_t, const std::vector<CT>&) {});
        }
        catch (...)
        {
        }
        throw;
    }
    fleet->gather(parts, [&](size_t, const std::vector<CT>& part) {
        if (total.empty())
        {
            for (const CT& c : part)
                total.push_back(adopt(c));
            return;
        }
        for (size_t i = 0; i < total.size(); i++)
            total[i] = total[i] + adopt(part.at(i));
    });
    for (int r = 1; r < ranks; r++)
        fleet->fold(*this, r);
    return total;
}

// cheb_fleet evaluates subtree i of a series on rank i mod ranks: every peer copies the powers up to need (settled, on
// GPU 0) and evaluates its subtrees; GPU 0 runs meanwhile (the powers above need) and then its own subtrees, and copies
// the peers' results back.
std::map<const ChebNode*, CT> Ops::cheb_fleet(const std::vector<const ChebNode*>& subtrees, const std::map<int, CT>& pw,
                                              int need, const std::function<void()>& meanwhile)
{
    const int ranks = std::min(fleet_size(), static_cast<int>(subtrees.size()));
    std::vector<std::pair<int, CT>> low;
    for (const auto& [m, c] : pw)
        if (m <= need)
            low.emplace_back(m, jit.settled(c));
    s.synchronize();
    std::vector<std::vector<const ChebNode*>> mine(ranks);
    for (size_t i = 0; i < subtrees.size(); i++)
        mine[i % ranks].push_back(subtrees[i]);
    std::vector<std::future<std::vector<CT>>> parts;
    for (int r = 1; r < ranks; r++)
    {
        Peer& p = fleet->peer(r);
        parts.push_back(p.run([&p, &low, nodes = mine[r], B = lanes] {
            Ops& po = *p.ops;
            Ops::WithLanes scope(po, B);
            std::map<int, CT> ppw;
            for (const auto& [m, c] : low)
                ppw.emplace(m, po.adopt(c));
            std::vector<CT> out;
            for (const ChebNode* n : nodes)
                out.push_back(po.jit.settled(po.cheb_node(*n, ppw)));
            po.s.synchronize();
            return out;
        }));
    }
    std::map<const ChebNode*, CT> done;
    try
    {
        meanwhile();
        for (const ChebNode* n : mine[0])
            done.emplace(n, cheb_node(*n, pw));
    }
    catch (...)
    {
        try
        {
            fleet->gather(parts, [](size_t, const std::vector<CT>&) {});
        }
        catch (...)
        {
        }
        throw;
    }
    fleet->gather(parts, [&](size_t i, const std::vector<CT>& part) {
        const std::vector<const ChebNode*>& nodes = mine.at(i + 1);
        for (size_t j = 0; j < nodes.size(); j++)
            done.emplace(nodes[j], adopt(part.at(j)));
    });
    for (int r = 1; r < ranks; r++)
        fleet->fold(*this, r);
    return done;
}

// fan_out evaluates f(ops, x_i, i) for each x_i of xs, item i on rank fan_rank(i) with that rank's Ops (x_i copied
// there) at this Ops' lane count, and returns the results on GPU 0. GPU 0's own items run with the fleet set aside, so
// nothing inside them spreads over the fleet again. f runs on several threads at once.
template <class F> std::vector<CT> Ops::fan_out(const std::vector<CT>& xs, F f)
{
    const int ranks = std::min(fleet_size(), static_cast<int>(xs.size()));
    std::vector<CT> out(xs.size());
    if (ranks <= 1)
    {
        for (size_t i = 0; i < xs.size(); i++)
            out[i] = f(*this, xs[i], i);
        return out;
    }
    std::vector<CT> in;
    for (const CT& x : xs)
        in.push_back(jit.settled(x));
    s.synchronize();
    std::vector<std::future<std::vector<CT>>> parts;
    for (int r = 1; r < ranks; r++)
    {
        Peer& p = fleet->peer(r);
        parts.push_back(p.run([&p, &in, &f, r, ranks, B = lanes] {
            Ops& po = *p.ops;
            Ops::WithLanes scope(po, B);
            std::vector<CT> mine;
            for (size_t i = r; i < in.size(); i += ranks)
                mine.push_back(po.jit.settled(f(po, po.adopt(in[i]), i)));
            po.s.synchronize();
            return mine;
        }));
    }
    Fleet* const saved = fleet;
    try
    {
        fleet = nullptr;
        for (size_t i = 0; i < in.size(); i += ranks)
            out[i] = f(*this, in[i], i);
        fleet = saved;
    }
    catch (...)
    {
        fleet = saved;
        try
        {
            fleet->gather(parts, [](size_t, const std::vector<CT>&) {});
        }
        catch (...)
        {
        }
        throw;
    }
    fleet->gather(parts, [&](size_t k, const std::vector<CT>& mine) {
        const size_t r = k + 1;
        for (size_t j = 0; j < mine.size(); j++)
            out[r + j * ranks] = adopt(mine[j]);
    });
    for (int r = 1; r < ranks; r++)
        fleet->fold(*this, r);
    return out;
}

// encrypt_on encrypts each seal on its device, every device at once (encryption samples its noise on the host, about
// 30 ms a ciphertext, so a batch's carried state took minutes on GPU 0 alone).
std::vector<Held> Ops::encrypt_on(const std::vector<Seal>& seals)
{
    std::vector<Held> out(seals.size());
    const int ranks = fleet_size();
    std::vector<int> busy;
    std::vector<std::future<std::vector<Held>>> parts;
    WaitAll<std::vector<Held>> guard{parts};
    for (int r = 1; r < ranks; r++)
    {
        if (std::none_of(seals.begin(), seals.end(), [r](const Seal& x) { return x.rank == r; }))
            continue;
        Peer& p = fleet->peer(r);
        busy.push_back(r);
        parts.push_back(p.run([&p, &seals, r] {
            Ops& po = *p.ops;
            std::vector<Held> mine;
            for (const Seal& x : seals)
                if (x.rank == r)
                    mine.push_back(po.hold(po.drop_to(po.enc(*x.v), x.level)));
            po.s.synchronize();
            return mine;
        }));
    }
    for (size_t i = 0; i < seals.size(); i++)
        if (seals[i].rank == 0)
            out[i] = hold(drop_to(enc(*seals[i].v), seals[i].level));
    s.synchronize();
    for (size_t k = 0; k < busy.size(); k++)
    {
        std::vector<Held> mine = parts[k].get();
        size_t j = 0;
        for (size_t i = 0; i < seals.size(); i++)
            if (seals[i].rank == busy[k])
                out[i] = std::move(mine.at(j++));
        fleet->fold(*this, busy[k]);
    }
    return out;
}

// hold keeps c (this rank's) as a Held: a peer's is released on the peer's thread.
Held Ops::hold(const CT& c)
{
    if (!self)
        return {std::make_shared<const CT>(c), 0};
    Peer* p = self;
    return {std::shared_ptr<const CT>(new CT(c), [p](const CT* x) { p->post([x] { delete x; }); }), rank};
}

// refresh_held refreshes every carried-state ciphertext of cts (|c| <= bound) at site, each on the device holding it.
std::vector<Held> Ops::refresh_held(const std::vector<Held>& cts, double bound, const std::string& site)
{
    std::vector<Held> out(cts.size());
    const int ranks = fleet_size();
    std::vector<std::future<std::vector<Held>>> parts;
    WaitAll<std::vector<Held>> guard{parts};
    for (int r = 1; r < ranks; r++)
    {
        Peer& p = fleet->peer(r);
        parts.push_back(p.run([&cts, &p, &site, r, bound] {
            Ops& po = *p.ops;
            std::vector<Held> mine;
            for (const Held& h : cts)
                if (h.rank == r)
                    mine.push_back(po.hold(po.refresh(*h.ct, bound, site)));
            po.s.synchronize();
            return mine;
        }));
    }
    for (size_t k = 0; k < cts.size(); k++)
        if (cts[k].rank == 0)
            out[k] = hold(refresh(*cts[k].ct, bound, site));
    s.synchronize();
    for (int r = 1; r < ranks; r++)
    {
        std::vector<Held> mine = parts[r - 1].get();
        size_t j = 0;
        for (size_t k = 0; k < cts.size(); k++)
            if (cts[k].rank == r)
                out[k] = std::move(mine.at(j++));
    }
    for (int r = 1; r < ranks; r++)
        fleet->fold(*this, r);
    return out;
}

// decrypt_held decrypts each of cts on the device holding it (every session holds the secret key).
std::vector<Vec> Ops::decrypt_held(const std::vector<Held>& cts)
{
    std::vector<Vec> out(cts.size());
    const int ranks = fleet_size();
    std::vector<std::future<std::vector<Vec>>> parts;
    WaitAll<std::vector<Vec>> guard{parts};
    for (int r = 1; r < ranks; r++)
    {
        Peer& p = fleet->peer(r);
        parts.push_back(p.run([&cts, &p, r] {
            std::vector<Vec> mine;
            for (const Held& h : cts)
                if (h.rank == r)
                    mine.push_back(p.session->decrypt(*h.ct));
            return mine;
        }));
    }
    for (size_t k = 0; k < cts.size(); k++)
        if (cts[k].rank == 0)
            out[k] = s.decrypt(*cts[k].ct);
    for (int r = 1; r < ranks; r++)
    {
        std::vector<Vec> mine = parts[r - 1].get();
        size_t j = 0;
        for (size_t k = 0; k < cts.size(); k++)
            if (cts[k].rank == r)
                out[k] = std::move(mine.at(j++));
    }
    return out;
}

Vec coeffs_of(const json& j) { return j.get<Vec>(); }

// A norm's inverse RMS is WS2's soft norm: a Chebyshev series y in the variance v over its calibrated domain, then
// newton_steps Newton steps y <- y (3 - v y^2) / 2 = y (1.5 + (h y) y) with h = -v / 2. h y ~ -sqrt(v) / 2 keeps
// every intermediate inside the CKKS range where y^2 ~ 1 / v would not. The norm's gain is folded into the matrix
// that consumes it, and the last Newton step into the product with x: x y (1.5 + (h y) y), with x y formed beside
// h y. So a step takes 3 levels and the last one with the product 2, where the gain and the product took 1 + 3 + 1.
int newton_steps(const json& cfg) { return cfg.value("newton_steps", 0); }

// norm_levels_used is the levels normalize takes from its input x (see normalize): x^2 and the series argument (2),
// the series, and the product with x (1) or the Newton steps (3 each, the last one with the product).
int norm_levels_used(const json& cfg, const ChebSeries& series)
{
    const int steps = newton_steps(cfg);
    return 2 + series.depth() + (steps ? 3 * steps : 1);
}

// NormKeep is what a norm's consumer needs of its output (drop_early): `need` levels to go on without a refresh, and
// `refreshed` when it refreshes anyway. A norm whose output would fall short of need keeps only refreshed; one that
// reaches need keeps need. The norm's input drops accordingly, so the norm itself carries no level it would lose.
struct NormKeep
{
    int need = -1, refreshed = -1;
    bool active() const { return drop_early && need >= 0; }
    int target(int have) const { return have < need ? refreshed : need; }
};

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

// rms_norm is x * inv_rms(sum(x^2)/d + eps), x tiled with period tile_size; the gain is the caller's. The ciphertext
// holds x * unit (|x| <= max_abs): normalization is scale-free up to eps, so the argument t is that of the true
// variance, the series times 1 / unit gives the inverse RMS of x * unit, and x * unit times it is x * inv_rms. unit *
// max_abs must keep (x unit)^2 inside the CKKS range (|m| < 2^19 at scale 2^40 over a 60-bit last prime): a late
// layer's residual stream reaches |x| ~ 1000, so a stack layer normalizes its input in refresh units (input_unit).
// NormParts are a norm's input x (with the levels the norm needs), its series y and its Newton constant h.
struct NormParts
{
    CT x, y, h;
    int steps;
};

NormParts rms_norm_parts(Ops& o, Constants& k, const CT& x_in, double max_abs, int d, int tile_size, const json& cfg,
                         const std::string& site, double unit, NormKeep keep = {})
{
    if (max_abs * unit > 300.0)
        throw std::runtime_error("rms_norm input bound " + std::to_string(max_abs * unit) +
                                 " squares outside the CKKS range");
    const ChebSeries& series = k.cheb("rms_norm:" + exact_key(unit), [&] {
        return ChebSeries::scalar(scaled(coeffs_of(cfg.at("cheb_coeffs")), 1.0 / unit));
    });
    CT x = o.ensure(x_in, norm_input_levels(cfg, series.deg), max_abs * unit, site + ":norm_input");
    if (keep.active())
    {
        const int used = norm_levels_used(cfg, series);
        x = o.drop_to(x, std::max(norm_input_levels(cfg, series.deg), keep.target(x.levels_left() - used) + used));
    }
    double eps = cfg.at("eps"), vmin = cfg.at("v_min"), vmax = cfg.at("v_max");
    double span = vmax - vmin;
    CT sum = o.fold(o.mul(x, x), 1, tile_size);
    CT t = o.mulc(sum, 2.0 / (span * d * unit * unit)) + (2.0 * eps - vmin - vmax) / span;
    CT y = o.cheb(t, series, site + ":norm");
    return {x, y, o.mulc(sum, -0.5 / d) + (-0.5 * eps * unit * unit), newton_steps(cfg)};
}

CT rms_norm(Ops& o, Constants& k, const CT& x_in, double max_abs, int d, int tile_size, const json& cfg,
            const std::string& site, double unit = 1.0, NormKeep keep = {})
{
    NormParts n = rms_norm_parts(o, k, x_in, max_abs, d, tile_size, cfg, site, unit, keep);
    return normalize(o, n.x, n.y, n.h, n.steps);
}

// input_unit is the refresh units of a block input bounded by bound: 2^-k with 2^k >= 1.25 bound.
double input_unit(double bound) { return std::ldexp(1.0, -log2_range(bound)); }

// block_norm normalizes a block's input: a stack layer refreshes it (site) into refresh units and normalizes it there;
// the residual still adds the input as it came.
CT block_norm(Ops& o, Constants& k, const CT& x, bool refresh, const Fixture& f, int d, int tile,
              const std::string& site, NormKeep keep = {})
{
    const double bound = f.bound("input"), unit = refresh ? input_unit(bound) : 1.0;
    const CT in = refresh ? o.refresh(x, bound, site, unit) : x;
    return rms_norm(o, k, in, bound, d, tile, f.meta.at("norm"), f.name, unit, keep);
}

// block_norm_users is block_norm of a batch (o.lanes users), returned per user: user u's normalized vector on its own
// slots, zero on the others. The batch shares the sum of squares, the series and the Newton steps; each user's mask
// meets x, which holds more levels than y, so the masks cost no level.
std::vector<CT> block_norm_users(Ops& o, Constants& k, const CT& x, bool refresh, const Fixture& f, int d, int tile,
                                 const std::string& site, NormKeep keep = {})
{
    const double bound = f.bound("input"), unit = refresh ? input_unit(bound) : 1.0;
    const CT in = refresh ? o.refresh(x, bound, site, unit) : x;
    NormParts n = rms_norm_parts(o, k, in, bound, d, tile, f.meta.at("norm"), f.name, unit, keep);
    std::vector<CT> out;
    for (int u = 0; u < o.lanes; u++)
        out.push_back(normalize(o, o.mulk(n.x, o.lane_const(u)), n.y, n.h, n.steps));
    return out;
}

// group_norm normalizes `groups` groups of group_size channels interleaved at stride `stride` (group g on the slots
// = g mod stride), one inverse RMS per group; the gain is the caller's. x holds `copies` copies of every channel in
// its span (a fold over span at stride `stride` leaves copies x each group's sum of squares in every slot of the
// group), each group g divided by in_scale[g] (|x| <= 1, so x^2 stays well inside the CKKS range). Normalization is
// scale-free up to eps, so the norm runs on x as it is: the series argument t is that of the true variance, and the
// series times in_scale gives y' = in_scale / sqrt(v) = 1 / sqrt(v / in_scale^2), the inverse RMS of x, of order one.
// Keeping y at 1 / sqrt(v) (2^-10 for some groups) and in_scale in out_proj's weights cost the H100 10x output error:
// CKKS noise is absolute, so every product after the refresh lost in_scale in relative precision.
CT group_norm(Ops& o, Constants& k, const CT& x_in, const Vec& in_scale, int groups, int group_size, int stride,
              int span, int copies, const json& cfg, const std::string& site, int keep = -1)
{
    const int slots = o.slots;
    const double eps = cfg.at("eps");
    auto per_slot = [&](auto value) {
        Vec v(slots, 0.0);
        for (int g = 0; g < std::min(groups, stride); g++)
        {
            const double x = value(g);
            for (int i = g; i < slots; i += stride)
                v[i] = x;
        }
        return v;
    };
    const ChebSeries& series = k.cheb("group_norm", [&] {
        const json& c = cfg.at("cheb_coeffs");
        std::vector<Vec> coeff;
        for (size_t j = 0; j < c[0].size(); j++)
            coeff.push_back(per_slot([&](int g) { return c[g][j].get<double>() * in_scale[g]; }));
        return ChebSeries::of(coeff);
    });
    CT x = o.ensure(x_in, norm_input_levels(cfg, series.deg), 1.0, site + ":group_norm_input");
    if (drop_early && keep >= 0)
        x = o.drop_to(x, std::max(norm_input_levels(cfg, series.deg), keep + norm_levels_used(cfg, series)));
    CT sum = o.fold(o.mul(x, x), stride, span);
    // v = v_per_sum[g] * sum + eps
    auto v_per_sum = [&](int g) { return in_scale[g] * in_scale[g] / (static_cast<double>(group_size) * copies); };
    auto lo = [&](int g) { return cfg.at("v_min")[g].get<double>(); };
    auto hi = [&](int g) { return cfg.at("v_max")[g].get<double>(); };
    const Const& t_scale = k.vec("group_norm:t_scale", [&] {
        return per_slot([&](int g) { return 2.0 * v_per_sum(g) / (hi(g) - lo(g)); });
    });
    const Const& t_off = k.vec("group_norm:t_off", [&] {
        return per_slot([&](int g) { return (2.0 * eps - lo(g) - hi(g)) / (hi(g) - lo(g)); });
    });
    const Const& h_scale = k.vec("group_norm:h_scale", [&] {
        return per_slot([&](int) { return -0.5 / (static_cast<double>(group_size) * copies); });
    });
    const Const& h_off = k.vec("group_norm:h_off", [&] {
        return per_slot([&](int g) { return -0.5 * eps / (in_scale[g] * in_scale[g]); });
    });
    CT t = o.addk(o.mulk(sum, t_scale), t_off);
    CT y = o.cheb(t, series, site + ":group_norm");
    // h' = -v / (2 in_scale^2), the Newton constant for y'.
    CT h = o.addk(o.mulk(sum, h_scale), h_off);
    return normalize(o, x, y, h, newton_steps(cfg));
}

struct Block
{
    virtual ~Block() = default;
    // encrypt_state encrypts the carried state the next pass starts from, each ciphertext dropped to the level the
    // block consumes it at (recorded by the first eval: mod_drop is exact, and the consuming operation drops to it
    // anyway).
    virtual void encrypt_state(Ops&) {}
    // advance, in place of encrypt_state, makes the state the last eval (and refresh) left the state the next token
    // starts from: a decode step carries the previous step's encrypted state.
    virtual void advance(Ops&) {}
    // state_levels_left is the fewest levels the last eval left the carried state's last consumer (-1: no state); at 0
    // the next step needs refresh_state first, since a carried state loses a level per step.
    virtual int state_levels_left() const { return -1; }
    virtual std::vector<CT> eval(Ops&, const std::vector<CT>&, bool refresh_input) = 0;
    // refresh_state refreshes the state the last eval left for the next token and reports it (null: no state).
    virtual json refresh_state(Ops&) { return nullptr; }
    // decrypt_states returns each carried state the last eval (and refresh) left, by name (a batch's per user:
    // lane<u>.<name>).
    virtual std::vector<std::pair<std::string, Vec>> decrypt_states(Ops&) { return {}; }
    virtual std::string mode() const = 0;
    virtual std::vector<Diagonals*> matrices() = 0;
    json phases = json::object();
    // The block's constants built on first use (norm series and the like); the rest are members built with it.
    Constants consts;
};

// PhaseClock records a block's phases: wall time (after a synchronize) and op counts, summed over repeated marks of a
// phase (a batch's per-user circuits).
struct PhaseClock
{
    Ops& o;
    json& phases;
    double t = now_ms();
    Counts c = o.n;

    void mark(const std::string& name)
    {
        if (op_sync)
            o.s.synchronize();
        const double ms = now_ms() - t;
        const json ops = o.n.minus(c).to_json();
        phases[name + "_ms"] = phases.value(name + "_ms", 0.0) + ms;
        json& acc = phases[name + "_ops"];
        if (acc.is_null())
            acc = ops;
        else
            for (auto& [k, v] : ops.items())
                acc[k] = acc[k].get<double>() + v.get<double>();
        t = now_ms();
        c = o.n;
    }
};

// A batch of B users whose blocks keep a B = 1 circuit per user (Mamba, attention: their state and in_proj output
// fill a ciphertext per user) shares the block's norm and its weights. The norm runs on the batch (block_norm_users);
// each user's normalized input is unpacked (Ops::unpack) and multiplied by the B = 1 input matrix read with stride B
// (strided_input); the per-user circuit's output goes through a matrix whose rows repeat the batch's virtual layout
// (repeated_output), and pack_users moves every user's result into its own slots. Both matrices' diagonals are
// encoded once per batch (Ops::matvec_users).

// strided_input lets a B = 1 matvec whose input is tiled with period num read an unpacked user input: its entry e on
// physical slots e B .. e B + B - 1. Diagonal i then steps i B slots, so slot s meets entries s / B .. s / B + num - 1.
void strided_input(Diagonals& D, int B)
{
    Layout cols(D.cols.size());
    for (size_t p = 0; p < cols.size(); p++)
        cols[p] = D.cols[p / B];
    D.cols = cols;
    D.stride = B;
    if (!D.covers())
        throw std::runtime_error(D.name + ": the strided input layout does not cover the matrix");
}

// repeated_output is a matvec from a plain tiled input (period in_period) to one user's part of the batch layout:
// virtual slot v (entry v mod ph) on physical slots v B .. v B + B - 1. Diagonal i steps i B slots and a fold over B
// neighbours sums a row's partials, so slot v B holds the dot product over in_period consecutive input slots with
// in_period / B diagonals (pack_users keeps those slots).
Diagonals repeated_output(std::string name, Packing pack, int d_out, int d_in, int ph, int in_period, int slots, int B)
{
    Layout rows(slots), cols = tiled_layout(slots, in_period, d_in);
    for (int p = 0; p < slots; p++)
    {
        const int e = (p / B) % ph;
        rows[p] = e < d_out ? e : -1;
    }
    Diagonals D(std::move(name), std::move(pack), d_out, d_in, rows, cols, in_period / B, 1, B);
    D.stride = B;
    if (!D.covers(7 * B))
        throw std::runtime_error(D.name + ": the repeated output layout does not cover the matrix");
    return D;
}

// pack_mask keeps slot v B of a repeated_output result D where its row is used.
Const pack_mask(const Diagonals& D)
{
    Vec m(D.rows.size(), 0.0);
    for (size_t p = 0; p < m.size(); p += D.stride)
        m[p] = D.rows[p] >= 0 ? 1.0 : 0.0;
    return Const(m);
}

// pack_users moves each user's repeated_output result D (B users) to its slots of one batch ciphertext: slot v B to
// v B + u. mask is pack_mask(D).
CT pack_users(Ops& o, const std::vector<CT>& outs, const Diagonals& D, const Const& mask)
{
    const int B = static_cast<int>(outs.size());
    if (D.stride != B)
        throw std::runtime_error(D.name + ": packs a batch of " + std::to_string(D.stride));
    std::unique_ptr<CT> acc;
    for (size_t u = 0; u < outs.size(); u++)
    {
        CT part = o.prot(o.mulk(outs[u], mask), -static_cast<int>(u));
        acc = acc ? std::make_unique<CT>(*acc + part) : std::make_unique<CT>(part);
    }
    return *acc;
}

// MLP: up_proj writes the replicated layout down_proj reads (each 4096-slot block holds one 2048-entry chunk of the
// intermediate vector twice), so down_proj needs pi * ph / slots diagonals (2048) instead of min(pi, ph) (4096). A
// shape for which that layout does not cover the matrix keeps the tiled layouts. When the intermediate vector does not
// fit the slots (a batch of 4 or 8 users: 8192 or 4096 virtual slots each), it is split into pi / slots chunks of
// `slots` entries, one ciphertext each: up_proj chunk k writes entries k * slots onward, ReLU^2 runs per chunk, and
// down_proj sums the chunks' products before its giant-step rotations (Ops::matvec_sum).
struct MLP : Block
{
    const Fixture& f;
    int dm, di, ph, pi;
    // upb[k]: chunk k's up_proj bias, in up_proj's output layout (none when null); downb likewise.
    std::vector<std::unique_ptr<Const>> upb;
    std::unique_ptr<Const> downb;
    std::vector<Diagonals> d_up, d_down;
    ChebSeries relu2;
    bool replicated = false;

    MLP(const Fixture& fx, int slots) : f(fx)
    {
        dm = f.meta.at("hidden_size");
        di = f.meta.at("intermediate_size");
        ph = next_pow2(dm);
        pi = next_pow2(di);
        double inv = 1.0 / f.meta.at("relu2").at("bound").get<double>();
        const Packing up = Packing::of(f.raw("up_proj"), di, dm).scale_rows(inv).scale_cols(f.tensor("norm_weight"));
        const Packing down = Packing::of(f.raw("down_proj"), dm, di);
        const int chunks = pi > slots ? pi / slots : 1;
        d_up.reserve(chunks);
        d_down.reserve(chunks);
        const Vec up_bias = f.has("up_bias") ? scaled(f.tensor("up_bias"), inv) : Vec();
        if (chunks > 1)
        {
            if (ph > slots)
                throw std::runtime_error(f.name + ": the hidden vector does not fit the slots");
            for (int k = 0; k < chunks; k++)
            {
                Packing uk = up, dk = down;
                uk.packed_rows(slots);
                dk.packed_cols(slots);
                for (int r = 0; r < slots && k * slots + r < di; r++)
                {
                    uk.row_src[r] = k * slots + r;
                    uk.row_scale[r] = inv;
                    dk.col_src[r] = k * slots + r;
                    dk.col_scale[r] = 1.0;
                }
                const std::string sfx = ":chunk" + std::to_string(k);
                d_up.push_back(Diagonals::tiled(f.name + ":up_proj" + sfx, std::move(uk), slots, dm, ph, slots, slots));
                d_down.push_back(Diagonals::tiled(f.name + ":down_proj" + sfx, std::move(dk), dm, slots, slots, ph, slots));
                Vec chunk_bias(slots, 0.0);
                for (int r = 0; r < slots && k * slots + r < di && !up_bias.empty(); r++)
                    chunk_bias[r] = up_bias[k * slots + r];
                upb.push_back(up_bias.empty() ? nullptr : std::make_unique<Const>(d_up.back().pack_out(chunk_bias)));
            }
        }
        else
        {
            const long m = static_cast<long>(pi) * ph / slots;
            if (pi > ph && m >= 1 && ph % m == 0 && static_cast<long>(pi) * ph % slots == 0)
            {
                Layout inter = replicated_layout(slots, ph, static_cast<int>(m), di);
                d_up.push_back(Diagonals(f.name + ":up_proj", up, di, dm, inter, tiled_layout(slots, ph, dm), ph, 0, 0));
                d_down.push_back(Diagonals(f.name + ":down_proj", down, dm, di, tiled_layout(slots, ph, dm), inter,
                                           static_cast<int>(m), ph, slots));
                replicated = d_up[0].covers() && d_down[0].covers();
                if (!replicated)
                    d_up.clear(), d_down.clear();
            }
            if (!replicated)
            {
                d_up.push_back(Diagonals::tiled(f.name + ":up_proj", up, di, dm, ph, pi, slots));
                d_down.push_back(Diagonals::tiled(f.name + ":down_proj", down, dm, di, pi, ph, slots));
            }
            upb.push_back(up_bias.empty() ? nullptr : std::make_unique<Const>(d_up[0].pack_out(up_bias)));
        }
        for (size_t k = 0; k < d_up.size(); k++)
            if (!d_up[k].covers() || !d_down[k].covers())
                throw std::runtime_error(f.name + ": MLP layouts do not cover the matrices");
        if (f.has("down_bias"))
            downb = std::make_unique<Const>(d_down[0].pack_out(f.tensor("down_bias")));
        relu2 = ChebSeries::scalar(coeffs_of(f.meta.at("relu2").at("cheb_coeffs")));
    }

    std::string mode() const override { return "poly_relu2"; }
    std::vector<Diagonals*> matrices() override
    {
        std::vector<Diagonals*> out;
        for (Diagonals& d : d_up)
            out.push_back(&d);
        for (Diagonals& d : d_down)
            out.push_back(&d);
        return out;
    }

    // The ReLU^2 argument is refreshed unless it holds the series, down_proj and the next refresh's pre-scale. Its
    // series leaves more levels than the block needs after it, so down_proj runs at OUTPUT_LEVELS + 1: the next layer's
    // input refresh takes a pre-scale and the slim cubic pre-correction. The residual adds the input as it came: a
    // refreshed input feeds only the norm (see run_pass).
    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        PhaseClock clock{o, phases};
        phases["down_proj_diagonals"] = d_down[0].num * static_cast<int>(d_down.size());
        phases["intermediate_ciphertexts"] = d_up.size();
        // up_proj's output reaches ReLU^2's refresh with what the norm left less one; short of the series' levels it is
        // refreshed anyway, and then needs only the refresh's input levels.
        const int relu_need = cheb_depth(relu2.deg) + OUTPUT_LEVELS + 1;
        CT normed = block_norm(o, consts, xs[0], refresh_input, f, dm, ph, f.name + ":input",
                               {1 + relu_need, 1 + REFRESH_IN});
        clock.mark("norm");
        std::vector<Diagonals*> ups;
        std::vector<const Const*> up_biases;
        for (size_t c = 0; c < d_up.size(); c++)
            ups.push_back(&d_up[c]), up_biases.push_back(upb[c].get());
        const std::vector<CT> upc = o.matvec_each(ups, normed, up_biases);
        clock.mark("up_proj");
        // A batch's chunks (B = 4, 8) take their ReLU^2 on several GPUs at once.
        auto relu = [&](Ops& uo, const CT& x, size_t c) {
            const std::string site = f.name + ":relu2" + (d_up.size() > 1 ? ":chunk" + std::to_string(c) : "");
            CT a = uo.ensure(x, relu_need, 1.0, site);
            return uo.drop_to(uo.cheb(a, relu2, site, OUTPUT_LEVELS + 1), OUTPUT_LEVELS + 1);
        };
        std::vector<CT> act;
        if (upc.size() > 1 && o.fan_out_users)
            act = o.fan_out(upc, relu);
        else
            for (size_t c = 0; c < upc.size(); c++)
                act.push_back(relu(o, upc[c], c));
        clock.mark("relu2");
        std::vector<Diagonals*> downs;
        for (Diagonals& d : d_down)
            downs.push_back(&d);
        CT downc = o.matvec_sum(downs, act, downb.get());
        clock.mark("down_proj");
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
//
// A batch of B users (users) keeps this circuit per user, each with its own conv and SSM state, between the batch's
// norm and out_proj (see strided_input and repeated_output): out_proj then reads the plain channel layout (period
// chan_period) with chan_period / B diagonals.
struct Mamba : Block
{
    enum Tile { Z = 0, X = 1, BC = 2, DT = 3 };

    // State is one user's carried state: the conv inputs and SSM state the next step starts from, the new SSM state
    // and its refresh. Each ciphertext is held on the GPU that uses it: one user's whole state on its own GPU when a
    // batch's users fan out (fans_out), else the conv inputs on GPU 0 and the SSM state spread (Ops::place).
    struct State
    {
        std::vector<Held> conv_prev, ssm_prev, ssm_new, ssm_refreshed;
        // This step's conv input (in_proj's output), the newest of the next step's conv_prev.
        Held conv_next;
    };

    const Fixture& f;
    std::vector<const Fixture*> users;
    int lanes, slots, dm, nh, hd, ng, ds, ck, dinner, hpg, gsize, ph, conv_dim;
    int ngp, cw, blk, nst, chan_period, pieces;
    int k_z, k_x, k_bc, k_dt, k_da;
    int out_m = 0, out_span = 0;
    // The levels the conv state and the SSM state are consumed at (-1 until the first eval).
    int conv_level = -1, ssm_level = -1;
    // The levels the gated product, the last op the carried SSM state feeds, had left at its refresh (-1 until the
    // first eval); it loses one per step on a carried state.
    int gated_levels_left = -1;
    std::vector<int> kg, cslot;
    bool static_decay = false;
    Vec gated_in_scale;
    // The conv taps (tiled over the slots: the last input's, the K - 1 carried inputs', the bias) and in_proj's bias.
    Const conv_last, conv_bias, proj_bias;
    std::vector<Const> conv_w;
    // The activations' series: gate SiLU | conv SiLU | conv SiLU | dt by tile (act_a), and dA (act_b, selective decay).
    ChebSeries act_a, act_b;
    // The extracts' masks, each tile's refresh scale on its slots.
    Const ext_z, ext_x, ext_dt, ext_da;
    // Per state ciphertext k: sel selects block k of the channel layout (times dt under static decay), block_mask
    // selects it in out_proj's input layout, decay is static dA in the state layout. bc_mask[q] selects piece q of the
    // B,C tile (B for q < pieces, C after), times the tile's refresh scale. out_mask[c] picks the channel-layout slots
    // that copy c of the rotated-copies layout takes. d_chan and gated_scale are in out_proj's input layout too.
    std::vector<Const> sel, block_mask, decay, bc_mask, out_mask;
    Const d_chan, gated_scale, packing;
    // Per-head state scales: with refresh_bounds.ssm_state_heads (each head's largest |state|), the carried state holds
    // h / 2^head_exp[head], each head within 0.8 of one bootstrap range, and ssm_bound is the largest scaled value (else
    // head_exp is 0 and ssm_bound the layer's largest |state|). Heads differ by up to 8 orders of magnitude and a
    // refresh's error is a fixed fraction of its range, so one range for the layer lost the small heads' state at every
    // refresh. 2^-head_exp folds into sel[k] (the inflow dt x B) and 2^head_exp into block_mask[k] (y = sum_n h C): no
    // level. The client encrypts the scaled state (encrypt_state) and decrypt_states scales it back.
    std::vector<int> head_exp;
    double ssm_bound = 0;
    double head_scale(size_t state_index) const
    {
        return std::ldexp(1.0, head_exp[state_index / ds / hd]);
    }
    std::vector<State> st;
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

    Mamba(const Fixture& fx, int slot_count, std::vector<const Fixture*> batch)
        : f(fx), users(std::move(batch)), lanes(static_cast<int>(users.size())), slots(slot_count)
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
        conv_dim = dinner + 2 * ng * ds;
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
        Vec convw_t = f.tensor("conv_weight"), convb_t = f.tensor("conv_bias");
        Vec dt_bias = f.tensor("dt_bias"), D = f.tensor("D");
        Vec gw = f.tensor("group_norm_weight");
        const Fixture::Raw in_raw = f.raw("in_proj");
        Packing proj = Packing::of(in_raw, static_cast<long>(in_raw.length) / dm, dm).scale_cols(gain);
        proj.packed_rows(period);
        auto pack = [&](int slot, int raw_row, double sc) {
            proj.row_src[slot] = raw_row;
            proj.row_scale[slot] = sc;
        };
        Vec bias_in(period, 0.0);
        const double inv_gate = 1.0 / m.at("gate_silu").at("bound").get<double>();
        cslot.assign(conv_dim, 0); // conv channel -> slot: x in the x tile, B and C in the B,C tile
        for (int g = 0; g < ng; g++)
            for (int j = 0; j < gsize; j++)
            {
                const int ch = channel(g, j), s = chan(g, j), h = head(g, j);
                pack(Z * chan_period + s, ch, inv_gate);
                pack(X * chan_period + s, dinner + ch, 1.0);
                cslot[ch] = X * chan_period + s;
                if (static_decay)
                    continue;
                double lo = dec.at("u_min")[h], hi = dec.at("u_max")[h], span = hi - lo;
                pack(DT * chan_period + s, dinner + conv_dim + h, 2.0 / span);
                bias_in[DT * chan_period + s] = (2.0 * dt_bias[h] - (hi + lo)) / span;
            }
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < ds; n++)
            {
                cslot[dinner + g * ds + n] = bc_slot(g, n, false);
                cslot[dinner + ng * ds + g * ds + n] = bc_slot(g, n, true);
                pack(bc_slot(g, n, false), 2 * dinner + g * ds + n, 1.0);
                pack(bc_slot(g, n, true), 2 * dinner + ng * ds + g * ds + n, 1.0);
            }
        const double inv_conv = 1.0 / m.at("conv_silu").at("bound").get<double>();
        Vec c_last(period, 0.0), c_bias(period, 0.0);
        std::vector<Vec> c_w(ck - 1, Vec(period, 0.0));
        for (int j = 0; j < chan_period; j++)
            c_last[Z * chan_period + j] = c_last[DT * chan_period + j] = 1.0;
        for (int ch = 0; ch < conv_dim; ch++)
        {
            int s = cslot[ch];
            c_bias[s] = convb_t[ch] * inv_conv;
            c_last[s] = convw_t[static_cast<size_t>(ch) * ck + ck - 1] * inv_conv;
            for (int k = 0; k < ck - 1; k++)
                c_w[k][s] = convw_t[static_cast<size_t>(ch) * ck + k] * inv_conv;
        }
        conv_last = Const(tile_vec(c_last));
        conv_bias = Const(tile_vec(c_bias));
        for (const Vec& w : c_w)
            conv_w.emplace_back(tile_vec(w));
        // Refresh scales, folded into the coefficients: every tile reaches the bootstrap at |m| <= 0.8.
        k_z = log2_range(f.bound("z_gate"));
        k_x = log2_range(f.bound("x_act"));
        k_bc = log2_range(std::max(f.bound("b_act"), f.bound("c_act")));
        k_dt = static_decay ? 0 : log2_range(f.bound("dt"));
        k_da = static_decay ? 0 : log2_range(f.bound("dA"));
        Vec gate_c = coeffs_of(m.at("gate_silu").at("cheb_coeffs")), conv_c = coeffs_of(m.at("conv_silu").at("cheb_coeffs"));
        int deg = std::max({static_cast<int>(gate_c.size()), static_cast<int>(conv_c.size()),
                            static_decay ? 0 : static_cast<int>(dec.at("dt_cheb_coeffs")[0].size())}) - 1;
        std::vector<Vec> cheb_a(deg + 1, Vec(slots, 0.0)), cheb_b(deg + 1, Vec(slots, 0.0));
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
        act_a = ChebSeries::of(cheb_a);
        if (!static_decay)
            act_b = ChebSeries::of(cheb_b);
        ext_z = Const(extract_mask(slots, Z, chan_period, chan_scale(k_z)));
        ext_x = Const(extract_mask(slots, X, chan_period, chan_scale(k_x)));
        if (!static_decay)
        {
            ext_dt = Const(extract_mask(slots, DT, chan_period, chan_scale(k_dt)));
            ext_da = Const(extract_mask(slots, DT, chan_period, chan_scale(k_da)));
        }

        const json& rb = m.at("refresh_bounds");
        head_exp.assign(nh, 0);
        ssm_bound = rb.at("ssm_state").get<double>();
        if (ssm_head_scales && rb.contains("ssm_state_heads"))
        {
            // The inflow dt x 2^-head_exp is formed before it meets B, so a head whose state is small next to its
            // dt x (B near zero for its group) keeps that below 2^DTX_LOG2 (CKKS holds |m| < 2^19 at scale 2^40):
            // |x| <= 2^k_x, |dt| <= its static value or 2^k_dt.
            constexpr int DTX_LOG2 = 8;
            ssm_bound = 0;
            for (int h = 0; h < nh; h++)
            {
                const double b = std::max(rb.at("ssm_state_heads").at(h).get<double>(), 1e-30);
                const double dt = static_decay ? std::abs(dec.at("static_dt")[h].get<double>()) : std::ldexp(1.0, k_dt);
                const int floor = static_cast<int>(std::ceil(std::log2(std::max(dt * std::ldexp(1.0, k_x), 1e-30)))) -
                                  DTX_LOG2;
                head_exp[h] =
                    std::clamp(std::max(static_cast<int>(std::ceil(std::log2(1.25 * b))), floor), -40, 20);
                ssm_bound = std::max(ssm_bound, b * std::ldexp(1.0, -head_exp[h]));
            }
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
            sel.emplace_back(per_block(k, [&](int g, int j) {
                return (static_decay ? dec.at("static_dt")[head(g, j)].get<double>() : 1.0) *
                       std::ldexp(1.0, -head_exp[head(g, j)]);
            }));
            if (!static_decay)
                continue;
            Vec da(slots, 0.0);
            for (int n = 0; n < ds; n++)
                for (int c = 0; c < cw && k * cw + c < gsize; c++)
                    for (int g = 0; g < ng; g++)
                        da[n * blk + c * ngp + g] = dec.at("static_dA")[head(g, k * cw + c)].get<double>();
            decay.emplace_back(da);
        }
        for (int q = 0; q < 2 * pieces; q++)
        {
            Vec mq(slots, 0.0);
            for (int g = 0; g < ng; g++)
                for (int n = 0; n < ds; n++)
                    if (n / (chan_period / blk) == q % pieces)
                        mq[bc_slot(g, n, q >= pieces)] = std::ldexp(1.0, k_bc);
            bc_mask.emplace_back(mq);
        }
        // out_proj's input is the channel layout: channel (g, j) at chan(g, j), times the group-norm gain.
        Packing wout = Packing::of(f.raw("out_proj"), dm, dinner);
        wout.packed_cols(chan_period);
        for (int g = 0; g < ng; g++)
            for (int j = 0; j < gsize; j++)
            {
                wout.col_src[chan(g, j)] = channel(g, j);
                wout.col_scale[chan(g, j)] = gw[channel(g, j)];
            }
        d_in = Diagonals::tiled(f.name + ":in_proj", std::move(proj), period, dm, ph, period, slots);
        proj_bias = Const(d_in.pack_out(bias_in));
        if (lanes > 1)
        {
            strided_input(d_in, lanes);
            d_out = repeated_output(f.name + ":out_proj", wout, dm, chan_period, ph, chan_period, slots, lanes);
            out_span = chan_period;
        }
        const long om = static_cast<long>(chan_period) * ph / slots;
        if (lanes == 1 && chan_period > ph && om >= 1 && static_cast<long>(chan_period) * ph % slots == 0)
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
        if (!out_m && lanes == 1)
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
            out_mask.emplace_back(mask);
        }
        auto per_out = [&](auto value) {
            Vec v(slots, 0.0);
            for (int w = 0; w < slots; w++)
                if (int c = d_out.cols[w]; c >= 0 && c % ngp < ng && c / ngp < gsize)
                    v[w] = value(c % ngp, c / ngp);
            return v;
        };
        d_chan = Const(per_out([&](int g, int j) { return D[head(g, j)]; }));
        gated_scale = Const(per_out([&](int g, int) { return std::ldexp(1.0, -kg[g]); }));
        for (int k = 0; k < nst; k++)
            block_mask.emplace_back(
                per_out([&](int g, int j) { return j / cw == k ? std::ldexp(1.0, head_exp[head(g, j)]) : 0.0; }));
        if (lanes > 1)
            packing = pack_mask(d_out);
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
            CT part = o.rot(o.mulk(c, out_mask[r]), static_cast<int>(r) * out_m);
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

    // prev_inputs lays out one user's carried conv inputs (the K - 1 previous ones) in the conv layout.
    std::vector<Vec> prev_inputs(const Fixture& fu) const
    {
        const Vec cs = fu.tensor("conv_state");
        std::vector<Vec> prev(ck - 1, Vec(4 * chan_period, 0.0));
        for (int ch = 0; ch < conv_dim; ch++)
            for (int k = 0; k < ck - 1; k++)
                prev[k][cslot[ch]] = cs[static_cast<size_t>(k) * conv_dim + ch];
        return prev;
    }

    // fans_out: this batch's users run their cores on several GPUs at once (Ops::fan_out), each with its state there.
    bool fans_out(const Ops& o) const { return lanes > 1 && o.fan_out_users && o.fleet_size() > 1; }

    void encrypt_state(Ops& o) override
    {
        // A pass starts from the state of the previous token, which replaces what an earlier pass left. Every
        // ciphertext is encrypted on the device that holds it (Ops::encrypt_on): a user's whole state on its own GPU
        // when the batch fans out, else the conv inputs on GPU 0 and SSM state ciphertext k on rank k mod G.
        st.assign(users.size(), State{});
        const int cl = conv_level < 0 ? 1 << 30 : conv_level, sl = ssm_level < 0 ? 1 << 30 : ssm_level;
        const int spread = std::min(o.fleet_size(), nst);
        std::vector<std::vector<Vec>> conv(users.size()), ssm(users.size());
        std::vector<Ops::Seal> seals;
        for (size_t u = 0; u < users.size(); u++)
        {
            for (const Vec& v : prev_inputs(*users[u]))
                conv[u].push_back(tile_vec(v));
            const Vec values = users[u]->tensor("ssm_state");
            ssm[u].assign(nst, Vec(slots, 0.0));
            each_state_slot([&](int k, int slot, size_t i) { ssm[u][k][slot] = values[i] / head_scale(i); });
        }
        for (size_t u = 0; u < users.size(); u++)
        {
            const int rank = fans_out(o) ? o.fan_rank(u, users.size()) : 0;
            for (const Vec& v : conv[u])
                seals.push_back({&v, rank, cl});
            for (int k = 0; k < nst; k++)
                seals.push_back({&ssm[u][k], fans_out(o) ? rank : k % spread, sl});
        }
        std::vector<Held> held = o.encrypt_on(seals);
        size_t i = 0;
        for (size_t u = 0; u < users.size(); u++)
        {
            for (size_t k = 0; k < conv[u].size(); k++)
                st[u].conv_prev.push_back(std::move(held[i++]));
            for (int k = 0; k < nst; k++)
                st[u].ssm_prev.push_back(std::move(held[i++]));
        }
    }

    Vec state_values(Ops& o, const std::vector<Held>& cts) const
    {
        Vec out(static_cast<size_t>(dinner) * ds);
        const std::vector<Vec> dec = o.decrypt_held(cts);
        each_state_slot([&](int k, int slot, size_t i) { out[i] = dec[k][slot] * head_scale(i); });
        return out;
    }

    std::vector<std::pair<std::string, Vec>> decrypt_states(Ops& o) override
    {
        std::vector<std::pair<std::string, Vec>> out;
        for (size_t u = 0; u < st.size(); u++)
        {
            const std::string pre = lanes > 1 ? "lane" + std::to_string(u) + "." : "";
            out.emplace_back(pre + "ssm_state", state_values(o, st[u].ssm_new));
            if (!st[u].ssm_refreshed.empty())
                out.emplace_back(pre + "ssm_state_refreshed", state_values(o, st[u].ssm_refreshed));
        }
        return out;
    }

    // refresh_state refreshes every user's new state ciphertexts, as the next token would need: the state loses a
    // level per step, so a deployment does this every few tokens (the receipt derives how many from the levels).
    json refresh_state(Ops& o) override
    {
        o.s.synchronize();
        Counts c0 = o.n;
        double t0 = now_ms();
        // One call for every user's state, so each GPU refreshes what it holds at once (a batch that fans out keeps
        // a user's whole state on one GPU; user by user, the GPUs took turns).
        std::vector<Held> all;
        for (const State& u : st)
            all.insert(all.end(), u.ssm_new.begin(), u.ssm_new.end());
        std::vector<Held> done = o.refresh_held(all, ssm_bound, f.name + ":ssm_state");
        for (size_t u = 0, i = 0; u < st.size(); u++)
        {
            st[u].ssm_refreshed.assign(done.begin() + i, done.begin() + i + st[u].ssm_new.size());
            i += st[u].ssm_new.size();
        }
        o.s.synchronize();
        double ms = now_ms() - t0;
        return {{"ms", ms}, {"ciphertexts", st[0].ssm_new.size() * st.size()}, {"users", st.size()},
                {"log2_range", log2_range(ssm_bound)},
                {"per_head_scales", ssm_head_scales && f.meta.at("refresh_bounds").contains("ssm_state_heads")},
                {"levels_left_before", st[0].ssm_new[0].ct->levels_left()},
                {"levels_left_after", st[0].ssm_refreshed[0].ct->levels_left()}, {"ops", o.n.minus(c0).to_json()}};
    }

    // advance: the next step's SSM state is the new one (refreshed, if refresh_state ran), on the devices that hold
    // it; its conv inputs drop the oldest and take this step's in_proj output, at the level the conv consumes them.
    void advance(Ops&) override
    {
        for (State& s : st)
        {
            s.ssm_prev = s.ssm_refreshed.empty() ? std::move(s.ssm_new) : std::move(s.ssm_refreshed);
            s.ssm_new.clear();
            s.ssm_refreshed.clear();
            if (s.ssm_prev.empty() || !s.conv_next.ct)
                throw std::runtime_error(f.name + ": advance before an eval");
            if (!s.conv_prev.empty())
            {
                s.conv_prev.erase(s.conv_prev.begin());
                s.conv_prev.push_back(std::move(s.conv_next));
            }
            s.conv_next = Held{};
        }
    }

    int state_levels_left() const override { return gated_levels_left; }

    // blocks_of spreads block k of a channel-layout ciphertext (sel[k] masks it) to every block: ciphertext k's slice.
    CT blocks_of(Ops& o, const CT& c, int k) { return o.spread(o.mulk(c, sel[k]), blk, chan_period); }

    // ScanShare is one rank's part of the scan: the new states of the ciphertexts it holds, the sum of their y z terms
    // (held on its device; empty when it holds none) and the level the old states were consumed at.
    struct ScanShare
    {
        std::vector<Held> states;
        Held yz;
        int consumed_level = -1;
    };

    // scan_share runs the scan of the state ciphertexts `rank` holds in prev, on its own copies of the inputs.
    ScanShare scan_share(Ops& so, int rank, const std::vector<Held>& prev, const CT& dtx, const CT* dA, const CT& b_rows,
                         const CT& c_rows, const CT& zg_out)
    {
        ScanShare out;
        std::unique_ptr<CT> yz;
        for (int k = 0; k < nst; k++)
        {
            if (prev[k].rank != rank)
                continue;
            // The old state enters one level above the inflow, which sets the new state's level either way.
            CT inflow = so.mul(blocks_of(so, dtx, k), b_rows);
            out.consumed_level = inflow.levels_left() + 1;
            CT decayed = dA ? so.mul(*prev[k].ct, blocks_of(so, *dA, k)) : so.mulk(*prev[k].ct, decay[k]);
            CT state = decayed + inflow;
            out.states.push_back(so.hold(state));
            CT term = so.mul(so.fold(so.mul(state, c_rows), blk, slots), so.mulk(zg_out, block_mask[k]));
            yz = yz ? std::make_unique<CT>(*yz + term) : std::make_unique<CT>(term);
        }
        if (yz)
            out.yz = so.hold(so.jit.settled(*yz));
        return out;
    }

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
        PhaseClock clock{o, phases};
        // in_proj's output meets the conv (one level) and the activations' series; short of them it is refreshed
        // anyway. The series keeps two levels for the scan inputs' bootstrap (see core).
        const NormKeep keep{2 + cheb_depth(act_a.deg) + 2, 2 + REFRESH_IN};
        if (lanes == 1)
        {
            CT normed = block_norm(o, consts, xs[0], refresh_input, f, dm, ph, pfx + "input", keep);
            CT proj = o.matvec(d_in, normed, &proj_bias);
            clock.mark("norm_in_proj");
            CT g = core(o, proj, st[0], clock, true, xs[0].levels_left() + 1);
            CT branch = o.matvec(d_out, g, nullptr);
            clock.mark("out");
            return {branch + xs[0]};
        }
        std::vector<CT> normed = block_norm_users(o, consts, xs[0], refresh_input, f, dm, ph, pfx + "input", keep);
        clock.mark("norm");
        // out_proj's results meet the packing mask (one level) before the residual.
        const int out_levels = xs[0].levels_left() + 2;
        Ops::Physical scope(o);
        std::vector<CT> in;
        for (int u = 0; u < lanes; u++)
            in.push_back(o.unpack(normed[u], u, lanes));
        std::vector<CT> proj = o.matvec_users(d_in, in, &proj_bias);
        clock.mark("in_proj");
        in.clear();
        if (fans_out(o))
        {
            // Every user's core on its own GPU at once; the block records user 0's phases (on GPU 0) apart.
            json mine = json::object();
            in = o.fan_out(proj, [&](Ops& uo, const CT& x, size_t u) {
                json scratch = json::object();
                PhaseClock uc{uo, u == 0 ? mine : scratch};
                return core(uo, x, st[u], uc, u == 0, out_levels);
            });
            clock.mark("users");
            phases["user0"] = mine;
        }
        else
            for (int u = 0; u < lanes; u++)
                in.push_back(core(o, proj[u], st[u], clock, u == 0, out_levels));
        CT branch = pack_users(o, o.matvec_users(d_out, in, nullptr), d_out, packing);
        clock.mark("out");
        return {branch + xs[0]};
    }

    // core is one user's step from its in_proj output to the group-normalized gated product, out_proj's input, on o's
    // device (the user's state is there). Only the recording user (one per batch) writes the block's shared fields.
    // out_levels is what out_proj's input needs for the block's output to keep the residual's levels: the residual adds
    // at the lower level of the two, so more is dropped there anyway.
    CT core(Ops& o, const CT& proj, State& s, PhaseClock& clock, bool record, int out_levels)
    {
        const std::string pfx = f.name + ":";
        if (record)
            conv_level = proj.levels_left();
        s.conv_next = o.hold(proj);
        CT acc = o.mulk(proj, conv_last);
        for (int k = 0; k < ck - 1; k++)
            acc = acc + o.mulk(*s.conv_prev[k].ct, conv_w[k]);
        acc = o.addk(acc, conv_bias);
        std::vector<const ChebSeries*> sets{&act_a};
        if (!static_decay)
            sets.push_back(&act_b);
        // The scan inputs' bootstrap needs two levels of the series' results (the cubic pre-correction).
        std::vector<CT> pre = o.cheb_multi(acc, sets, pfx + "act", 2);
        if (record)
            phases["pre_refresh_min_levels_left"] = o.min_levels_left;

        // Refresh site: every input of the scan and of the gate, one bootstrap (static decay) or two for all.
        Ops::Refreshed ra = o.boot(pre[0], pfx + (static_decay ? "z|x|BC" : "z|x|BC|dt"),
                                   static_decay ? json::array({k_z, k_x, k_bc}) : json::array({k_z, k_x, k_bc, k_dt}));
        CT zg = o.extract(ra, ext_z, chan_period);
        CT xa = o.extract(ra, ext_x, chan_period);
        CT b_rows = state_rows(o, ra, 0), c_rows = state_rows(o, ra, pieces);
        std::unique_ptr<CT> dA, dtx;
        if (static_decay)
            dtx = std::make_unique<CT>(xa);
        else
        {
            Ops::Refreshed rb = o.boot(pre[1], pfx + "dA", k_da);
            dtx = std::make_unique<CT>(o.mul(o.extract(ra, ext_dt, chan_period), xa));
            dA = std::make_unique<CT>(o.extract(rb, ext_da, chan_period));
        }
        clock.mark("act");

        // Scan, per state ciphertext k: h_k = dA h_k + (dt x)_k B, y_k = sum_n h_k C in every block; y_k times z masked
        // to block k is y z's channel block k, here in out_proj's input layout (y_k fills every block, and that
        // layout keeps a channel's offset within its block). Masked slots keep ~1e-9 of noise and y_k is large in
        // every block, so the product is formed at natural scale and only the sum is scaled into the refresh range
        // (2^-kg): scaling z first left that noise, or a 2^-kg-sized z's own rescale noise, at full size in the range
        // (10x the block's output error on the H100 for P1c's kg <= 10, 5x for the relaxed preset's kg <= 18).
        CT zg_out = to_out(o, zg);
        // Each rank scans the state ciphertexts it holds (they stay on its GPU) on its own copies of dt x, B, C and z;
        // GPU 0 adds the ranks' y z sums.
        const int ranks = o.fleet_size();
        std::vector<ScanShare> shares;
        {
            std::vector<std::future<ScanShare>> parts;
            WaitAll<ScanShare> guard{parts};
            if (ranks > 1)
                o.s.synchronize();
            for (int r = 1; r < ranks; r++)
            {
                Peer& p = o.fleet->peer(r);
                parts.push_back(p.run([this, &p, r, &s, &dtx, &dA, &b_rows, &c_rows, &zg_out] {
                    Ops& po = *p.ops;
                    const CT d = po.adopt(*dtx), b = po.adopt(b_rows), c = po.adopt(c_rows), z = po.adopt(zg_out);
                    const std::unique_ptr<CT> a = dA ? std::make_unique<CT>(po.adopt(*dA)) : nullptr;
                    ScanShare out = scan_share(po, r, s.ssm_prev, d, a.get(), b, c, z);
                    po.s.synchronize();
                    return out;
                }));
            }
            shares.push_back(scan_share(o, o.rank, s.ssm_prev, *dtx, dA.get(), b_rows, c_rows, zg_out));
            for (auto& part : parts)
                shares.push_back(part.get());
        }
        for (int r = 1; r < ranks; r++)
            o.fleet->fold(o, r);
        if (record)
            ssm_level = shares[0].consumed_level;
        // shares[i] is rank i's, or this device's alone (every state here).
        std::vector<size_t> next(ranks, 0);
        s.ssm_new.assign(nst, Held{});
        for (int k = 0; k < nst; k++)
        {
            const int r = ranks == 1 ? 0 : s.ssm_prev[k].rank;
            s.ssm_new[k] = std::move(shares[r].states.at(next[r]++));
        }
        std::unique_ptr<CT> yz;
        for (const ScanShare& sh : shares)
        {
            if (!sh.yz.ct)
                continue;
            const CT part = sh.yz.rank == o.rank ? *sh.yz.ct : o.adopt(*sh.yz.ct);
            yz = yz ? std::make_unique<CT>(*yz + part) : std::make_unique<CT>(part);
        }
        shares.clear();
        s.ssm_prev.clear();
        if (record)
        {
            phases["ssm_state_ciphertexts"] = nst;
            phases["ssm_state_levels_left"] = s.ssm_new[0].ct->levels_left();
            phases["out_proj_diagonals"] = d_out.num;
        }
        CT gated = o.mulk(*yz + o.mulk(o.mul(to_out(o, xa), zg_out), d_chan), gated_scale);
        clock.mark("scan");

        // Refresh site: y z. The refresh gives the group norm and out_proj fresh levels, so the block's output keeps two
        // for the next layer's precise refresh and the new SSM state only feeds this token's y.
        if (record)
            gated_levels_left = gated.levels_left();
        Ops::Refreshed rg = o.boot(gated, pfx + "gated", kg);
        CT normed_g = group_norm(o, consts, o.scale(rg, 1.0), gated_in_scale, ng, gsize, ngp, out_span,
                                 out_span / chan_period, f.meta.at("group_norm"), f.name, out_levels);
        clock.mark("out");
        return normed_g;
    }
};

// Attention is one NoPE block. Prefill: seq_len tokens with causal rows. Decode: one new token whose key and value
// join an encrypted cache of the previous context's keys and values (state), one row over the whole context. One
// matvec writes q | k | v into three pa-slot tiles of every 4 * pa period, pre-scaled for one shared refresh.
//
// Two softmax circuits. bounded_poly_exp (P2's encrypted decode row): one ciphertext per key, exp(score - shift) as a
// Chebyshev series, one 1/Z series. sq_poly with staged normalization (P3, poly_ops.FHEAttention._staged), decode only:
// u = score - first key's score - shift_m, t = g(u) / (a + b n) with g ~ exp(u / 32), then per stage t = t^2,
// z = sum(t), t = t / z with 1/z a Chebyshev series and Newton steps. Every coefficient is the circuit config's.
//
// Staged layout: the ciphertext's nb = slots / pa tiles ("bases") each hold every head's dpad-slot block, and key j of
// the row sits in base j % nb at slot h * dpad + j / nb of head h's block. So one ciphertext holds the whole row of
// every head, each stage is one ciphertext (one bootstrap), and a row sum is a fold across the bases plus a fold each
// way over the kw key slots of a block (exact on every key slot; kw <= dpad / 2 leaves the neighbouring blocks' slots
// that it reaches empty). The cache is kept in the same grouping: group g holds key (value) g * nb + b in base b, and
// k_first the first key tiled, so one product and one fold give nb keys' scores. Off the key slots every stage series
// sees z = 1 (its argument and Newton constant are masked there), so nothing leaves a bounded range.
//
// A batch of B users (users, staged decode only) keeps this circuit per user, each with its own key/value cache,
// between the batch's norm and o_proj (see strided_input and repeated_output).
struct Attention : Block
{
    // State is one user's key/value cache.
    struct State
    {
        // bounded_poly_exp: the keys and values of every token so far, one ciphertext each.
        std::vector<CT> k_cache, v_cache;
        // sq_poly: keys and values in groups of nb, and the first key tiled, on the GPU that runs the user's row (its
        // own when a batch's users fan out, else GPU 0).
        std::vector<Held> k_groups, v_groups;
        Held k_first;
    };

    // T0_MAX bounds the first weights g(u) / (a + b n), rescaled per head into the bootstrap range: a stage's sum is
    // scale-free up to its 1/z series, whose argument and coefficients take the scale back (kappa).
    static constexpr double T0_MAX = 0.4;

    const Fixture& f;
    std::vector<const Fixture*> users;
    int lanes, slot_count, dm, nh, nkv, hd, seq, dpad, ph, pa, k_q, k_k, k_v;
    // The levels the key and value cache are consumed at (-1 until the first eval).
    int k_level = -1, v_level = -1;
    bool decode, staged = false;
    Diagonals d_qkv, d_o;
    std::vector<State> st;
    int nb = 0, n_keys = 0, groups = 0, kw = 0, stages = 0, newton = 0, inv_deg = 0;
    // Constants of the staged circuit (see staged_constants): per key group, per stage, the first-weights series g and
    // each stage's 1/z series, and the masks of the q extract and of the new key's and value's tiles.
    std::vector<Const> score_scale, z_scale, z_off, zh_off;
    Const score_off, half_valid, head_two, ext_q, base_k, base_v, packing;
    ChebSeries g_series;
    std::vector<ChebSeries> y_series;
    json staged_info;
    // Staged is the staged circuit's coefficients, parsed from the fixture once, with each head's gmax (the largest
    // |g_h| on its domain): staged_constants rebuilds only what depends on the key count from them.
    struct Staged
    {
        int g_deg = 0;
        Vec g_lo, g_hi, shift, z_int, z_slope, gmax;
        std::vector<Vec> g;                    // [head][k]
        std::vector<Vec> stage_lo, stage_hi;   // [stage][head]
        std::vector<std::vector<Vec>> stage_c; // [stage][head][k]
    };
    std::unique_ptr<Staged> coeffs;

    Attention(const Fixture& fx, int slots, std::vector<const Fixture*> batch)
        : f(fx), users(std::move(batch)), lanes(static_cast<int>(users.size())), slot_count(slots)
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
        const int rep = nh / nkv, nq = nh * hd, nk = nkv * hd;
        // q | k | v in one raw tensor (rows nq + 2 nk), placed in the three tiles and pre-scaled for their refresh.
        const Fixture::Raw rq = f.raw("q_proj"), rk = f.raw("k_proj"), rv = f.raw("v_proj");
        if (rk.dtype != rq.dtype || rv.dtype != rq.dtype)
            throw std::runtime_error(f.name + ": q, k and v projections in different dtypes");
        Packing qkv = Packing::of({rq.data, rq.dtype, static_cast<size_t>(nq + 2 * nk) * dm}, nq + 2 * nk, dm);
        for (const Fixture::Raw& part : {rq, rk, rv})
            qkv.owned.insert(qkv.owned.end(), part.data, part.data + part.length * ws5::dtype_bytes(part.dtype));
        qkv.scale_cols(f.tensor("norm_weight")).packed_rows(4 * pa);
        const double sq = scaling * std::ldexp(1.0, -k_q), sk = std::ldexp(1.0, -k_k), sv = std::ldexp(1.0, -k_v);
        Packing o_proj = Packing::of(f.raw("o_proj"), dm, nq);
        o_proj.packed_cols(pa);
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < hd; d++)
            {
                const int s = h * dpad + d, kh = h / rep;
                qkv.row_src[s] = h * hd + d;
                qkv.row_scale[s] = sq;
                qkv.row_src[pa + s] = nq + kh * hd + d;
                qkv.row_scale[pa + s] = sk;
                qkv.row_src[2 * pa + s] = nq + nk + kh * hd + d;
                qkv.row_scale[2 * pa + s] = sv;
                o_proj.col_src[s] = h * hd + d;
                o_proj.col_scale[s] = 1.0;
            }
        d_qkv = Diagonals::tiled(f.name + ":qkv_proj", std::move(qkv), 4 * pa, dm, ph, 4 * pa, slots);
        const std::string mode = m.at("attn").at("mode");
        staged = mode == "sq_poly";
        if (lanes > 1)
        {
            if (!staged || !decode)
                throw std::runtime_error(f.name + ": a batch runs staged decode attention");
            strided_input(d_qkv, lanes);
            d_o = repeated_output(f.name + ":o_proj", std::move(o_proj), dm, pa, ph, pa, slots, lanes);
        }
        else
            d_o = Diagonals::tiled(f.name + ":o_proj", std::move(o_proj), dm, pa, pa, ph, slots);
        if (staged)
            staged_constants(slots);
        else if (mode != "bounded_poly_exp")
            throw std::runtime_error(f.name + ": attention mode " + mode + " is not implemented");
        if (lanes > 1)
            packing = pack_mask(d_o);
    }

    std::string mode() const override { return f.meta.at("attn").at("mode"); }
    std::vector<Diagonals*> matrices() override { return {&d_qkv, &d_o}; }

    // head_tile spreads one token's key or value heads [nkv * hd] over the query heads that share them (pa slots).
    Vec head_tile(const Vec& kv, size_t row) const
    {
        Vec out(pa, 0.0);
        int rep = nh / nkv;
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < hd; d++)
                out[h * dpad + d] = kv[row * nkv * hd + (h / rep) * hd + d];
        return out;
    }

    Vec pack(const Vec& kv, size_t row, int slots) const { return tile(head_tile(kv, row), pa, slots); }

    // staged_constants lays out the staged circuit's coefficients per slot for the decode row (n_keys = seq_len keys).
    // With c_h = 1 / (a_h + b_h n) and gmax_h = max |g_h| on its domain, the first weights are T0 = sigma_h t (sigma_h
    // = T0_MAX / (gmax_h c_h)), so stage 0 sums kappa_h = sigma_h^2 times the circuit's z; every later stage carries
    // t / 2 (the last Newton step halves y), so kappa = 1/4. The series argument maps kappa z back to the circuit's
    // domain and the coefficients take 1 / kappa, so y approximates 1 / (kappa z) with the circuit's relative error,
    // and t^2 y is the circuit's t^2 / z (over 2).
    //
    // The first call parses the coefficients and builds what does not depend on the key count (head_two, the extract
    // masks, the stages after the first). Every call builds the rest for n_keys: the valid key slots, the score scales
    // and offset, g, half_valid, the stages' argument maps and stage 0's series (kappa_h), as transient constants (a
    // decode step rebuilds them, see advance).
    void staged_constants(int slots)
    {
        const json& a = f.meta.at("attn");
        if (!decode)
            throw std::runtime_error(f.name + ": staged attention is implemented for a decode row");
        if (a.at("norm_mode") != "staged" || a.at("shift_mode") != "first_key" || a.at("kernel") != "exp")
            throw std::runtime_error(f.name + ": sq_poly attention needs norm_mode staged, shift_mode first_key and "
                                              "kernel exp");
        nb = slots / pa;
        n_keys = seq;
        groups = (n_keys + nb - 1) / nb;
        kw = next_pow2(groups);
        if (2 * kw > dpad)
            throw std::runtime_error(f.name + ": " + std::to_string(n_keys) + " keys need more than half a head block");
        // A slot's head block h (owner: h, or head 0 for the padding heads), key group j and base b.
        auto owner = [&](int s) { const int h = (s % pa) / dpad; return h < nh ? h : 0; };
        auto key_of = [&](int s) { return (s % pa) % dpad * nb + s / pa; };
        auto real_head = [&](int s) { return (s % pa) / dpad < nh; };
        auto group_of = [&](int s) { return (s % pa) % dpad; };
        if (!coeffs)
        {
            auto c = std::make_unique<Staged>();
            stages = a.at("squarings");
            newton = a.at("inv_newton");
            inv_deg = static_cast<int>(a.at("stage_coeffs")[0][0].size()) - 1;
            c->g_deg = static_cast<int>(a.at("g_coeffs")[0].size()) - 1;
            c->g_lo = a.at("g_lo").get<Vec>();
            c->g_hi = a.at("g_hi").get<Vec>();
            c->shift = a.at("shift_m").get<Vec>();
            c->z_int = a.at("z_intercept").get<Vec>();
            c->z_slope = a.at("z_slope").get<Vec>();
            c->g = a.at("g_coeffs").get<std::vector<Vec>>();
            c->stage_lo = a.at("stage_lo").get<std::vector<Vec>>();
            c->stage_hi = a.at("stage_hi").get<std::vector<Vec>>();
            c->stage_c = a.at("stage_coeffs").get<std::vector<std::vector<Vec>>>();
            c->gmax.assign(nh, 0.0);
            for (int h = 0; h < nh; h++)
                for (int i = 0; i <= 4000; i++)
                {
                    const double t = -1.0 + i / 2000.0;
                    double tk0 = 1, tk1 = t, sum = c->g[h][0] + (c->g_deg >= 1 ? c->g[h][1] * t : 0.0);
                    for (int k = 2; k <= c->g_deg; k++)
                    {
                        const double tk = 2 * t * tk1 - tk0;
                        sum += c->g[h][k] * tk;
                        tk0 = tk1;
                        tk1 = tk;
                    }
                    c->gmax[h] = std::max(c->gmax[h], std::abs(sum));
                }
            Vec head_two_v(slots, 0.0);
            std::vector<std::vector<Vec>> y_sets(stages, std::vector<Vec>(inv_deg + 1, Vec(slots, 0.0)));
            for (int s = 0; s < slots; s++)
            {
                if (real_head(s) && group_of(s) == 0)
                    head_two_v[s] = 2.0;
                for (int st = 1; st < stages; st++)
                    for (int k = 0; k <= inv_deg; k++)
                        y_sets[st][k][s] = c->stage_c[st][owner(s)][k] / 0.25 * (newton ? 1.0 : 0.5);
            }
            head_two = Const(head_two_v);
            ext_q = Const(extract_mask(slots, 0, pa, Vec(pa, std::ldexp(1.0, k_q))));
            base_k = Const(extract_mask(slots, 1, pa, Vec(pa, std::ldexp(1.0, k_k))));
            base_v = Const(extract_mask(slots, 2, pa, Vec(pa, std::ldexp(1.0, k_v))));
            y_series.assign(stages, ChebSeries{});
            for (int st = 1; st < stages; st++)
                y_series[st] = ChebSeries::of(y_sets[st]);
            coeffs = std::move(c);
        }
        const Staged& c = *coeffs;
        const int g_deg = c.g_deg;
        Vec kappa0(nh);
        for (int h = 0; h < nh; h++)
        {
            const double c_h = 1.0 / (c.z_int[h] + c.z_slope[h] * n_keys);
            const double sigma = T0_MAX / (c.gmax[h] * c_h);
            kappa0[h] = sigma * sigma;
        }
        auto kappa = [&](int st, int h) { return st == 0 ? kappa0[h] : 0.25; };
        std::vector<Vec> score_scale_v(groups, Vec(slots, 0.0)), g_sets(g_deg + 1, Vec(slots, 0.0)),
            z_scale_v(stages, Vec(slots, 0.0)), z_off_v(stages, Vec(slots, 0.0)), zh_off_v(stages, Vec(slots, 0.0)),
            y0(inv_deg + 1, Vec(slots, 0.0));
        Vec score_off_v(slots, 0.0), half_valid_v(slots, 0.0);
        for (int s = 0; s < slots; s++)
        {
            const int h = owner(s), j = group_of(s), b = s / pa;
            const bool valid = real_head(s) && j < groups && key_of(s) < n_keys;
            const double lo = c.g_lo[h], hi = c.g_hi[h];
            if (real_head(s) && j == 0)
                for (int g = 0; g < groups; g++)
                    if (g * nb + b < n_keys)
                        score_scale_v[g][s] = 2.0 / (hi - lo);
            if (valid)
            {
                score_off_v[s] = (-2.0 * c.shift[h] - hi - lo) / (hi - lo);
                for (int k = 0; k <= g_deg; k++)
                    g_sets[k][s] = c.g[h][k] * T0_MAX / c.gmax[h];
                half_valid_v[s] = 0.5;
            }
            for (int st = 0; st < stages; st++)
            {
                const double zlo = c.stage_lo[st][h], zhi = c.stage_hi[st][h], kp = kappa(st, h);
                z_scale_v[st][s] = valid ? 2.0 / (kp * (zhi - zlo)) : 0.0;
                z_off_v[st][s] = ((valid ? 0.0 : 2.0) - zhi - zlo) / (zhi - zlo);
                zh_off_v[st][s] = valid ? 0.0 : 0.5 * kp;
            }
            for (int k = 0; k <= inv_deg; k++)
                y0[k][s] = c.stage_c[0][h][k] / kappa0[h] * (newton ? 1.0 : 0.5);
        }
        score_scale.clear();
        z_scale.clear();
        z_off.clear();
        zh_off.clear();
        for (int g = 0; g < groups; g++)
            score_scale.push_back(Const::transient_of(score_scale_v[g]));
        for (int st = 0; st < stages; st++)
        {
            z_scale.push_back(Const::transient_of(z_scale_v[st]));
            z_off.push_back(Const::transient_of(z_off_v[st]));
            zh_off.push_back(Const::transient_of(zh_off_v[st]));
        }
        y_series[0] = ChebSeries::of(y0, true);
        score_off = Const::transient_of(score_off_v);
        half_valid = Const::transient_of(half_valid_v);
        g_series = ChebSeries::of(g_sets, true);
        const double gmax_lo = *std::min_element(c.gmax.begin(), c.gmax.end()),
                     gmax_hi = *std::max_element(c.gmax.begin(), c.gmax.end());
        staged_info = {{"keys", n_keys}, {"bases", nb}, {"key_groups", groups}, {"key_slots_per_head_block", kw},
                       {"stages", stages}, {"newton_steps", newton}, {"stage_series_degree", inv_deg},
                       {"g_degree", g_deg}, {"g_max_on_domain", {gmax_lo, gmax_hi}}, {"t0_max", T0_MAX}};
    }

    void encrypt_state(Ops& o) override
    {
        st.assign(users.size(), State{});
        if (!decode)
            return;
        const int kl = k_level < 0 ? 1 << 30 : k_level, vl = v_level < 0 ? 1 << 30 : v_level;
        // Staged: per user, its key groups and first key (first), its value groups (second), as slot vectors.
        std::vector<std::pair<std::vector<Vec>, std::vector<Vec>>> kvs(users.size());
        for (size_t u = 0; u < users.size(); u++)
        {
            State& su = st[u];
            Vec kc = users[u]->tensor("k_cache"), vc = users[u]->tensor("v_cache");
            if (!staged)
            {
                for (int j = 0; j + 1 < seq; j++)
                {
                    su.k_cache.push_back(o.drop_to(o.enc(pack(kc, j, o.slots)), kl));
                    su.v_cache.push_back(o.drop_to(o.enc(pack(vc, j, o.slots)), vl));
                }
                continue;
            }
            const int cached = seq - 1;
            for (int g = 0; g * nb < cached; g++)
            {
                Vec kv(o.phys, 0.0), vv(o.phys, 0.0);
                for (int b = 0; b < nb && g * nb + b < cached; b++)
                {
                    const Vec kt = head_tile(kc, g * nb + b), vt = head_tile(vc, g * nb + b);
                    std::copy(kt.begin(), kt.end(), kv.begin() + b * pa);
                    std::copy(vt.begin(), vt.end(), vv.begin() + b * pa);
                }
                kvs[u].first.push_back(std::move(kv));
                kvs[u].second.push_back(std::move(vv));
            }
            kvs[u].first.push_back(pack(kc, 0, o.phys));
        }
        if (!staged)
            return;
        // Every user's cache is encrypted on the device that runs its row, every device at once (Ops::encrypt_on).
        std::vector<Ops::Seal> seals;
        for (size_t u = 0; u < users.size(); u++)
        {
            const int rank = fans_out(o) ? o.fan_rank(u, users.size()) : 0;
            for (const Vec& v : kvs[u].first)
                seals.push_back({&v, rank, kl});
            for (const Vec& v : kvs[u].second)
                seals.push_back({&v, rank, vl});
        }
        std::vector<Held> held = o.encrypt_on(seals);
        size_t i = 0;
        for (size_t u = 0; u < users.size(); u++)
        {
            State& su = st[u];
            for (size_t g = 0; g + 1 < kvs[u].first.size(); g++)
                su.k_groups.push_back(std::move(held[i++]));
            su.k_first = std::move(held[i++]);
            for (size_t g = 0; g < kvs[u].second.size(); g++)
                su.v_groups.push_back(std::move(held[i++]));
        }
    }

    // fans_out: this batch's users run their rows on several GPUs at once (Ops::fan_out), each with its cache there.
    bool fans_out(const Ops& o) const { return lanes > 1 && o.fan_out_users && o.fleet_size() > 1; }

    // advance: the last eval appended its token's key and value to the encrypted cache, so the next row has one more
    // key. The constants that depend on the key count (the valid key slots, kappa through 1 / (a + b n)) are rebuilt
    // for it (staged_constants), and every device drops the old ones' plaintexts; the others keep theirs.
    void advance(Ops& o) override
    {
        if (!staged || !decode)
            throw std::runtime_error(f.name + ": decode steps run staged decode attention");
        std::set<std::uint64_t> old;
        auto add = [&](const Const& c) {
            if (!c.is_uniform() && c.transient)
                old.insert(c.id);
        };
        std::function<void(const ChebNode*)> walk = [&](const ChebNode* n) {
            if (!n)
                return;
            for (const Const* c : {&n->c0, &n->c1, &n->top})
                add(*c);
            walk(n->q.get());
            walk(n->r.get());
        };
        for (const auto* v : {&score_scale, &z_scale, &z_off, &zh_off})
            for (const Const& c : *v)
                add(c);
        for (const Const* c : {&score_off, &half_valid})
            add(*c);
        walk(g_series.root.get());
        walk(y_series.at(0).root.get());
        seq++;
        staged_constants(slot_count);
        o.forget(old);
        for (int r = 1; o.fleet && r < o.fleet_size(); r++)
        {
            Peer& p = o.fleet->peer(r);
            p.run([&p, &old] { p.ops->forget(old); }).get();
        }
    }

    // project normalizes one token and refreshes its q | k | v tiles in one bootstrap.
    // QKV_KEEP: q | k | v is always refreshed right after its matvec (one level), with no pre-scale (two levels).
    static constexpr NormKeep QKV_KEEP{1 << 20, 3};

    Ops::Refreshed project(Ops& o, const CT& x, bool refresh_input, const std::string& t)
    {
        CT normed = block_norm(o, consts, x, refresh_input, f, dm, ph, t + "input", QKV_KEEP);
        CT qkv = o.matvec(d_qkv, normed, nullptr);
        return o.boot(qkv, t + "q|k|v", json::array({k_q, k_k, k_v}));
    }

    std::vector<CT> eval(Ops& o, const std::vector<CT>& xs, bool refresh_input) override
    {
        return staged ? eval_staged(o, xs, refresh_input) : eval_poly_exp(o, xs, refresh_input);
    }

    // eval_staged is the sq_poly decode row (see the struct comment): one bootstrap before every stage, and one
    // before the weighted sum of the values. A batch normalizes its users' inputs together, then runs project's
    // matvec and bootstrap and the row per user.
    std::vector<CT> eval_staged(Ops& o, const std::vector<CT>& xs, bool refresh_input)
    {
        if (xs.size() != 1)
            throw std::runtime_error(f.name + ": staged attention evaluates one decode row");
        const std::string pfx = f.name + ":";
        PhaseClock clock{o, phases};
        phases["staged"] = staged_info;
        phases["context"] = n_keys;
        phases["tokens"] = 1;
        if (lanes == 1)
        {
            Ops::Refreshed r = project(o, xs[0], refresh_input, pfx + "token0:");
            CT ctx = row(o, r, st[0], clock, true);
            CT branch = o.matvec(d_o, ctx, nullptr);
            clock.mark("finalize");
            return {branch + xs[0]};
        }
        std::vector<CT> normed =
            block_norm_users(o, consts, xs[0], refresh_input, f, dm, ph, pfx + "token0:input", QKV_KEEP);
        clock.mark("norm");
        Ops::Physical scope(o);
        std::vector<CT> in;
        for (int u = 0; u < lanes; u++)
            in.push_back(o.unpack(normed[u], u, lanes));
        std::vector<CT> qkv = o.matvec_users(d_qkv, in, nullptr);
        in.clear();
        if (fans_out(o))
        {
            // Every user's row on its own GPU at once; the block records user 0's phases (on GPU 0) apart.
            clock.mark("qkv_proj");
            json mine = json::object();
            in = o.fan_out(qkv, [&](Ops& uo, const CT& x, size_t u) {
                json scratch = json::object();
                PhaseClock uc{uo, u == 0 ? mine : scratch};
                Ops::Refreshed r = uo.boot(x, pfx + "token0:q|k|v", json::array({k_q, k_k, k_v}));
                return row(uo, r, st[u], uc, u == 0);
            });
            clock.mark("users");
            phases["user0"] = mine;
        }
        else
            for (int u = 0; u < lanes; u++)
            {
                Ops::Refreshed r = o.boot(qkv[u], pfx + "token0:q|k|v", json::array({k_q, k_k, k_v}));
                clock.mark("project");
                in.push_back(row(o, r, st[u], clock, u == 0));
            }
        CT branch = pack_users(o, o.matvec_users(d_o, in, nullptr), d_o, packing);
        clock.mark("finalize");
        return {branch + xs[0]};
    }

    // row is one user's decode row from its refreshed q | k | v to the attention context (o_proj's input): the new key
    // and value join the user's cache, then scores, stages and the weighted values, on o's device (the user's cache is
    // there). Only the recording user (one per batch) writes the block's shared fields.
    CT row(Ops& o, const Ops::Refreshed& r, State& s, PhaseClock& clock, bool record)
    {
        const std::string pfx = f.name + ":";
        // The new key and value go to base last % nb of group last / nb: their tile masked, then rotated there.
        CT q = o.extract(r, ext_q, pa);
        const int last = n_keys - 1, gl = last / nb, bl = last % nb;
        auto to_base = [&](const Const& mask, int tile_index) { return o.rot(o.scale(r, mask), (tile_index - bl) * pa); };
        CT k_new = to_base(base_k, 1), v_new = to_base(base_v, 2);
        if (gl < static_cast<int>(s.k_groups.size()))
        {
            s.k_groups[gl] = o.hold(*s.k_groups[gl].ct + k_new);
            s.v_groups[gl] = o.hold(*s.v_groups[gl].ct + v_new);
        }
        else
        {
            s.k_groups.push_back(o.hold(k_new));
            s.v_groups.push_back(o.hold(v_new));
        }
        clock.mark("project");

        // Scores less the first key's: group g's nb keys in one product, folded over the head block, scaled into g's
        // domain and moved to key slot g. They take two levels and the series g; when the weights then hold fewer than
        // the first stage needs, it refreshes them, needing two (its cubic pre-correction), and q drops the rest first
        // (so does the key cache, kept at q's level).
        const int stage_levels = 3 + cheb_depth(inv_deg) + 2 * newton;
        const int score_levels = 2 + g_series.depth();
        if (drop_early && q.levels_left() - score_levels < stage_levels)
            q = o.drop_to(q, score_levels + 2);
        if (record)
            k_level = q.levels_left();
        std::unique_ptr<CT> packed;
        for (int g = 0; g < groups; g++)
        {
            CT hs = o.fold(o.mul(q, *s.k_groups[g].ct - *s.k_first.ct), 1, dpad);
            CT m = o.rot(o.mulk(hs, score_scale[g]), -g);
            packed = packed ? std::make_unique<CT>(*packed + m) : std::make_unique<CT>(m);
        }
        CT w = o.cheb(o.addk(*packed, score_off), g_series, pfx + "g");
        clock.mark("scores");

        // Stages: t = t^2, z = its row sum, y ~ 1 / z (series, then Newton y (2 - z y) as 2 y (1 - (z / 2) y), the last
        // one undoubled), t = t^2 y.
        json stage_levels_left = json::array();
        for (int st_i = 0; st_i < stages; st_i++)
        {
            const std::string site = pfx + "stage" + std::to_string(st_i);
            w = refresh_weights(o, w, stage_levels, site + ":attn_w");
            CT w2 = o.mul(w, w);
            CT z = key_sum(o, w2);
            CT tz = o.addk(o.mulk(z, z_scale[st_i]), z_off[st_i]);
            CT zh = o.addk(o.mulk(z, half_valid), zh_off[st_i]);
            CT y = o.cheb(tz, y_series[st_i], site + ":inv_z");
            for (int i = 0; i < newton; i++)
            {
                y = y - o.mul(y, o.mul(zh, y));
                if (i + 1 < newton)
                    y = y + y;
            }
            w = o.mul(w2, y);
            stage_levels_left.push_back(w.levels_left());
        }
        clock.mark("stages");
        if (record)
        {
            phases["stage_levels"] = stage_levels;
            phases["levels_left_after_stage"] = stage_levels_left;
        }

        // Weighted values: group g's weights (key slot g of every base) to the block's first slot, doubled, spread
        // over the block, times value group g; the bases' partial sums fold into every base. The refreshed weights
        // drop to the levels the rest needs, so the spreads, the value products and o_proj work on fewer RNS limbs.
        w = o.drop_to(refresh_weights(o, w, 3 + OUTPUT_LEVELS, pfx + "out:attn_w"), 3 + OUTPUT_LEVELS);
        std::vector<int> shifts;
        for (int g = 1; g < groups; g++)
            shifts.push_back(g);
        std::vector<CT> shifted{w};
        if (!shifts.empty())
        {
            std::vector<CT> rs = w.rotate_hoisted(shifts);
            o.n.rotations += static_cast<long>(shifts.size());
            shifted.insert(shifted.end(), rs.begin(), rs.end());
        }
        std::unique_ptr<CT> acc;
        for (int g = 0; g < groups; g++)
        {
            CT e = o.spread(o.mulk(shifted[g], head_two), 1, dpad);
            if (record)
                v_level = e.levels_left();
            CT term = o.mul(e, *s.v_groups[g].ct);
            acc = acc ? std::make_unique<CT>(*acc + term) : std::make_unique<CT>(term);
        }
        return o.fold(*acc, pa, o.slots);
    }

    // refresh_weights bootstraps the weights (|w| <= 0.5: no pre-scale) when they hold fewer than `levels` levels.
    CT refresh_weights(Ops& o, const CT& w, int levels, const std::string& site)
    {
        if (w.levels_left() >= levels)
            return w;
        return o.scale(o.boot(w, site, 0), 1.0);
    }

    // key_sum is each key slot's row sum: across the bases, then over the key slots each way (i..i+kw-1 and
    // i-kw+1..i, less the slot counted twice).
    CT key_sum(Ops& o, const CT& c)
    {
        CT z = o.fold(c, pa, o.slots);
        return o.fold(z, 1, kw) + o.spread(z, 1, kw) - z;
    }

    // poly_exp_constants builds the bounded_poly_exp circuit's constants into consts once.
    void poly_exp_constants(int slots)
    {
        if (consts.series.count("inv_z"))
            return;
        const json& a = f.meta.at("attn");
        double B = a.at("logit_range_B");
        Vec pair_scale(slots, 0.0), pair_off(slots, 0.0), inv_scale(slots, 0.0), inv_off(slots, 0.0);
        int z_deg = static_cast<int>(a.at("inv_cheb_coeffs")[0].size()) - 1;
        std::vector<Vec> inv_c(z_deg + 1, Vec(slots, 0.0));
        for (int base = 0; base < slots; base += pa)
            for (int h = 0; h < nh; h++)
            {
                double lo = a.at("inv_sum_min")[h], hi = a.at("inv_sum_max")[h], zs = hi - lo;
                pair_scale[base + h * dpad] = 2.0 / B;
                for (int d = 0; d < dpad; d++)
                {
                    int i = base + h * dpad + d;
                    pair_off[i] = (B - 2.0 * a.at("shift_m")[h].get<double>()) / B;
                    inv_scale[i] = 2.0 / zs;
                    inv_off[i] = -(hi + lo) / zs;
                    if (d < hd)
                        for (int k = 0; k <= z_deg; k++)
                            inv_c[k][i] = a.at("inv_cheb_coeffs")[h][k];
                }
            }
        consts.vecs.emplace("pair_scale", Const(pair_scale));
        consts.vecs.emplace("pair_off", Const(pair_off));
        consts.vecs.emplace("inv_scale", Const(inv_scale));
        consts.vecs.emplace("inv_off", Const(inv_off));
        consts.vecs.emplace("ext_q", Const(extract_mask(slots, 0, pa, Vec(pa, std::ldexp(1.0, k_q)))));
        consts.vecs.emplace("ext_k", Const(extract_mask(slots, 1, pa, Vec(pa, std::ldexp(1.0, k_k)))));
        consts.vecs.emplace("ext_v", Const(extract_mask(slots, 2, pa, Vec(pa, std::ldexp(1.0, k_v)))));
        consts.series.emplace("exp", ChebSeries::scalar(coeffs_of(a.at("exp_cheb_coeffs"))));
        consts.series.emplace("inv_z", ChebSeries::of(inv_c));
    }

    std::vector<CT> eval_poly_exp(Ops& o, const std::vector<CT>& xs, bool refresh_input)
    {
        poly_exp_constants(o.slots);
        const Const &pair_scale = consts.vecs.at("pair_scale"), &pair_off = consts.vecs.at("pair_off"),
                    &inv_scale = consts.vecs.at("inv_scale"), &inv_off = consts.vecs.at("inv_off");
        const ChebSeries &expc = consts.series.at("exp"), &inv_c = consts.series.at("inv_z");
        Counts c0 = o.n;
        double t0 = now_ms();
        std::vector<CT> q;
        std::vector<CT>& k = st[0].k_cache;
        std::vector<CT>& v = st[0].v_cache;
        for (size_t i = 0; i < xs.size(); i++)
        {
            std::string t = f.name + ":token" + std::to_string(i) + ":";
            Ops::Refreshed r = project(o, xs[i], refresh_input, t);
            q.push_back(o.extract(r, consts.vecs.at("ext_q"), pa));
            k.push_back(o.extract(r, consts.vecs.at("ext_k"), pa));
            v.push_back(o.extract(r, consts.vecs.at("ext_v"), pa));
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
        long pairs = 0;
        for (int r = 0; r < rows; r++)
            for (int j = 0; j <= last(r); j++)
            {
                k_level = q[r].levels_left();
                CT hs = o.fold(o.mul(q[r], k[j]), 1, dpad);
                CT t = o.addk(o.spread(o.mulk(hs, pair_scale), 1, dpad), pair_off);
                CT wt = o.cheb(t, expc, f.name + ":exp");
                v_level = wt.levels_left();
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
            CT tz = o.addk(o.mulk(z, inv_scale), inv_off);
            CT invz = o.cheb(tz, inv_c, f.name + ":inv_z");
            CT ctx = o.mul(num, invz);
            CT branch = o.matvec(d_o, ctx, nullptr);
            outs.push_back(branch + xs[r]);
        }
        o.s.synchronize();
        phases["finalize_ms"] = now_ms() - t0;
        phases["finalize_ops"] = o.n.minus(c0).to_json();
        return outs;
    }
};

// make_block builds a block for a batch of users (one fixture each; B = 1 is one user) on the session's slots and
// moves its weight matrices to the device, and to every peer's (in parallel). The MLP runs on the batch's virtual
// slots (interleaved); Mamba and attention keep a circuit per user on the physical slots.
std::unique_ptr<Block> make_block(const std::vector<const Fixture*>& batch, ws5::Jit& jit, int slots, Fleet* fleet,
                                  int baby_ranks)
{
    const Fixture& f = *batch.at(0);
    const int B = static_cast<int>(batch.size());
    std::unique_ptr<Block> b;
    if (f.type == "mlp")
    {
        b = std::make_unique<MLP>(f, slots / B);
        for (Diagonals* d : b->matrices())
            if (B > 1)
                d->interleave(B);
    }
    else if (f.type == "mamba")
        b = std::make_unique<Mamba>(f, slots, batch);
    else if (f.type == "attention")
        b = std::make_unique<Attention>(f, slots, batch);
    else
        throw std::runtime_error("unsupported block_type " + f.type);
    for (Diagonals* d : b->matrices())
        d->split_baby(baby_ranks);
    for (Diagonals* d : b->matrices())
    {
        const ws5::SlotMaps maps = d->maps();
        std::vector<std::future<std::shared_ptr<Diagonals::Copy>>> parts;
        for (int r = 1; fleet && r < fleet->size(); r++)
        {
            Peer& p = fleet->peer(r);
            parts.push_back(p.run([d, &maps, &p] {
                auto c = std::make_shared<Diagonals::Copy>();
                c->dev = d->upload(*p.jit, maps);
                c->gpu.resize(d->num);
                return c;
            }));
        }
        std::exception_ptr error;
        try
        {
            d->local.dev = d->upload(jit, maps);
        }
        catch (...)
        {
            error = std::current_exception();
        }
        for (size_t i = 0; i < parts.size(); i++)
        {
            try
            {
                d->peers.emplace_back(parts[i].get(), &fleet->peer(static_cast<int>(i) + 1));
            }
            catch (...)
            {
                if (!error)
                    error = std::current_exception();
            }
        }
        if (error)
            std::rethrow_exception(error);
    }
    return b;
}

// harmonize_batch checks that a batch's fixtures of one block differ only in their prompt's tensors (input, carried
// state, reference) and refresh bounds, and gives each the batch's bounds, every site's largest: the batch shares one
// circuit, so one refresh scale per site. A lane fixture may hold only its prompt's tensors (batched_modal.py's
// strip_lane, which compared every weight tensor with user 0's when it dropped them): the batch reads weights from
// user 0's fixture alone.
void harmonize_batch(const std::vector<Fixture*>& batch)
{
    static const std::set<std::string> per_user{"input",      "expected_output", "expected_ssm_state", "conv_state",
                                                "ssm_state", "k_cache",         "v_cache"};
    Fixture& f0 = *batch.at(0);
    json bounds = f0.meta.at("refresh_bounds");
    for (Fixture* fu : batch)
    {
        json a = f0.meta, b = fu->meta;
        for (const char* k : {"refresh_bounds", "tensors", "weights_sha256", "weights_file"})
            a.erase(k), b.erase(k);
        if (a != b)
            throw std::runtime_error(fu->name + ": a batch's fixtures differ in more than their prompt's tensors");
        for (const auto& [name, ref] : f0.meta.at("tensors").items())
        {
            if (per_user.count(name) || !fu->has(name))
                continue;
            const Fixture::Raw r0 = f0.raw(name), ru = fu->raw(name);
            if (r0.length != ru.length || r0.dtype != ru.dtype ||
                std::memcmp(r0.data, ru.data, r0.length * ws5::dtype_bytes(r0.dtype)) != 0)
                throw std::runtime_error(fu->name + ": tensor " + name + " differs between a batch's fixtures");
        }
        for (const auto& [k, v] : fu->meta.at("refresh_bounds").items())
        {
            json& m = bounds[k];
            if (v.is_array())
                for (size_t i = 0; i < v.size(); i++)
                    m[i] = std::max(m[i].get<double>(), v[i].get<double>());
            else
                m = std::max(m.get<double>(), v.get<double>());
        }
    }
    for (Fixture* fu : batch)
        fu->meta["refresh_bounds"] = bounds;
}

// batch_input lays out every user's token input (one token each) in the batch layout: user u's virtual slot v (entry
// v mod the padded hidden size) at physical slot v B + u.
Vec batch_input(const std::vector<const Fixture*>& batch, int slots)
{
    const int B = static_cast<int>(batch.size());
    Vec out(slots, 0.0);
    for (int u = 0; u < B; u++)
    {
        const Fixture& f = *batch[u];
        const int d = f.meta.at("hidden_size");
        const Vec in = f.tensor("input");
        if (static_cast<int>(in.size()) != d)
            throw std::runtime_error(f.name + ": a batch user's fixture holds one token");
        const Vec v = tile(in, next_pow2(d), slots / B);
        for (int i = 0; i < slots / B; i++)
            out[i * B + u] = v[i];
    }
    return out;
}

// decrypt_lane returns user u's first d entries of a batch ciphertext.
Vec decrypt_lane(Ops& o, const CT& c, int u, int d)
{
    const Vec dec = o.s.decrypt(c);
    Vec out(d);
    for (int i = 0; i < d; i++)
        out[i] = dec[static_cast<size_t>(i) * o.lanes + u];
    return out;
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

// setup encodes, on device `rank` (the calling thread's), the diagonals of its giant steps (giant_range, as matvec
// splits them over `ranks` devices) of every matrix the prime pass met, shallowest (smallest) first, and keeps them
// while the budget lasts (matrices lists those it kept any of); the rest are encoded just in time. Throws if a matrix
// was never multiplied.
json setup(Ops& o, int rank, int ranks, std::vector<Diagonals*> mats, double budget_bytes)
{
    std::stable_sort(mats.begin(), mats.end(), [](const Diagonals* a, const Diagonals* b) { return a->depth > b->depth; });
    const double t0 = now_ms();
    double bytes = 0;
    long cached = 0, assigned = 0;
    bool full = budget_bytes <= 0;
    json per = json::array();
    for (Diagonals* D : mats)
    {
        if (D->depth < 0)
            throw std::runtime_error(D->name + ": the prime pass never multiplied this matrix");
        const int dr = std::min(ranks, D->giants);
        if (rank >= dr)
            continue;
        const std::pair<int, int> g = giant_range(D->giants, dr, rank);
        Diagonals::Copy& on = D->on(rank);
        assigned += static_cast<long>(g.second - g.first) * D->baby;
        long dc = 0;
        double db = 0;
        for (int i = g.first * D->baby; i < g.second * D->baby && !full; i++)
        {
            try
            {
                auto p = std::make_unique<Plain>(o.jit.encode(*on.dev, D->baby, i, D->depth));
                const double pb = static_cast<double>(p->size()) * sizeof(std::uint64_t);
                full = bytes + pb > budget_bytes;
                if (full)
                    break;
                bytes += pb;
                db += pb;
                on.gpu[i] = std::move(p);
                dc++;
            }
            catch (const std::exception&)
            {
                full = true;
            }
        }
        cached += dc;
        if (dc > 0)
            per.push_back({{"matrix", D->name}, {"depth", D->depth}, {"diagonals", D->num}, {"gpu_encoded", dc},
                           {"gpu_gib", gib(db)}});
    }
    o.s.synchronize();
    o.jit.drain_timing();
    return {{"rank", rank}, {"setup_ms", now_ms() - t0}, {"diagonals_assigned", assigned},
            {"diagonals_gpu_encoded", cached}, {"gpu_encoded_gib", gib(bytes)}, {"budget_gib", gib(budget_bytes)},
            {"budget_exhausted", full}, {"matrices", per}};
}

// footprint is the device memory every diagonal of mats would take pre-encoded at its matvec's depth: one diagonal of
// each matrix encoded to size it.
json footprint(Ops& o, const std::vector<Diagonals*>& mats)
{
    double bytes = 0;
    long diagonals = 0;
    for (const Diagonals* D : mats)
    {
        const Plain p = o.jit.encode(*D->local.dev, D->baby, 0, D->depth);
        bytes += static_cast<double>(p.size()) * sizeof(std::uint64_t) * D->num;
        diagonals += D->num;
    }
    o.s.synchronize();
    o.jit.drain_timing();
    return {{"diagonals", diagonals}, {"gib", gib(bytes)}};
}

// budget_for is the byte budget for pre-encoded diagonals on the calling thread's device.
// constant_budget_for is the device memory Ops' constant cache may take: const_gib, at most the free memory past
// reserve_gib (on a device that reports no memory, the plaintext stand-in, const_gib alone).
double constant_budget_for(double const_gib, double reserve_gib);

double budget_for(double cache_gib, double reserve_gib)
{
    const json m = memory_status();
    return std::min(cache_gib, std::max(0.0, m["device_free_gib"].get<double>() + m["pool_free_gib"].get<double>() -
                                                 reserve_gib)) *
           1024.0 * 1024.0 * 1024.0;
}

// peer_folded is each peer's folded counts (rank r at r - 1).
std::vector<Counts> peer_folded(Ops& o)
{
    std::vector<Counts> out;
    for (int r = 1; o.fleet && r < o.fleet->size(); r++)
        out.push_back(o.fleet->peer(r).folded);
    return out;
}

// drain_ranks drains every device's just-in-time timing since the last drain (each on its own thread). It returns
// their sum, and in `ranks` each device's share of the work since the snapshots: its timing and counts (rank 0's are
// the primary's total minus what the peers' folded into it).
ws5::Timing drain_ranks(Ops& o, const Counts& before, const std::vector<Counts>& peers_before, json& ranks)
{
    const ws5::Timing own = o.jit.drain_timing();
    ws5::Timing total = own;
    auto timing = [](const ws5::Timing& t) {
        return json{{"encode_ms", t.encode_ms}, {"mac_ms", t.mac_ms}, {"batches", t.batches},
                    {"prefetch_hits", t.prefetch_hits}, {"prefetch_misses", t.prefetch_misses}};
    };
    ranks = json::array();
    Counts peers;
    for (int r = 1; o.fleet && r < o.fleet->size(); r++)
    {
        Peer& p = o.fleet->peer(r);
        const ws5::Timing t = p.run([&p] { return p.jit->drain_timing(); }).get();
        total.encode_ms += t.encode_ms;
        total.mac_ms += t.mac_ms;
        total.batches += t.batches;
        total.prefetch_hits += t.prefetch_hits;
        total.prefetch_misses += t.prefetch_misses;
        const Counts d = p.folded.minus(peers_before.at(r - 1));
        peers = peers.plus(d);
        ranks.push_back({{"rank", r}, {"jit", timing(t)}, {"ops", d.to_json()}});
    }
    if (o.fleet)
        ranks.insert(ranks.begin(), json{{"rank", 0}, {"jit", timing(own)}, {"ops", o.n.minus(before).minus(peers).to_json()}});
    return total;
}

// PassResult is one timed evaluation of a run's blocks (consecutive layers in a stack) on given inputs.
struct PassResult
{
    std::vector<std::vector<CT>> outs;
    json layers = json::array();
    // Without op_sync, the pass's just-in-time timing (drained once at its end).
    json jit;
    double total_ms = 0, encrypt_state_ms = 0;
    // The timed interval in Unix seconds, so concurrent processes' passes can be lined up (run_throughput_64u.py).
    double start_unix = 0, end_unix = 0;
    size_t pool_peak = 0;
};

// run_pass encrypts every block's carried state (or, with carry, takes the state the previous pass left: a decode
// step), then evaluates the blocks back to back: total_ms is that one wall-clock interval, and each layer's eval_ms its
// share of it. A stack layer refreshes its input for its norm, which needs most of a refresh's levels, but adds the
// residual from the unrefreshed input: the residual stream never passes through a bootstrap, so a refresh's error
// reaches the output only through the normalized branch, and the stream keeps the levels its last branch left (two or
// more).
PassResult run_pass(Ops& o, Session& session, std::vector<std::unique_ptr<Block>>& blocks,
                    const std::vector<const Fixture*>& fx, const std::vector<std::vector<CT>>& inputs, bool stack,
                    bool carry = false)
{
    PassResult r;
    for (int p = 1; o.fleet && p < o.fleet->size(); p++)
        o.fleet->peer(p).ops->corrections = o.corrections;
    // Each device's giant-step requests from here to the next pass are this pass's (the prefetch replays them).
    o.jit.begin_pass();
    for (int p = 1; o.fleet && p < o.fleet->size(); p++)
    {
        Peer& peer = o.fleet->peer(p);
        peer.run([&peer] { peer.jit->begin_pass(); }).get();
    }
    const double te = now_ms();
    for (auto& b : blocks)
        carry ? b->advance(o) : b->encrypt_state(o);
    session.synchronize();
    r.encrypt_state_ms = now_ms() - te;
    o.jit.drain_timing();
    o.pool_peak = 0;
    o.sample_memory();
    const double start = now_ms();
    r.start_unix = unix_s();
    for (size_t i = 0; i < blocks.size(); i++)
    {
        blocks[i]->phases = json::object();
        Counts c0 = o.n;
        const std::vector<Counts> p0 = peer_folded(o);
        size_t r0 = o.refreshes.size();
        o.min_levels_left = 1 << 30;
        const std::vector<CT>& xs = stack && i > 0 ? r.outs.back() : inputs[stack ? 0 : i];
        const double t0 = now_ms();
        r.outs.push_back(blocks[i]->eval(o, xs, stack && i > 0));
        if (op_sync)
            session.synchronize();
        const double ms = now_ms() - t0;
        json ranks;
        // Draining the just-in-time timing waits for its events, so without op_sync it waits for the pass's end.
        const ws5::Timing jt = op_sync ? drain_ranks(o, c0, p0, ranks) : ws5::Timing{};
        o.sample_memory();
        json refs(o.refreshes.begin() + r0, o.refreshes.end());
        r.layers.push_back({{"block_name", fx[i]->name}, {"block_type", fx[i]->type}, {"mode", blocks[i]->mode()},
                            {"layer_index", fx[i]->meta.at("layer_index")}, {"eval_ms", ms},
                            {"ops", o.n.minus(c0).to_json()}, {"refreshes", refs},
                            {"min_levels_left", o.min_levels_left},
                            {"output_levels_left", r.outs.back()[0].levels_left()}, {"phases", blocks[i]->phases},
                            {"jit", {{"encode_ms", jt.encode_ms}, {"mac_ms", jt.mac_ms}, {"batches", jt.batches},
                                     {"prefetch_hits", jt.prefetch_hits}, {"prefetch_misses", jt.prefetch_misses}}},
                            {"pool_peak_gib_so_far", gib(o.pool_peak)}});
        if (o.fleet)
            r.layers.back()["ranks"] = ranks;
        std::cerr << "[gpu] " << fx[i]->name << " " << ms << " ms, bootstraps " << o.n.minus(c0).bootstraps
                  << ", diagonal encodes " << o.n.minus(c0).diagonal_encodes << ", jit encode " << jt.encode_ms
                  << " ms, mac " << jt.mac_ms << " ms, prefetched " << jt.prefetch_hits << "/"
                  << jt.prefetch_hits + jt.prefetch_misses << ", pool peak " << gib(o.pool_peak) << " GiB" << std::endl;
    }
    if (!op_sync)
    {
        session.synchronize();
        json ranks;
        const ws5::Timing jt = drain_ranks(o, o.n, peer_folded(o), ranks);
        r.jit = {{"encode_ms", jt.encode_ms}, {"mac_ms", jt.mac_ms}, {"batches", jt.batches},
                 {"prefetch_hits", jt.prefetch_hits}, {"prefetch_misses", jt.prefetch_misses}};
    }
    r.total_ms = now_ms() - start;
    r.end_unix = unix_s();
    r.pool_peak = o.pool_peak;
    return r;
}

// refresh_states refreshes each block's carried state for the next token after a pass, timed per block.
void refresh_states(Ops& o, std::vector<std::unique_ptr<Block>>& blocks, PassResult& pass)
{
    for (size_t i = 0; i < blocks.size(); i++)
    {
        const Counts c0 = o.n;
        const std::vector<Counts> p0 = peer_folded(o);
        json st = blocks[i]->refresh_state(o);
        json ranks;
        drain_ranks(o, c0, p0, ranks);
        if (!st.is_null())
        {
            if (o.fleet)
                st["ranks"] = ranks;
            pass.layers[i]["state_refresh"] = st;
        }
    }
}

Vec read_f64(const std::string& path)
{
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    if (!is)
        throw std::runtime_error("cannot read " + path);
    Vec v(static_cast<size_t>(is.tellg()) / 8);
    is.seekg(0);
    is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 8));
    return v;
}

// decode runs up to `steps` autoregressive steps of a stack with its client, the process at the other end of stdin
// and stdout. Step 0 starts from the fixtures' state and token (first); every later step from the state the step before
// left (Block::advance) and the token the client picked. After a step only the last layer's output is decrypted, to
// <dir>/stepNN.output.f64, and announced as "[decode] step N <path>"; the client answers "next <path>" (the next
// token's layer-0 input: hidden_size float64, encrypted here as the client would) or "stop". A step that leaves a
// Mamba state no level for the next one refreshes every state before it ends, inside its own time.
// refresh_every > 0 also refreshes after every refresh_every-th step (a short run's check of the refreshed state).
json decode(Ops& o, Session& session, std::vector<std::unique_ptr<Block>>& blocks, const std::vector<const Fixture*>& fx,
            const std::vector<CT>& first, const std::string& dir, int steps, int refresh_every)
{
    std::filesystem::create_directories(dir);
    const int d = fx.back()->meta.at("hidden_size");
    std::vector<std::vector<CT>> input{first};
    json out = json::array();
    for (int t = 0; t < steps; t++)
    {
        const double t0 = now_ms();
        PassResult pass = run_pass(o, session, blocks, fx, input, true, t > 0);
        int levels = 1 << 30;
        for (const auto& b : blocks)
            if (b->state_levels_left() >= 0)
                levels = std::min(levels, b->state_levels_left());
        const bool refresh = levels <= 0 || (refresh_every > 0 && (t + 1) % refresh_every == 0);
        const double tr = now_ms();
        if (refresh)
            refresh_states(o, blocks, pass);
        const double refresh_ms = now_ms() - tr;
        char name[32];
        std::snprintf(name, sizeof name, "step%02d.output.f64", t);
        const std::string path = dir + "/" + name;
        const double td = now_ms();
        write_f64(path, decrypt_tokens(o, pass.outs.back(), d));
        const double decrypt_ms = now_ms() - td;
        json layers = json::array();
        double boots = 0, refresh_boots = 0;
        for (const json& l : pass.layers)
        {
            const double b = l["ops"]["bootstraps"].get<double>();
            boots += b;
            json row = {{"block_name", l["block_name"]}, {"eval_ms", l["eval_ms"]}, {"bootstraps", b}};
            if (l.contains("state_refresh"))
            {
                row["state_refresh_ms"] = l["state_refresh"]["ms"];
                refresh_boots += l["state_refresh"]["ops"]["bootstraps"].get<double>();
            }
            layers.push_back(row);
        }
        out.push_back({{"step", t}, {"state_from", t == 0 ? "the fixtures' prefill state, encrypted now" : "the previous step"},
                       {"state_ms", pass.encrypt_state_ms}, {"eval_ms", pass.total_ms},
                       {"state_levels_left", levels}, {"state_refreshed", refresh}, {"state_refresh_ms", refresh_ms},
                       {"decrypt_ms", decrypt_ms}, {"server_ms", now_ms() - t0}, {"bootstraps", boots},
                       {"state_refresh_bootstraps", refresh_boots}, {"pool_peak_gib", gib(pass.pool_peak)},
                       {"layers", layers}});
        std::cerr << "[gpu] decode step " << t << ": eval " << pass.total_ms << " ms, state levels left " << levels
                  << (refresh ? ", states refreshed in " + std::to_string(refresh_ms) + " ms" : "") << std::endl;
        std::cout << "[decode] step " << t << " " << path << std::endl;
        std::string line;
        if (!std::getline(std::cin, line) || line == "stop" || t + 1 == steps)
            break;
        if (line.rfind("next ", 0) != 0)
            throw std::runtime_error("decode: the client answered '" + line + "'");
        const double te = now_ms();
        const Vec x = read_f64(line.substr(5));
        if (static_cast<int>(x.size()) != d)
            throw std::runtime_error("decode: the next input has " + std::to_string(x.size()) + " values, not " +
                                     std::to_string(d));
        input = {encrypt_all(o, {tile(x, next_pow2(d), o.slots)})};
        session.synchronize();
        out.back()["next_input_encrypt_ms"] = now_ms() - te;
    }
    return out;
}

// jit_check compares the just-in-time diagonals of D's first giant step with HEonGPU's own encoder and products, at a
// fresh ciphertext's depth and at a matvec's (levels 8): see ws5::CheckResult. Throws on any difference.
json jit_check(Ops& o, Diagonals& D)
{
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    Vec x(o.slots);
    for (double& v : x)
        v = u(rng);
    json out = json::array();
    bool exact = true;
    for (int levels : {1 << 30, 8})
    {
        const std::vector<CT> bab = o.babies(o.drop_to(o.enc(x), levels), D);
        const ws5::CheckResult r = o.jit.check(*D.local.dev, D.pack.raw, D.pack.dtype, D.pack.raw_cols, D.maps(), D.baby, 0, bab);
        out.push_back({{"matrix", D.name}, {"depth", r.depths}, {"values_compared", r.values_compared},
                       {"value_mismatches", r.value_mismatches}, {"plaintext_words_compared", r.plaintext_words_compared},
                       {"plaintext_word_mismatches", r.plaintext_word_mismatches},
                       {"ciphertext_words_compared", r.ciphertext_words_compared},
                       {"ciphertext_word_mismatches", r.ciphertext_word_mismatches}});
        exact = exact && r.value_mismatches == 0 && r.plaintext_word_mismatches == 0 && r.ciphertext_word_mismatches == 0;
    }
    if (!exact)
        throw std::runtime_error("just-in-time diagonals differ from HEonGPU's encoder: " + out.dump());
    return out;
}

// peer_check sends one ciphertext to each peer, which rotates it by one, halves it and bootstraps it with its own
// keys; the primary decrypts the result. A peer that did not hold the primary's secret (or its device's constants)
// would return noise. Throws above 1e-4.
json peer_check(Ops& o, Fleet& fleet)
{
    Ops::Physical scope(o);
    Vec probe(o.slots), want(o.slots);
    for (int i = 0; i < o.slots; i++)
        probe[i] = 0.8 * std::sin(0.37 * i + 0.1);
    for (int i = 0; i < o.slots; i++)
        want[i] = 0.5 * probe[(i + 1) % o.slots];
    const CT c = o.s.encrypt(probe);
    o.s.synchronize();
    std::vector<std::future<CT>> parts;
    WaitAll<CT> guard{parts};
    for (int r = 1; r < fleet.size(); r++)
    {
        Peer& p = fleet.peer(r);
        parts.push_back(p.run([&p, &c] {
            Ops& po = *p.ops;
            CT b = po.jit.settled(po.mulc(po.rot(po.adopt(c), 1), 0.5).bootstrap());
            po.s.synchronize();
            return b;
        }));
    }
    json out = json::array();
    double worst = 0;
    fleet.gather(parts, [&](size_t i, const CT& b) {
        ws5::Copied back;
        const Vec got = o.s.decrypt(ws5::adopt(o.s, b, back));
        double e = 0;
        for (int k = 0; k < o.slots; k++)
            e = std::max(e, std::abs(got[k] - want[k]));
        worst = std::max(worst, e);
        const Counts& pn = fleet.peer(static_cast<int>(i) + 1).ops->n;
        out.push_back({{"rank", i + 1}, {"max_abs_error", e}, {"to_peer_ms", pn.transfer_ms},
                       {"from_peer_ms", back.ms}, {"bytes", back.bytes}});
    });
    for (int r = 1; r < fleet.size(); r++)
        fleet.fold(o, r);
    if (!(worst < 1e-4))
        throw std::runtime_error("peer_check: a peer's rotate + bootstrap decrypts wrong on the primary: " + out.dump());
    return out;
}

// shard_check multiplies one fresh ciphertext by D on the primary alone and split over the fleet, and compares the two
// decryptions: splitting the giant steps must change nothing beyond CKKS noise. Throws above 1e-4 of the output's size.
json shard_check(Ops& o, Diagonals& D)
{
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    Vec x(o.slots);
    for (double& v : x)
        v = u(rng);
    const CT c = o.drop_to(o.enc(x), 8);
    const int depth = D.depth;
    Fleet* fleet = o.fleet;
    o.fleet = nullptr;
    D.depth = -1;
    const Vec one = o.s.decrypt(o.matvec(D, c, nullptr));
    o.fleet = fleet;
    D.depth = -1;
    const Vec many = o.s.decrypt(o.matvec(D, c, nullptr));
    D.depth = depth;
    double diff = 0, ref = 0;
    for (int i = 0; i < o.slots; i++)
    {
        diff = std::max(diff, std::abs(one[i] - many[i]));
        ref = std::max(ref, std::abs(one[i]));
    }
    json out = {{"matrix", D.name}, {"giants", D.giants}, {"ranks", std::min(o.fleet_size(), D.giants)},
                {"max_abs_difference", diff}, {"max_abs_output", ref}};
    if (!(diff <= 1e-4 * std::max(1.0, ref)))
        throw std::runtime_error("shard_check: the split matvec differs from the single-GPU one: " + out.dump());
    return out;
}

// baby_bench measures the baby-step choice on the fleet, on D and a fresh ciphertext at 8 levels (every diagonal
// encoded just in time; medians of 3 after a warm-up): one matvec with the split baby step and with the single-device
// one, and for each, the two ways every peer can get its baby steps: form them from its copy of x (what the matvec
// does), or copy GPU 0's over NVLink (sharing). Restores D.
json baby_bench(Ops& o, Diagonals& D)
{
    std::mt19937_64 rng(13);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    Vec x(o.slots);
    for (double& v : x)
        v = u(rng);
    const CT c = o.drop_to(o.enc(x), 8);
    const int saved_baby = D.baby, saved_depth = D.depth, ranks = o.fleet_size();
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto timed = [&](auto f) {
        std::vector<double> ms;
        for (int i = 0; i < 4; i++)
        {
            o.s.synchronize();
            const double t = now_ms();
            f();
            o.s.synchronize();
            if (i > 0)
                ms.push_back(now_ms() - t);
        }
        return median(ms);
    };
    json out = json::array();
    for (int b : {choose_baby_split(D.num, ranks), choose_baby(D.num)})
    {
        D.baby = b;
        D.giants = D.num / b;
        D.depth = -1;
        const double matvec_ms = timed([&] { (void) o.matvec(D, c, nullptr); });
        // Every peer forms its own baby steps from x.
        const double own_ms = timed([&] {
            std::vector<std::future<void>> parts;
            WaitAll<void> guard{parts};
            for (int r = 1; r < ranks; r++)
            {
                Peer& p = o.fleet->peer(r);
                parts.push_back(p.run([&p, &c, &D] {
                    { const std::vector<CT> bab = p.ops->babies(p.ops->adopt(c), D); }
                    p.ops->s.synchronize();
                }));
            }
            for (auto& f : parts)
                f.get();
        });
        // GPU 0 forms them once and every peer copies them.
        const double share_ms = timed([&] {
            const std::vector<CT> bab = o.babies(c, D);
            o.s.synchronize();
            std::vector<std::future<void>> parts;
            WaitAll<void> guard{parts};
            for (int r = 1; r < ranks; r++)
            {
                Peer& p = o.fleet->peer(r);
                parts.push_back(p.run([&p, &bab] {
                    {
                        std::vector<CT> mine;
                        for (const CT& v : bab)
                            mine.push_back(p.ops->adopt(v));
                    }
                    p.ops->s.synchronize();
                }));
            }
            for (auto& f : parts)
                f.get();
        });
        out.push_back({{"baby", b}, {"giants", D.giants}, {"split", b != choose_baby(D.num)}, {"matvec_ms", matvec_ms},
                       {"peers_form_baby_steps_ms", own_ms}, {"gpu0_forms_and_peers_copy_ms", share_ms}});
    }
    for (int r = 1; r < ranks; r++)
        o.fleet->fold(o, r);
    D.baby = saved_baby;
    D.giants = D.num / saved_baby;
    D.depth = saved_depth;
    return {{"matrix", D.name}, {"diagonals", D.num}, {"ranks", ranks}, {"levels_left", c.levels_left()},
            {"variants", out}};
}

double constant_budget_for(double const_gib, double reserve_gib)
{
    size_t dev_free = 0, dev_total = 0;
    cudaMemGetInfo(&dev_free, &dev_total);
    return dev_total == 0 ? const_gib * 1024.0 * 1024.0 * 1024.0 : budget_for(const_gib, reserve_gib);
}

// set_constant_budgets gives every device's constant cache its budget (constant_budget_for, each on its own thread).
void set_constant_budgets(Ops& o, double const_gib, double reserve_gib)
{
    o.constant_budget = constant_budget_for(const_gib, reserve_gib);
    for (int r = 1; o.fleet && r < o.fleet->size(); r++)
    {
        Peer& p = o.fleet->peer(r);
        p.run([&p, const_gib, reserve_gib] { p.ops->constant_budget = constant_budget_for(const_gib, reserve_gib); })
            .get();
    }
}

// forget_constants drops every device's encoded constants (each on its own thread).
void forget_constants(Ops& o)
{
    o.forget_constants();
    for (int r = 1; o.fleet && r < o.fleet->size(); r++)
    {
        Peer& p = o.fleet->peer(r);
        p.run([&p] { p.ops->forget_constants(); }).get();
    }
}

// constants_status reports the constants: how many each block holds on the host, and the plaintexts each device keeps.
json constants_status(Ops& o, std::vector<std::unique_ptr<Block>>& blocks)
{
    long vecs = 0, series = 0;
    for (auto& b : blocks)
    {
        vecs += static_cast<long>(b->consts.vecs.size());
        series += static_cast<long>(b->consts.series.size());
    }
    auto device = [](const Ops& d, int r) {
        return json{{"rank", r}, {"plaintexts", d.plains.size()}, {"gib", gib(d.constant_bytes)},
                    {"budget_gib", d.constant_budget > 1e200 ? json() : json(gib(d.constant_budget))},
                    {"budget_spent", d.constants_full}};
    };
    json devices = json::array();
    devices.push_back(device(o, 0));
    for (int r = 1; o.fleet && r < o.fleet->size(); r++)
    {
        Peer& p = o.fleet->peer(r);
        devices.push_back(p.run([&p, &device, r] { return device(*p.ops, r); }).get());
    }
    return {{"cache", o.cache_constants}, {"lazy_block_vectors", vecs}, {"lazy_block_series", series},
            {"devices", devices}};
}

} // namespace

int main(int argc, char* argv[])
{
    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2)
        args[argv[i]] = argv[i + 1];
    setup_log("start");
    const std::string mode = args.count("--mode") ? args["--mode"] : "blocks";
    const int usable = args.count("--usable-levels") ? std::stoi(args["--usable-levels"]) : 14;
    const double reserve_gib = args.count("--reserve-gb") ? std::stod(args["--reserve-gb"]) : 12.0;
    // --cache-gb caps setup's pre-encoded diagonals (default: all the memory past --reserve-gb); 0 encodes every
    // diagonal just in time.
    const double cache_gib = args.count("--cache-gb") ? std::stod(args["--cache-gb"]) : 1e9;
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
    // --const-cache 0 encodes every vector constant at use instead of once per device and level (Const); --cold-first 1
    // drops every device's encoded constants before the first online pass, which then encodes them as a deployment's
    // first token would (cold), while later passes reuse them (warm).
    const bool const_cache = !args.count("--const-cache") || args["--const-cache"] != "0";
    const bool cold_first = args.count("--cold-first") && args["--cold-first"] != "0";
    // --const-gb caps each device's constant cache (default: the memory past --reserve-gb when the prime pass starts).
    const double const_gib = args.count("--const-gb") ? std::stod(args["--const-gb"]) : 1e9;
    // --split-baby 0 keeps every matvec's single-device baby step on several GPUs (choose_baby_split's A/B).
    const bool split_baby = !args.count("--split-baby") || args["--split-baby"] != "0";
    primary_giants = !args.count("--primary-giants") || args["--primary-giants"] != "0";
    // --op-sync and --drop-early (or WS5_OP_SYNC, WS5_DROP_EARLY: an A/B's variants), default 1.
    auto flag = [&](const char* arg, const char* env) {
        if (args.count(arg))
            return args[arg] != "0";
        const char* e = std::getenv(env);
        return !(e && std::string(e) == "0");
    };
    op_sync = flag("--op-sync", "WS5_OP_SYNC");
    drop_early = flag("--drop-early", "WS5_DROP_EARLY");
    ssm_head_scales = flag("--ssm-head-scales", "WS5_SSM_HEAD_SCALES");
    // --fan-out-users 0 runs a batch's per-user circuits one after another on several GPUs, each spread over them,
    // instead of each user's on its own GPU at once (Ops::fan_out).
    const bool fan_out_users = !args.count("--fan-out-users") || args["--fan-out-users"] != "0";
    // --gpus (or WS5_GPUS): devices of this node to spread matvecs and state refreshes over (default 1).
    const char* gpus_env = std::getenv("WS5_GPUS");
    const int gpus = std::max(1, args.count("--gpus") ? std::stoi(args["--gpus"]) : gpus_env && *gpus_env ? std::atoi(gpus_env) : 1);
    const std::string ddir = args.count("--decrypted-dir") ? args["--decrypted-dir"] : ".";
    // --decode-steps N: a stack generates up to N tokens with the client on stdin/stdout (see decode) in place of the
    // online repeats; --decode-dir holds the decrypted last-layer outputs (default <decrypted-dir>/decode).
    const int decode_steps = args.count("--decode-steps") ? std::stoi(args["--decode-steps"]) : 0;
    // --decode-refresh-every N also refreshes the carried state after every N-th step (a short run's refresh check).
    const int decode_refresh_every = args.count("--decode-refresh-every") ? std::stoi(args["--decode-refresh-every"]) : 0;
    const std::string decode_dir = args.count("--decode-dir") ? args["--decode-dir"] : ddir + "/decode";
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
        setup_log("fixtures loaded: " + std::to_string(fixtures.size()) + " blocks");
        // A batch: --lanes B users, user 0's fixtures in --fixtures, users 1..B-1's (same blocks, same order) in
        // --lane-fixtures, one ';'-separated list per user.
        const int lanes = args.count("--lanes") ? std::stoi(args["--lanes"]) : 1;
        std::vector<std::vector<Fixture>> lane_fixtures(1);
        if (lanes > 1)
        {
            std::stringstream ls(args.at("--lane-fixtures"));
            std::string group;
            while (std::getline(ls, group, ';'))
            {
                std::stringstream gs(group);
                std::string p;
                lane_fixtures.emplace_back();
                while (std::getline(gs, p, ','))
                    if (!p.empty())
                        lane_fixtures.back().push_back(Fixture::load(p));
                if (lane_fixtures.back().size() != fixtures.size())
                    throw std::runtime_error("--lane-fixtures: every user needs one fixture per block");
            }
            if (static_cast<int>(lane_fixtures.size()) != lanes || (lanes & (lanes - 1)) != 0)
                throw std::runtime_error("--lanes is a power of two with lanes - 1 groups in --lane-fixtures");
        }
        // batches[i]: block i's fixture for every user.
        std::vector<std::vector<const Fixture*>> batches(fixtures.size());
        for (size_t i = 0; i < fixtures.size(); i++)
        {
            std::vector<Fixture*> batch{&fixtures[i]};
            for (int u = 1; u < lanes; u++)
                batch.push_back(&lane_fixtures[u][i]);
            if (lanes > 1)
                harmonize_batch(batch);
            batches[i].assign(batch.begin(), batch.end());
        }
        setup_log("lane fixtures loaded and harmonized (" + std::to_string(lanes) + " lanes)");
        Session session(preset);
        session.synchronize();
        report["keygen_ms"] = now_ms() - t0;
        setup_log("GPU 0 session ready (keys, bootstrap preparation, checks)");
        ws5::Jit jit(session);
        Ops o{session, jit, session.slot_count(), policies.at(0)};
        o.phys = o.slots;
        o.cache_constants = const_cache;
        o.fan_out_users = fan_out_users;
        // --cheb-split-min D: the smallest subtree degree a Chebyshev series splits into over several GPUs (0: none).
        if (args.count("--cheb-split-min"))
            o.cheb_split_min = std::stoi(args["--cheb-split-min"]);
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
                             {"op_sync", op_sync},
                             {"drop_early", drop_early},
                             {"ssm_head_scales", ssm_head_scales},
                             {"bootstrap_input_level", lv.input_level},
                             {"bootstrap_output_level", lv.output_level},
                             {"security", std::string(WS5_LIBRARY) + " " + preset_name +
                                              " bootstrapping preset in a sec128 context"}};
#ifdef WS5_BACKEND_DETAILS
        report["backend"]["details"] = WS5_BACKEND_DETAILS(session, preset);
#endif
        report["self_check"] = self_check(o);
        setup_log("GPU 0 self check done");
        report["memory_after_keygen"] = memory_status();
        report["lanes"] = lanes;
        o.set_lanes(lanes);

        // Peers: one thread per further GPU, each building its session (the primary's secret, its own keys), Jit and
        // Ops in parallel; then peer_check.
        std::unique_ptr<Fleet> fleet;
        if (gpus > 1)
        {
            const int have = ws5::device_count();
            if (have < gpus)
                throw std::runtime_error("--gpus " + std::to_string(gpus) + " but " + std::to_string(have) + " devices");
            const double tf = now_ms();
            setup_log("peer links: enabling");
            const ws5::PeerLinks links = ws5::enable_peer_links(session, gpus);
            const double links_ms = now_ms() - tf;
            setup_log("peer links: done");
            fleet = std::make_unique<Fleet>();
            for (int r = 1; r < gpus; r++)
                fleet->peers.push_back(std::make_unique<Peer>(r));
            std::vector<std::future<json>> made;
            WaitAll<json> guard{made};
            for (int r = 1; r < gpus; r++)
            {
                Peer& p = fleet->peer(r);
                made.push_back(p.run([&p, &preset, &session, &o, gpus] {
                    const double t = now_ms();
                    setup_log("rank " + std::to_string(p.device()) + ": session starting");
                    p.session = ws5::peer_session(preset, session, gpus);
                    setup_log("rank " + std::to_string(p.device()) + ": session ready");
                    p.jit = std::make_unique<ws5::Jit>(*p.session);
                    // A peer runs physical-slot work only (giant steps, the SSM scan and refresh): no lanes.
                    p.ops.reset(new Ops{*p.session, *p.jit, o.phys, o.corrections});
                    p.ops->phys = o.phys;
                    p.ops->cache_constants = o.cache_constants;
                    p.ops->cheb_split_min = o.cheb_split_min;
                    p.ops->sine_c = o.sine_c;
                    p.ops->boot_fit = o.boot_fit;
                    p.ops->self = &p;
                    p.ops->rank = p.device();
                    cudaDeviceProp pp;
                    cudaGetDeviceProperties(&pp, p.device());
                    return json{{"rank", p.device()}, {"gpu", pp.name}, {"keygen_ms", now_ms() - t},
                                {"memory_after_keygen", memory_status()}};
                }));
            }
            json peers = json::array();
            for (auto& f : made)
                peers.push_back(f.get());
            setup_log("all peer sessions ready");
            o.fleet = fleet.get();
            report["multi_gpu"] = {
                {"gpus", gpus},
                {"peers_ms", now_ms() - tf},
                {"peers", peers},
                {"peer_links", {{"can_access", links.can_access}, {"probe_bytes", links.probe_bytes},
                                {"gbps_from_0", links.gbps_from_0}, {"gbps_to_0", links.gbps_to_0},
                                {"ms", links_ms}}},
                {"matvec_split", primary_giants
                                     ? "each matvec's giant steps in contiguous ranges, one per device (rank r: giant "
                                       "steps [r n / G, (r + 1) n / G)); every device copies x from GPU 0, forms its "
                                       "own hoisted baby steps and its range's fused giant steps (its own just-in-time "
                                       "or pre-encoded diagonals), rotates its sum into place; GPU 0 copies the G - 1 "
                                       "sums back and adds"
                                     : "each matvec's giant steps in contiguous ranges over the G - 1 peers only (rank "
                                       "r >= 1: giant steps [(r - 1) n / (G - 1), r n / (G - 1))); every peer copies x "
                                       "from GPU 0, forms its own hoisted baby steps and its range's fused giant steps "
                                       "(diagonals it encoded ahead while idle, or now), rotates its sum into place; "
                                       "GPU 0 copies the sums back and adds"},
                {"primary_giants", primary_giants},
                {"state_split", "SSM state ciphertext k lives on rank k mod G: its scan update and its refresh run "
                                "there, in place; GPU 0 sends each Mamba scan's inputs (dt x, B, C, z) and adds the "
                                "ranks' y z sums"},
                {"peer_check", peer_check(o, *fleet)}};
            setup_log("peer check done");
        }

        const bool stack = mode == "stack";
        if (!stack && mode != "blocks")
            throw std::runtime_error("--mode is blocks or stack");
        if (decode_steps > 0 && (!stack || lanes > 1))
            throw std::runtime_error("--decode-steps runs one user's stack (--mode stack, no --lanes)");
        // A stack is one run over all fixtures; blocks are one run per fixture, each with its own setup and budget.
        std::vector<std::vector<size_t>> runs;
        if (stack)
        {
            runs.emplace_back();
            for (size_t i = 0; i < fixtures.size(); i++)
            {
                if (fixtures[i].type == "attention" && !fixtures[i].meta.value("decode", false))
                    throw std::runtime_error("the stack runs one token through its layers; attention joins it as a "
                                             "decode row against its key/value cache");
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
            const double tw = now_ms();
            double weight_bytes = 0;
            std::map<std::string, int> dtype_counts;
            for (size_t i : run)
            {
                fx.push_back(&fixtures[i]);
                blocks.push_back(make_block(batches[i], jit, o.phys, fleet.get(), split_baby ? gpus : 1));
                if (blocks.size() == 1 || blocks.size() % 7 == 0 || blocks.size() == run.size())
                    setup_log("blocks made: " + std::to_string(blocks.size()) + " of " + std::to_string(run.size()));
                for (Diagonals* d : blocks.back()->matrices())
                {
                    mats.push_back(d);
                    weight_bytes += static_cast<double>(jit.bytes(*d->local.dev));
                    dtype_counts[ws5::dtype_name(d->pack.dtype)]++;
                }
            }
            json rec;
            rec["weights"] = {{"device_gib", gib(weight_bytes)}, {"matrices", mats.size()}, {"upload_ms", now_ms() - tw},
                              {"matrices_by_dtype", dtype_counts}};
            if (!report.contains("jit_check"))
            {
                Ops::Physical scope(o);
                report["jit_check"] = jit_check(o, *mats.at(0));
                setup_log("jit check done");
            }
            if (fleet && !report["multi_gpu"].contains("shard_check"))
            {
                Ops::Physical scope(o);
                report["multi_gpu"]["shard_check"] = shard_check(o, *mats.at(0));
                report["multi_gpu"]["baby_bench"] = baby_bench(o, *mats.at(0));
                setup_log("shard check and baby bench done");
            }
            double te = now_ms();
            std::vector<std::vector<CT>> real;
            for (size_t i : run)
                real.push_back(lanes > 1 ? std::vector<CT>{o.s.encrypt(batch_input(batches[i], o.phys))}
                                         : encrypt_all(o, token_inputs(fixtures[i], o.slots)));
            session.synchronize();
            rec["input_encrypt_ms"] = now_ms() - te;
            setup_log("inputs encrypted; prime pass starting");

            // The prime pass runs the real token: another one would leave the refresh ranges calibrated on it a few
            // layers into a stack. It fills the constant caches, within the memory past --reserve-gb now.
            set_constant_budgets(o, const_gib, reserve_gib);
            size_t r0 = o.refreshes.size();
            double tp = now_ms();
            PassResult prime = run_pass(o, session, blocks, fx, real, stack);
            setup_log("prime pass done");
            rec["prime"] = {{"ms", now_ms() - tp}, {"total_ms", prime.total_ms},
                            {"note", "the real token, untimed: generates the Galois keys, records matvec depths and "
                                     "state levels"}};
            prime.outs.clear();

            // Every device pre-encodes the diagonals of its own giant steps, within its own memory, in parallel.
            json before = memory_status();
            const int ranks = o.fleet_size();
            std::vector<std::future<json>> peer_setups;
            {
                WaitAll<json> guard{peer_setups};
                for (int r = 1; r < ranks; r++)
                {
                    Peer& p = fleet->peer(r);
                    peer_setups.push_back(p.run([&p, r, ranks, mats, cache_gib, reserve_gib] {
                        const json m0 = memory_status();
                        json out = setup(*p.ops, r, ranks, mats, budget_for(cache_gib, reserve_gib));
                        out["memory_before"] = m0;
                        out["memory_after"] = memory_status();
                        return out;
                    }));
                }
                rec["setup"] = setup(o, 0, ranks, mats, budget_for(cache_gib, reserve_gib));
                rec["setup"]["memory_before"] = before;
                rec["setup"]["memory_after"] = memory_status();
                if (ranks > 1)
                {
                    rec["setup"]["peers"] = json::array();
                    for (auto& f : peer_setups)
                        rec["setup"]["peers"].push_back(f.get());
                }
            }
            rec["diagonal_footprint"] = footprint(o, mats);
            if (decode_steps > 0)
            {
                setup_log("decode starting");
                rec["decode"] = decode(o, session, blocks, fx, real.at(0), decode_dir, decode_steps, decode_refresh_every);
                rec["constants"] = constants_status(o, blocks);
                rec["memory_after_decode"] = memory_status();
                rec["blocks"] = json::array();
                for (const Fixture* f : fx)
                    rec["blocks"].push_back(f->name);
                report["runs"].push_back(rec);
                continue;
            }

            // The last online pass is the one recorded and decrypted; every pass's times are kept for their spread.
            PassResult online;
            rec["online_repeats"] = json::array();
            for (int rep = 0; rep < repeats; rep++)
            {
                const bool cold = rep == 0 && cold_first;
                if (cold)
                    forget_constants(o);
                const Counts c0 = o.n;
                online = run_pass(o, session, blocks, fx, real, stack);
                const Counts used = o.n.minus(c0);
                if (rep + 1 == repeats)
                    refresh_states(o, blocks, online);
                json times = json::array();
                for (const json& l : online.layers)
                {
                    json refresh_ms = l.contains("state_refresh") ? l["state_refresh"]["ms"] : json();
                    times.push_back({{"block_name", l["block_name"]}, {"eval_ms", l["eval_ms"]}, {"state_refresh_ms", refresh_ms}});
                }
                rec["online_repeats"].push_back({{"total_ms", online.total_ms}, {"encrypt_state_ms", online.encrypt_state_ms},
                                                 {"start_unix", online.start_unix}, {"end_unix", online.end_unix},
                                                 {"pool_peak_gib", gib(online.pool_peak)},
                                                 {"constants", !const_cache ? "encoded at use" : cold ? "cold" : "warm"},
                                                 {"constant_encodes", used.constant_encodes},
                                                 {"encodes_at_use", used.encodes},
                                                 {"cached_constant_muls", used.cached_constant_muls},
                                                 {"cached_constant_adds", used.cached_constant_adds},
                                                 {"layers", times}});
            }
            rec["online"] = {{"total_ms", online.total_ms}, {"encrypt_state_ms", online.encrypt_state_ms},
                             {"layers", online.layers}};
            rec["constants"] = constants_status(o, blocks);
            rec["memory"] = {{"pool_peak_in_use_gib", gib(online.pool_peak)},
                             {"weights_device_gib", gib(weight_bytes)},
                             {"jit_scratch_gib", gib(static_cast<double>(jit.scratch_bytes()))},
                             {"after_online", memory_status()},
                             {"note", "pool_peak_in_use: HEonGPU's device pool in use, sampled after every product and "
                                      "giant step of the last online pass (keys, carried states, ciphertexts, cached "
                                      "diagonals); the weights and the just-in-time buffers are outside the pool. The "
                                      "pool reserves half the free memory at keygen and grows on demand, so "
                                      "device_free_gib reflects its reservation, not its use"}};
            rec["refreshes_all_passes"] = o.refreshes.size() - r0;

            // decrypt_pass writes a pass's outputs, and the states its blocks were left with, under dir.
            auto decrypt_pass = [&](const PassResult& pass, const std::string& dir) {
                std::filesystem::create_directories(dir);
                for (size_t i = 0; i < blocks.size(); i++)
                {
                    std::string stem = dir + "/" + (stack ? "stack_" : "") + fx[i]->name;
                    const int d = fx[i]->meta.at("hidden_size");
                    if (lanes == 1)
                        write_f64(stem + ".output.f64", decrypt_tokens(o, pass.outs[i], d));
                    for (int u = 0; u < lanes && lanes > 1; u++)
                        write_f64(stem + ".lane" + std::to_string(u) + ".output.f64", decrypt_lane(o, pass.outs[i][0], u, d));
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
                PassResult pass = run_pass(o, session, blocks, fx, real, stack);
                refresh_states(o, blocks, pass);
                std::string dir = ddir + "/variant" + std::to_string(v);
                decrypt_pass(pass, dir);
                rec["correction_variants"].push_back(
                    {{"policy", policies[v].spec}, {"decrypted_dir", dir}, {"total_ms", pass.total_ms}, {"layers", pass.layers}});
            }
            o.corrections = policies[0];
            rec["blocks"] = json::array();
            for (const Fixture* f : fx)
                rec["blocks"].push_back(f->name);
            rec["lanes"] = lanes;
            report["runs"].push_back(rec);
            std::cerr << "[gpu] run " << fx[0]->name << (fx.size() > 1 ? "..." : "") << ": online " << online.total_ms
                      << " ms, pool peak " << gib(online.pool_peak) << " GiB" << std::endl;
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
