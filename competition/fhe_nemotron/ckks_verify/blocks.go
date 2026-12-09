package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// TensorRef locates a float64 tensor inline in the manifest or in the little-endian
// float64 weights file at OffsetBytes.
type TensorRef struct {
	Shape       []int     `json:"shape"`
	OffsetBytes int64     `json:"offset_bytes,omitempty"`
	Length      int       `json:"length"`
	Inline      []float64 `json:"inline,omitempty"`
}

// NormConfig is PolyRMSNorm: x * w * p(mean(x^2) + eps), p ~ rsqrt on [VMin, VMax].
type NormConfig struct {
	Deg        int       `json:"deg"`
	VMin       float64   `json:"v_min"`
	VMax       float64   `json:"v_max"`
	Eps        float64   `json:"eps"`
	ChebCoeffs []float64 `json:"cheb_coeffs"`
}

// GroupNormConfig is the Mamba-2 gated GroupPolyRMSNorm, one polynomial per group.
type GroupNormConfig struct {
	Deg        int         `json:"deg"`
	VMin       []float64   `json:"v_min"`
	VMax       []float64   `json:"v_max"`
	Eps        float64     `json:"eps"`
	ChebCoeffs [][]float64 `json:"cheb_coeffs"`
}

// ActPolyConfig is PolyReLU2 or PolySiLU on [-Bound, Bound].
type ActPolyConfig struct {
	Deg        int       `json:"deg"`
	Bound      float64   `json:"bound"`
	ChebCoeffs []float64 `json:"cheb_coeffs"`
}

// MambaDecayConfig is PolyMamba2Decay: per-head dt = Q_h(u), dA = P_h(u) on [UMin[h], UMax[h]], or static constants.
type MambaDecayConfig struct {
	Mode         string      `json:"mode"`
	Deg          int         `json:"deg"`
	UMin         []float64   `json:"u_min,omitempty"`
	UMax         []float64   `json:"u_max,omitempty"`
	DtChebCoeffs [][]float64 `json:"dt_cheb_coeffs,omitempty"`
	DAChebCoeffs [][]float64 `json:"dA_cheb_coeffs,omitempty"`
	StaticDt     []float64   `json:"static_dt,omitempty"`
	StaticDA     []float64   `json:"static_dA,omitempty"`
}

// AttnPolyConfig is FHEAttention: w = p(s - m_h) on [-B, 0], out = w * q_h(sum w) with q_h ~ 1/z.
type AttnPolyConfig struct {
	Mode          string      `json:"mode"`
	ShiftM        []float64   `json:"shift_m"`
	LogitRangeB   float64     `json:"logit_range_B"`
	ExpDeg        int         `json:"exp_deg"`
	ExpChebCoeffs []float64   `json:"exp_cheb_coeffs"`
	InvDeg        int         `json:"inv_deg"`
	InvSumMin     []float64   `json:"inv_sum_min"`
	InvSumMax     []float64   `json:"inv_sum_max"`
	InvChebCoeffs [][]float64 `json:"inv_cheb_coeffs"`
}

// BlockFixture is one exported block: dimensions, polynomial configs and named tensors
// (weights, input, carried state and the PyTorch expected output).
type BlockFixture struct {
	SchemaVersion int    `json:"schema_version"`
	BlockName     string `json:"block_name"`
	BlockType     string `json:"block_type"`
	LayerIndex    int    `json:"layer_index"`
	Preset        string `json:"preset"`
	WeightsFile   string `json:"weights_file,omitempty"`
	WeightsSHA256 string `json:"weights_sha256,omitempty"`

	HiddenSize int         `json:"hidden_size"`
	Norm       *NormConfig `json:"norm,omitempty"`

	IntermediateSize int            `json:"intermediate_size,omitempty"`
	ReLU2            *ActPolyConfig `json:"relu2,omitempty"`

	MambaNumHeads int               `json:"mamba_num_heads,omitempty"`
	MambaHeadDim  int               `json:"mamba_head_dim,omitempty"`
	NGroups       int               `json:"n_groups,omitempty"`
	SSMStateSize  int               `json:"ssm_state_size,omitempty"`
	ConvKernel    int               `json:"conv_kernel,omitempty"`
	ConvSiLU      *ActPolyConfig    `json:"conv_silu,omitempty"`
	GateSiLU      *ActPolyConfig    `json:"gate_silu,omitempty"`
	MambaDecay    *MambaDecayConfig `json:"mamba_decay,omitempty"`
	GroupNorm     *GroupNormConfig  `json:"group_norm,omitempty"`

	NumAttentionHeads int             `json:"num_attention_heads,omitempty"`
	NumKeyValueHeads  int             `json:"num_key_value_heads,omitempty"`
	HeadDim           int             `json:"head_dim,omitempty"`
	SeqLen            int             `json:"seq_len,omitempty"`
	AttentionScaling  float64         `json:"attention_scaling,omitempty"`
	Attn              *AttnPolyConfig `json:"attn,omitempty"`

	Tensors map[string]TensorRef `json:"tensors"`

	FixtureSHA256 string `json:"-"`
	rawBin        []byte
}

// BlockReceipt is what one encrypted block evaluation measured.
type BlockReceipt struct {
	BlockName            string       `json:"block_name"`
	BlockType            string       `json:"block_type"`
	LayerIndex           int          `json:"layer_index"`
	Mode                 string       `json:"mode"`
	Preset               string       `json:"preset"`
	Profile              string       `json:"profile"`
	RingDegree           int          `json:"ring_degree"`
	Slots                int          `json:"slots"`
	MaxLevel             int          `json:"max_level"`
	LevelsConsumed       int          `json:"levels_consumed"`
	Bootstraps           int          `json:"bootstraps"`
	GaloisKeys           int          `json:"galois_keys"`
	Workers              int          `json:"workers"`
	MaxAbsError          float64      `json:"max_abs_error"`
	RMSE                 float64      `json:"rmse"`
	RelativeL2Error      float64      `json:"relative_l2_error"`
	StateMaxAbsError     float64      `json:"state_max_abs_error,omitempty"`
	StateRMSE            float64      `json:"state_rmse,omitempty"`
	StateRelativeL2Error float64      `json:"state_relative_l2_error,omitempty"`
	NumCheckedValues     int          `json:"num_checked_values"`
	KeygenTimeS          float64      `json:"keygen_time_s"`
	EncryptTimeS         float64      `json:"encrypt_time_s"`
	EvalTimeS            float64      `json:"eval_time_s"`
	DecryptTimeS         float64      `json:"decrypt_time_s"`
	WallTimeS            float64      `json:"wall_time_s"`
	FixtureSHA256        string       `json:"fixture_sha256"`
	Tolerance            float64      `json:"tolerance"`
	Passed               bool         `json:"passed"`
	SecuritySpec         SecuritySpec `json:"security_spec"`

	Observed      []float64 `json:"-"`
	ObservedState []float64 `json:"-"`
}

// LoadBlockFixture reads a manifest and its weights file and digests both.
func LoadBlockFixture(path string) (*BlockFixture, error) {
	jsonBytes, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read fixture %s: %w", path, err)
	}
	var f BlockFixture
	if err := json.Unmarshal(jsonBytes, &f); err != nil {
		return nil, fmt.Errorf("parse fixture %s: %w", path, err)
	}
	h := sha256.New()
	h.Write(jsonBytes)
	if f.WeightsFile != "" {
		binPath := f.WeightsFile
		if !filepath.IsAbs(binPath) {
			binPath = filepath.Join(filepath.Dir(path), binPath)
		}
		binBytes, err := os.ReadFile(binPath)
		if err != nil {
			return nil, fmt.Errorf("read weights %s: %w", binPath, err)
		}
		sum := sha256.Sum256(binBytes)
		if got := hex.EncodeToString(sum[:]); f.WeightsSHA256 != "" && f.WeightsSHA256 != got {
			return nil, fmt.Errorf("weights sha256 mismatch: manifest %s != actual %s", f.WeightsSHA256, got)
		}
		f.rawBin = binBytes
		h.Write(binBytes)
	}
	f.FixtureSHA256 = hex.EncodeToString(h.Sum(nil))
	return &f, nil
}

// Tensor reads a named tensor and checks its length against its shape.
func (f *BlockFixture) Tensor(name string) ([]float64, error) {
	ref, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("fixture %s missing tensor %q", f.BlockName, name)
	}
	want := 1
	for _, d := range ref.Shape {
		want *= d
	}
	if ref.Length != want {
		return nil, fmt.Errorf("tensor %q length %d != product of shape %v", name, ref.Length, ref.Shape)
	}
	if len(ref.Inline) > 0 {
		if len(ref.Inline) != ref.Length {
			return nil, fmt.Errorf("tensor %q inline length %d != %d", name, len(ref.Inline), ref.Length)
		}
		return append([]float64(nil), ref.Inline...), nil
	}
	end := ref.OffsetBytes + int64(ref.Length)*8
	if ref.OffsetBytes < 0 || end > int64(len(f.rawBin)) {
		return nil, fmt.Errorf("tensor %q [%d, %d) exceeds weights file (%d bytes)", name, ref.OffsetBytes, end, len(f.rawBin))
	}
	out := make([]float64, ref.Length)
	raw := f.rawBin[ref.OffsetBytes:end]
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return out, nil
}

// tensors reads every named tensor; a name ending in "?" is optional and yields nil when absent.
func (f *BlockFixture) tensors(names ...string) (map[string][]float64, error) {
	out := make(map[string][]float64, len(names))
	for _, name := range names {
		optional := name[len(name)-1] == '?'
		if optional {
			name = name[:len(name)-1]
			if _, ok := f.Tensors[name]; !ok {
				continue
			}
		}
		t, err := f.Tensor(name)
		if err != nil {
			return nil, err
		}
		out[name] = t
	}
	return out, nil
}

// ComputeErrorMetrics returns (maxAbs, rmse, relL2) of observed against expected.
func ComputeErrorMetrics(observed, expected []float64) (maxAbs, rmse, relL2 float64, err error) {
	if len(observed) != len(expected) {
		return 0, 0, 0, fmt.Errorf("length mismatch: observed %d != expected %d", len(observed), len(expected))
	}
	if len(expected) == 0 {
		return 0, 0, 0, nil
	}
	var errSq, refSq float64
	for i := range expected {
		if math.IsNaN(observed[i]) || math.IsInf(observed[i], 0) {
			return 0, 0, 0, fmt.Errorf("non-finite observed value at index %d: %v", i, observed[i])
		}
		d := math.Abs(observed[i] - expected[i])
		maxAbs = math.Max(maxAbs, d)
		errSq += d * d
		refSq += expected[i] * expected[i]
	}
	rmse = math.Sqrt(errSq / float64(len(expected)))
	if refSq > 0 {
		relL2 = math.Sqrt(errSq / refSq)
	}
	return maxAbs, rmse, relL2, nil
}

type blockTimer struct {
	start                       time.Time
	keygen, encrypt, eval, decr float64
	mark                        time.Time
}

func newBlockTimer() *blockTimer {
	now := time.Now()
	return &blockTimer{start: now, mark: now}
}

func (t *blockTimer) lap() float64 {
	now := time.Now()
	d := now.Sub(t.mark).Seconds()
	t.mark = now
	return d
}

func buildReceipt(f *BlockFixture, ctx *CKKSContext, mode string, t *blockTimer, tol float64,
	observed, expected, obsState, expState []float64,
) (*BlockReceipt, error) {
	maxAbs, rmse, relL2, err := ComputeErrorMetrics(observed, expected)
	if err != nil {
		return nil, err
	}
	r := &BlockReceipt{
		BlockName:        f.BlockName,
		BlockType:        f.BlockType,
		LayerIndex:       f.LayerIndex,
		Mode:             mode,
		Preset:           f.Preset,
		Profile:          ctx.Spec.Profile,
		RingDegree:       ctx.Spec.RingDegree,
		Slots:            ctx.Slots,
		MaxLevel:         ctx.Params.MaxLevel(),
		LevelsConsumed:   ctx.LevelsConsumed(),
		GaloisKeys:       ctx.GaloisKeys,
		Workers:          ctx.Workers,
		MaxAbsError:      maxAbs,
		RMSE:             rmse,
		RelativeL2Error:  relL2,
		NumCheckedValues: len(expected) + len(expState),
		KeygenTimeS:      t.keygen,
		EncryptTimeS:     t.encrypt,
		EvalTimeS:        t.eval,
		DecryptTimeS:     t.decr,
		WallTimeS:        time.Since(t.start).Seconds(),
		FixtureSHA256:    f.FixtureSHA256,
		Tolerance:        tol,
		SecuritySpec:     ctx.Spec,
		Observed:         observed,
		ObservedState:    obsState,
	}
	r.Passed = maxAbs < tol
	if len(expState) > 0 {
		if r.StateMaxAbsError, r.StateRMSE, r.StateRelativeL2Error, err = ComputeErrorMetrics(obsState, expState); err != nil {
			return nil, err
		}
		r.Passed = r.Passed && r.StateMaxAbsError < tol
	}
	return r, nil
}

// HomomorphicPolyRMSNorm evaluates gain * x * p(sum(x^2)/d + eps) on x tiled with period tileSize.
func HomomorphicPolyRMSNorm(ctx *CKKSContext, x *rlwe.Ciphertext, gain []float64, d, tileSize int, cfg *NormConfig) (*rlwe.Ciphertext, error) {
	span := cfg.VMax - cfg.VMin
	if span <= 0 {
		return nil, fmt.Errorf("invalid PolyRMSNorm interval [%.6g, %.6g]", cfg.VMin, cfg.VMax)
	}
	// An exact power-of-two gain keeps x^2 well above the CKKS noise when the variance is tiny.
	amp := math.Exp2(math.Max(0, math.Floor(-math.Log2(cfg.VMax)/2.0)))
	ampX := x
	if amp > 1 {
		var err error
		if ampX, err = ctx.Eval.MulNew(x, int64(amp)); err != nil {
			return nil, fmt.Errorf("rms amplify: %w", err)
		}
	}
	sq, err := ctx.MulRelinRescale(ampX, ampX)
	if err != nil {
		return nil, fmt.Errorf("rms square: %w", err)
	}
	sumSq, err := ctx.SumWithinBlocks(sq, tileSize)
	if err != nil {
		return nil, fmt.Errorf("rms inner sum: %w", err)
	}
	t, err := ctx.MulScalarRescale(sumSq, 2.0/(span*amp*amp*float64(d)), ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("rms scale mean sq: %w", err)
	}
	if err := ctx.Eval.Add(t, (2.0*cfg.Eps-cfg.VMin-cfg.VMax)/span, t); err != nil {
		return nil, fmt.Errorf("rms offset: %w", err)
	}
	scaled := make([]float64, len(cfg.ChebCoeffs))
	for i, c := range cfg.ChebCoeffs {
		scaled[i] = c / amp
	}
	invRMS, err := EvalChebyshevNormalized(ctx, t, scaled)
	if err != nil {
		return nil, fmt.Errorf("rms chebyshev: %w", err)
	}
	weighted, err := ctx.MulPlainRescale(ampX, TileVector(gain, tileSize, ctx.Slots), ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("rms gain: %w", err)
	}
	return ctx.MulRelinRescale(weighted, invRMS)
}

// HomomorphicGroupPolyRMSNorm normalizes nGroups groups of groupSize channels, group g packed
// at [g*groupPad, g*groupPad+groupSize) and tiled with period len(packedGain).
func HomomorphicGroupPolyRMSNorm(ctx *CKKSContext, x *rlwe.Ciphertext, packedGain []float64, nGroups, groupSize, groupPad int, cfg *GroupNormConfig) (*rlwe.Ciphertext, error) {
	if len(cfg.VMin) != nGroups || len(cfg.VMax) != nGroups || len(cfg.ChebCoeffs) != nGroups {
		return nil, fmt.Errorf("group norm expects %d groups, got vmin=%d vmax=%d coeffs=%d", nGroups, len(cfg.VMin), len(cfg.VMax), len(cfg.ChebCoeffs))
	}
	period := len(packedGain)
	maxV := 0.0
	for _, v := range cfg.VMax {
		maxV = math.Max(maxV, v)
	}
	amp := math.Exp2(math.Max(0, math.Floor(-math.Log2(maxV)/2.0)))
	ampX := x
	if amp > 1 {
		var err error
		if ampX, err = ctx.Eval.MulNew(x, int64(amp)); err != nil {
			return nil, fmt.Errorf("group rms amplify: %w", err)
		}
	}
	sq, err := ctx.MulRelinRescale(ampX, ampX)
	if err != nil {
		return nil, fmt.Errorf("group rms square: %w", err)
	}
	sumHead, err := ctx.SumWithinBlocks(sq, groupPad)
	if err != nil {
		return nil, fmt.Errorf("group rms block sum: %w", err)
	}
	maskScale := make([]float64, ctx.Slots)
	offset := make([]float64, ctx.Slots)
	for base := 0; base < ctx.Slots; base += period {
		for g := 0; g < nGroups; g++ {
			span := cfg.VMax[g] - cfg.VMin[g]
			if span <= 0 {
				return nil, fmt.Errorf("invalid group %d norm interval [%.6g, %.6g]", g, cfg.VMin[g], cfg.VMax[g])
			}
			maskScale[base+g*groupPad] = 2.0 / (span * amp * amp * float64(groupSize))
			for j := 0; j < groupPad; j++ {
				offset[base+g*groupPad+j] = (2.0*cfg.Eps - cfg.VMin[g] - cfg.VMax[g]) / span
			}
		}
	}
	masked, err := ctx.MulPlainRescale(sumHead, maskScale, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("group rms mask+scale: %w", err)
	}
	t, err := ctx.ReplicateWithinBlock(masked, groupPad)
	if err != nil {
		return nil, fmt.Errorf("group rms replicate: %w", err)
	}
	if err := ctx.Eval.Add(t, offset, t); err != nil {
		return nil, fmt.Errorf("group rms add offset: %w", err)
	}
	polys := make([][]float64, nGroups)
	mapping := make(map[int][]int, nGroups)
	for g := 0; g < nGroups; g++ {
		polys[g] = make([]float64, len(cfg.ChebCoeffs[g]))
		for k, c := range cfg.ChebCoeffs[g] {
			polys[g][k] = c / amp
		}
		for base := 0; base < ctx.Slots; base += period {
			for j := 0; j < groupSize; j++ {
				mapping[g] = append(mapping[g], base+g*groupPad+j)
			}
		}
	}
	invRMS, err := EvalChebyshevVectorNormalized(ctx, t, polys, mapping)
	if err != nil {
		return nil, fmt.Errorf("group rms cheb vector: %w", err)
	}
	weighted, err := ctx.MulPlainRescale(ampX, TileVector(packedGain, period, ctx.Slots), ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("group rms gain: %w", err)
	}
	return ctx.MulRelinRescale(weighted, invRMS)
}

// VerifyMLPBlock runs x + down(PolyReLU2(up(PolyRMSNorm(x)))) on one encrypted token.
func VerifyMLPBlock(f *BlockFixture, profile ProfileName, tol float64, workers int) (*BlockReceipt, error) {
	tm := newBlockTimer()
	dModel, dInter := f.HiddenSize, f.IntermediateSize
	if dModel <= 0 || dInter <= 0 || f.Norm == nil || f.ReLU2 == nil {
		return nil, fmt.Errorf("invalid MLP fixture metadata")
	}
	pHid, pInter := NextPow2(dModel), NextPow2(dInter)
	slots := max(pHid, pInter)
	ts, err := f.tensors("input", "norm_weight", "up_proj", "down_proj", "up_bias?", "down_bias?", "expected_output")
	if err != nil {
		return nil, err
	}

	rots := CollectBlockSumRotations(nil, pHid, false)
	rots = CollectMatVecRotations(rots, pHid, pInter)
	rots = CollectMatVecRotations(rots, pInter, pHid)
	ctx, err := NewCKKSContext(profile, slots, rots, workers)
	if err != nil {
		return nil, err
	}
	tm.keygen = tm.lap()

	// PolyReLU2 runs on [-1, 1]: fold 1/bound into up_proj.
	invR := 1.0 / f.ReLU2.Bound
	upScaled := scaled(ts["up_proj"], invR)
	upBias := scaled(ts["up_bias"], invR)

	xCt, err := ctx.Encrypt(TileVector(ts["input"], pHid, slots))
	if err != nil {
		return nil, err
	}
	tm.encrypt = tm.lap()

	normed, err := HomomorphicPolyRMSNorm(ctx, xCt, ts["norm_weight"], dModel, pHid, f.Norm)
	if err != nil {
		return nil, fmt.Errorf("MLP PolyRMSNorm: %w", err)
	}
	babies, err := ctx.BabySteps(normed, pHid, pInter)
	if err != nil {
		return nil, err
	}
	upCt, err := ctx.MatVecBSGS(normed, babies, upScaled, dInter, dModel, pHid, pInter, upBias, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("MLP up_proj: %w", err)
	}
	actCt, err := EvalChebyshevNormalized(ctx, upCt, f.ReLU2.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("MLP PolyReLU2: %w", err)
	}
	if babies, err = ctx.BabySteps(actCt, pInter, pHid); err != nil {
		return nil, err
	}
	downCt, err := ctx.MatVecBSGS(actCt, babies, ts["down_proj"], dModel, dInter, pInter, pHid, ts["down_bias"], xCt.Scale)
	if err != nil {
		return nil, fmt.Errorf("MLP down_proj: %w", err)
	}
	outCt, err := ctx.AddAligned(downCt, xCt)
	if err != nil {
		return nil, fmt.Errorf("MLP residual: %w", err)
	}
	tm.eval = tm.lap()

	observed, err := ctx.Decrypt(outCt, dModel)
	if err != nil {
		return nil, err
	}
	tm.decr = tm.lap()
	return buildReceipt(f, ctx, "poly_relu2", tm, tol, observed, ts["expected_output"], nil, nil)
}

func scaled(v []float64, s float64) []float64 {
	if v == nil {
		return nil
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = x * s
	}
	return out
}

// VerifyMamba2Block runs one single-token recurrent step of the Mamba-2 block with an
// encrypted input, encrypted conv state and encrypted SSM state:
// PolyRMSNorm -> in_proj -> conv1d -> PolySiLU -> PolyMamba2Decay -> h = h*dA + dt*x*B ->
// y = h.C + D*x -> GroupPolyRMSNorm(y * PolySiLU(z)) -> out_proj + residual.
func VerifyMamba2Block(f *BlockFixture, profile ProfileName, tol float64, workers int) (*BlockReceipt, error) {
	tm := newBlockTimer()
	dModel, nHeads, headDim := f.HiddenSize, f.MambaNumHeads, f.MambaHeadDim
	nGroups, dState, convK := f.NGroups, f.SSMStateSize, f.ConvKernel
	if dModel <= 0 || nHeads <= 0 || headDim <= 0 || nGroups <= 0 || dState <= 0 || convK <= 0 || nHeads%nGroups != 0 {
		return nil, fmt.Errorf("invalid Mamba-2 fixture dimensions")
	}
	if f.Norm == nil || f.ConvSiLU == nil || f.GateSiLU == nil || f.MambaDecay == nil || f.GroupNorm == nil {
		return nil, fmt.Errorf("missing Mamba-2 polynomial configs")
	}
	decay := f.MambaDecay
	if decay.Mode != "poly_selective" && decay.Mode != "static" {
		return nil, fmt.Errorf("unknown Mamba decay mode %q", decay.Mode)
	}

	dInner := nHeads * headDim
	headsPerGroup := nHeads / nGroups
	groupSize := headsPerGroup * headDim
	convDim := dInner + 2*nGroups*dState
	pHid := NextPow2(dModel)
	groupPad := max(NextPow2(groupSize), NextPow2(dState))
	pInner := NextPow2(nGroups) * groupPad
	slots := max(pHid, pInner)
	innerSlot := func(h, p int) int { return (h/headsPerGroup)*groupPad + (h%headsPerGroup)*headDim + p }
	bcSlot := func(g, n int) int { return g*groupPad + n }

	ts, err := f.tensors("input", "norm_weight", "in_proj", "conv_weight", "conv_bias", "dt_bias", "D",
		"group_norm_weight", "out_proj", "conv_state", "ssm_state", "expected_output", "expected_ssm_state?")
	if err != nil {
		return nil, err
	}
	inProj, convWeight, convBias := ts["in_proj"], ts["conv_weight"], ts["conv_bias"]
	if len(inProj) != (dInner+convDim+nHeads)*dModel || len(convWeight) != convDim*convK ||
		len(ts["conv_state"]) != (convK-1)*convDim || len(ts["ssm_state"]) != dInner*dState {
		return nil, fmt.Errorf("Mamba-2 tensor sizes do not match the fixture dimensions")
	}

	rots := CollectBlockSumRotations(nil, pHid, false)
	rots = CollectMatVecRotations(rots, pHid, pInner)
	rots = CollectMatVecRotations(rots, pInner, pHid)
	rots = CollectBlockSumRotations(rots, groupPad, true)
	ctx, err := NewCKKSContext(profile, slots, rots, workers)
	if err != nil {
		return nil, err
	}
	tm.keygen = tm.lap()

	// in_proj rows are [z | x B C | dt]; repack each output into the group-aligned pInner layout.
	// z and the conv taps are scaled by 1/bound so PolySiLU runs on [-1, 1]; dt is mapped to [-1, 1].
	rowOf := func(r int) []float64 { return inProj[r*dModel : (r+1)*dModel] }
	pack := func(dst []float64, slot int, row []float64, s float64) {
		for c, w := range row {
			dst[slot*dModel+c] = w * s
		}
	}
	wZ := make([]float64, pInner*dModel)
	wX := make([]float64, pInner*dModel)
	wB := make([]float64, pInner*dModel)
	wC := make([]float64, pInner*dModel)
	wDt := make([]float64, pInner*dModel)
	dtOffset := make([]float64, pInner)
	invGate := 1.0 / f.GateSiLU.Bound
	for h := 0; h < nHeads; h++ {
		for p := 0; p < headDim; p++ {
			ch, s := h*headDim+p, innerSlot(h, p)
			pack(wZ, s, rowOf(ch), invGate)
			pack(wX, s, rowOf(dInner+ch), 1)
			if decay.Mode == "poly_selective" {
				span := decay.UMax[h] - decay.UMin[h]
				pack(wDt, s, rowOf(dInner+convDim+h), 2.0/span)
				dtOffset[s] = (2.0*ts["dt_bias"][h] - (decay.UMax[h] + decay.UMin[h])) / span
			}
		}
	}
	for g := 0; g < nGroups; g++ {
		for n := 0; n < dState; n++ {
			gn, s := g*dState+n, bcSlot(g, n)
			pack(wB, s, rowOf(2*dInner+gn), 1)
			pack(wC, s, rowOf(2*dInner+nGroups*dState+gn), 1)
		}
	}

	// convSlot[ch] is the pInner slot of conv channel ch within its x, B or C ciphertext.
	convPart := make([]int, convDim)
	convSlot := make([]int, convDim)
	for h := 0; h < nHeads; h++ {
		for p := 0; p < headDim; p++ {
			convPart[h*headDim+p], convSlot[h*headDim+p] = 0, innerSlot(h, p)
		}
	}
	for g := 0; g < nGroups; g++ {
		for n := 0; n < dState; n++ {
			convPart[dInner+g*dState+n], convSlot[dInner+g*dState+n] = 1, bcSlot(g, n)
			convPart[dInner+nGroups*dState+g*dState+n], convSlot[dInner+nGroups*dState+g*dState+n] = 2, bcSlot(g, n)
		}
	}
	invConv := 1.0 / f.ConvSiLU.Bound
	var convW [3][][]float64
	var convB [3][]float64
	var prevVals [3][][]float64
	for part := 0; part < 3; part++ {
		convB[part] = make([]float64, pInner)
		convW[part] = make([][]float64, convK)
		for k := range convW[part] {
			convW[part][k] = make([]float64, pInner)
		}
		prevVals[part] = make([][]float64, convK-1)
		for k := range prevVals[part] {
			prevVals[part][k] = make([]float64, pInner)
		}
	}
	for ch := 0; ch < convDim; ch++ {
		part, s := convPart[ch], convSlot[ch]
		convB[part][s] = convBias[ch] * invConv
		for k := 0; k < convK; k++ {
			convW[part][k][s] = convWeight[ch*convK+k] * invConv
		}
		for k := 0; k < convK-1; k++ {
			prevVals[part][k][s] = ts["conv_state"][k*convDim+ch]
		}
	}

	dPacked := make([]float64, pInner)
	gnWeight := make([]float64, pInner)
	wOut := make([]float64, dModel*pInner)
	for h := 0; h < nHeads; h++ {
		for p := 0; p < headDim; p++ {
			ch, s := h*headDim+p, innerSlot(h, p)
			dPacked[s] = ts["D"][h]
			gnWeight[s] = ts["group_norm_weight"][ch]
			for r := 0; r < dModel; r++ {
				wOut[r*pInner+s] = ts["out_proj"][r*dInner+ch]
			}
		}
	}

	xCt, err := ctx.Encrypt(TileVector(ts["input"], pHid, slots))
	if err != nil {
		return nil, err
	}
	var convPrev [3][]*rlwe.Ciphertext
	for part := 0; part < 3; part++ {
		convPrev[part] = make([]*rlwe.Ciphertext, convK-1)
		for k := 0; k < convK-1; k++ {
			if convPrev[part][k], err = ctx.Encrypt(TileVector(prevVals[part][k], pInner, slots)); err != nil {
				return nil, err
			}
		}
	}
	ssmPrev := make([]*rlwe.Ciphertext, dState)
	for n := 0; n < dState; n++ {
		sv := make([]float64, pInner)
		for h := 0; h < nHeads; h++ {
			for p := 0; p < headDim; p++ {
				sv[innerSlot(h, p)] = ts["ssm_state"][(h*headDim+p)*dState+n]
			}
		}
		if ssmPrev[n], err = ctx.Encrypt(TileVector(sv, pInner, slots)); err != nil {
			return nil, err
		}
	}
	tm.encrypt = tm.lap()

	normed, err := HomomorphicPolyRMSNorm(ctx, xCt, ts["norm_weight"], dModel, pHid, f.Norm)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolyRMSNorm: %w", err)
	}
	babies, err := ctx.BabySteps(normed, pHid, pInner)
	if err != nil {
		return nil, err
	}
	project := func(w, bias []float64) (*rlwe.Ciphertext, error) {
		return ctx.MatVecBSGS(normed, babies, w, pInner, dModel, pHid, pInner, bias, ctx.Params.DefaultScale())
	}
	zNorm, err := project(wZ, nil)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 W_z: %w", err)
	}
	var raw [3]*rlwe.Ciphertext
	for part, w := range [3][]float64{wX, wB, wC} {
		if raw[part], err = project(w, nil); err != nil {
			return nil, fmt.Errorf("Mamba2 in_proj part %d: %w", part, err)
		}
	}

	// Depthwise conv over [prev_0 .. prev_{K-2}, current], tap K-1 on the current token.
	var act [3]*rlwe.Ciphertext
	for part := 0; part < 3; part++ {
		acc, err := ctx.MulPlainRescale(raw[part], TileVector(convW[part][convK-1], pInner, slots), ctx.Params.DefaultScale())
		if err != nil {
			return nil, err
		}
		for k := 0; k < convK-1; k++ {
			prev := convPrev[part][k].CopyNew()
			ctx.Eval.DropLevel(prev, prev.Level()-raw[part].Level())
			term, err := ctx.MulPlainRescale(prev, TileVector(convW[part][k], pInner, slots), ctx.Params.DefaultScale())
			if err != nil {
				return nil, err
			}
			if acc, err = ctx.AddAligned(acc, term); err != nil {
				return nil, err
			}
		}
		if err := ctx.Eval.Add(acc, TileVector(convB[part], pInner, slots), acc); err != nil {
			return nil, err
		}
		if act[part], err = EvalChebyshevNormalized(ctx, acc, f.ConvSiLU.ChebCoeffs); err != nil {
			return nil, fmt.Errorf("Mamba2 conv PolySiLU part %d: %w", part, err)
		}
	}
	xAct, bAct, cAct := act[0], act[1], act[2]
	zGate, err := EvalChebyshevNormalized(ctx, zNorm, f.GateSiLU.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 gate PolySiLU: %w", err)
	}

	var dtX, dACt *rlwe.Ciphertext
	var dAStatic []float64
	if decay.Mode == "poly_selective" {
		uNorm, err := project(wDt, dtOffset)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 W_dt: %w", err)
		}
		headMap := make(map[int][]int, nHeads)
		for h := 0; h < nHeads; h++ {
			for base := 0; base < slots; base += pInner {
				for p := 0; p < headDim; p++ {
					headMap[h] = append(headMap[h], base+innerSlot(h, p))
				}
			}
		}
		dtCt, dA, err := EvalChebyshevVectorPairNormalized(ctx, uNorm, decay.DtChebCoeffs, decay.DAChebCoeffs, headMap)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 PolyMamba2Decay: %w", err)
		}
		dACt = dA
		if dtX, err = ctx.MulRelinRescale(dtCt, xAct); err != nil {
			return nil, fmt.Errorf("Mamba2 dt*x: %w", err)
		}
	} else {
		if len(decay.StaticDt) != nHeads || len(decay.StaticDA) != nHeads {
			return nil, fmt.Errorf("static decay requires %d heads", nHeads)
		}
		dtP := make([]float64, pInner)
		dAP := make([]float64, pInner)
		for h := 0; h < nHeads; h++ {
			for p := 0; p < headDim; p++ {
				dtP[innerSlot(h, p)] = decay.StaticDt[h]
				dAP[innerSlot(h, p)] = decay.StaticDA[h]
			}
		}
		dAStatic = TileVector(dAP, pInner, slots)
		if dtX, err = ctx.MulPlainRescale(xAct, TileVector(dtP, pInner, slots), ctx.Params.DefaultScale()); err != nil {
			return nil, fmt.Errorf("Mamba2 dt*x: %w", err)
		}
	}

	// B[g, n] and C[g, n] sit at slot g*groupPad + n. Rotating left by n (one key, n steps)
	// brings them to the group head, where a mask and a replication spread them over the group.
	shifted := [2][]*rlwe.Ciphertext{make([]*rlwe.Ciphertext, dState), make([]*rlwe.Ciphertext, dState)}
	for i, src := range []*rlwe.Ciphertext{bAct, cAct} {
		shifted[i][0] = src
		for n := 1; n < dState; n++ {
			if shifted[i][n], err = ctx.RotateLeft(shifted[i][n-1], 1); err != nil {
				return nil, err
			}
		}
	}
	headMask := make([]float64, slots)
	for base := 0; base < slots; base += pInner {
		for g := 0; g < nGroups; g++ {
			headMask[base+g*groupPad] = 1
		}
	}
	ssmNew := make([]*rlwe.Ciphertext, dState)
	contrib := make([]*rlwe.Ciphertext, dState)
	err = ctx.ParallelFor(dState, func(n int, w *CKKSContext) error {
		var rep [2]*rlwe.Ciphertext
		for i := range rep {
			masked, err := w.MulPlainRescale(shifted[i][n], headMask, w.Params.DefaultScale())
			if err != nil {
				return err
			}
			if rep[i], err = w.ReplicateWithinBlock(masked, groupPad); err != nil {
				return err
			}
		}
		dBx, err := w.MulRelinRescale(dtX, rep[0])
		if err != nil {
			return fmt.Errorf("dt*x*B[%d]: %w", n, err)
		}
		var decayed *rlwe.Ciphertext
		if decay.Mode == "poly_selective" {
			decayed, err = w.MulRelinRescale(ssmPrev[n], dACt)
		} else {
			prev := ssmPrev[n].CopyNew()
			w.Eval.DropLevel(prev, prev.Level()-(dBx.Level()+1))
			decayed, err = w.MulPlainRescale(prev, dAStatic, dBx.Scale)
		}
		if err != nil {
			return fmt.Errorf("state*dA[%d]: %w", n, err)
		}
		if ssmNew[n], err = w.AddAligned(decayed, dBx); err != nil {
			return fmt.Errorf("state[%d]: %w", n, err)
		}
		if contrib[n], err = w.MulRelinRescale(ssmNew[n], rep[1]); err != nil {
			return fmt.Errorf("state*C[%d]: %w", n, err)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("Mamba2 recurrence: %w", err)
	}
	yAcc, err := ctx.MulPlainRescale(xAct, TileVector(dPacked, pInner, slots), ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("Mamba2 D*x: %w", err)
	}
	for n := 0; n < dState; n++ {
		if yAcc, err = ctx.AddAligned(yAcc, contrib[n]); err != nil {
			return nil, fmt.Errorf("Mamba2 y[%d]: %w", n, err)
		}
	}

	// norm_before_gate=False: normalize y * PolySiLU(z).
	gCt, err := ctx.MulRelinRescale(yAcc, zGate)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 gate: %w", err)
	}
	normedG, err := HomomorphicGroupPolyRMSNorm(ctx, gCt, gnWeight, nGroups, groupSize, groupPad, f.GroupNorm)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 GroupPolyRMSNorm: %w", err)
	}
	if babies, err = ctx.BabySteps(normedG, pInner, pHid); err != nil {
		return nil, err
	}
	branch, err := ctx.MatVecBSGS(normedG, babies, wOut, dModel, pInner, pInner, pHid, nil, xCt.Scale)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 out_proj: %w", err)
	}
	outCt, err := ctx.AddAligned(branch, xCt)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 residual: %w", err)
	}
	tm.eval = tm.lap()

	observed, err := ctx.Decrypt(outCt, dModel)
	if err != nil {
		return nil, err
	}
	var obsState []float64
	if ts["expected_ssm_state"] != nil {
		obsState = make([]float64, dInner*dState)
		for n := 0; n < dState; n++ {
			dec, err := ctx.Decrypt(ssmNew[n], pInner)
			if err != nil {
				return nil, err
			}
			for h := 0; h < nHeads; h++ {
				for p := 0; p < headDim; p++ {
					obsState[(h*headDim+p)*dState+n] = dec[innerSlot(h, p)]
				}
			}
		}
	}
	tm.decr = tm.lap()
	return buildReceipt(f, ctx, decay.Mode, tm, tol, observed, ts["expected_output"], obsState, ts["expected_ssm_state"])
}

// VerifyAttentionBlock runs causal NoPE polynomial attention over SeqLen encrypted tokens:
// PolyRMSNorm -> Q/K/V -> s = scaling * q.k -> w = p(s - m) -> out = (sum w V) * q(sum w) -> o_proj + residual.
func VerifyAttentionBlock(f *BlockFixture, profile ProfileName, tol float64, workers int) (*BlockReceipt, error) {
	tm := newBlockTimer()
	dModel, nHeads, nKV, headDim, seqLen := f.HiddenSize, f.NumAttentionHeads, f.NumKeyValueHeads, f.HeadDim, f.SeqLen
	if dModel <= 0 || nHeads <= 0 || nKV <= 0 || headDim <= 0 || seqLen <= 0 || nHeads%nKV != 0 {
		return nil, fmt.Errorf("invalid Attention fixture dimensions")
	}
	if f.Norm == nil || f.Attn == nil || f.AttentionScaling <= 0 {
		return nil, fmt.Errorf("attention fixture needs norm, attn and attention_scaling")
	}
	cfg := f.Attn
	if len(cfg.ShiftM) != nHeads || len(cfg.InvSumMin) != nHeads || len(cfg.InvSumMax) != nHeads || len(cfg.InvChebCoeffs) != nHeads {
		return nil, fmt.Errorf("attention config needs %d per-head entries", nHeads)
	}
	kvRepeat := nHeads / nKV
	pHid := NextPow2(dModel)
	dPad := NextPow2(headDim)
	pAttn := NextPow2(nHeads) * dPad
	slots := max(pHid, pAttn)

	ts, err := f.tensors("input", "norm_weight", "q_proj", "k_proj", "v_proj", "o_proj", "expected_output")
	if err != nil {
		return nil, err
	}

	rots := CollectBlockSumRotations(nil, pHid, false)
	rots = CollectMatVecRotations(rots, pHid, pAttn)
	rots = CollectMatVecRotations(rots, pAttn, pHid)
	rots = CollectBlockSumRotations(rots, dPad, true)
	ctx, err := NewCKKSContext(profile, slots, rots, workers)
	if err != nil {
		return nil, err
	}
	tm.keygen = tm.lap()

	wQ := make([]float64, pAttn*dModel)
	wK := make([]float64, pAttn*dModel)
	wV := make([]float64, pAttn*dModel)
	wO := make([]float64, dModel*pAttn)
	nQ := nHeads * headDim
	for h := 0; h < nHeads; h++ {
		kvH := h / kvRepeat
		for d := 0; d < headDim; d++ {
			s := h*dPad + d
			for c := 0; c < dModel; c++ {
				wQ[s*dModel+c] = ts["q_proj"][(h*headDim+d)*dModel+c] * f.AttentionScaling
				wK[s*dModel+c] = ts["k_proj"][(kvH*headDim+d)*dModel+c]
				wV[s*dModel+c] = ts["v_proj"][(kvH*headDim+d)*dModel+c]
			}
			for r := 0; r < dModel; r++ {
				wO[r*pAttn+s] = ts["o_proj"][r*nQ+h*headDim+d]
			}
		}
	}

	// Score s - m_h is mapped from [-B, 0] to [-1, 1] at each head's first slot, then spread over the head.
	B := cfg.LogitRangeB
	scoreScale := make([]float64, slots)
	scoreOffset := make([]float64, slots)
	invScale := make([]float64, slots)
	invOffset := make([]float64, slots)
	headSlots := make(map[int][]int, nHeads)
	for base := 0; base < slots; base += pAttn {
		for h := 0; h < nHeads; h++ {
			zSpan := cfg.InvSumMax[h] - cfg.InvSumMin[h]
			if zSpan <= 0 {
				return nil, fmt.Errorf("invalid inv_sum interval for head %d", h)
			}
			scoreScale[base+h*dPad] = 2.0 / B
			for d := 0; d < dPad; d++ {
				i := base + h*dPad + d
				scoreOffset[i] = (B - 2.0*cfg.ShiftM[h]) / B
				invScale[i] = 2.0 / zSpan
				invOffset[i] = -(cfg.InvSumMax[h] + cfg.InvSumMin[h]) / zSpan
				if d < headDim {
					headSlots[h] = append(headSlots[h], i)
				}
			}
		}
	}

	xCts := make([]*rlwe.Ciphertext, seqLen)
	for i := range xCts {
		if xCts[i], err = ctx.Encrypt(TileVector(ts["input"][i*dModel:(i+1)*dModel], pHid, slots)); err != nil {
			return nil, err
		}
	}
	tm.encrypt = tm.lap()

	qCts := make([]*rlwe.Ciphertext, seqLen)
	kCts := make([]*rlwe.Ciphertext, seqLen)
	vCts := make([]*rlwe.Ciphertext, seqLen)
	for i := 0; i < seqLen; i++ {
		normed, err := HomomorphicPolyRMSNorm(ctx, xCts[i], ts["norm_weight"], dModel, pHid, f.Norm)
		if err != nil {
			return nil, fmt.Errorf("Attn token %d PolyRMSNorm: %w", i, err)
		}
		babies, err := ctx.BabySteps(normed, pHid, pAttn)
		if err != nil {
			return nil, err
		}
		for _, p := range []struct {
			w   []float64
			dst []*rlwe.Ciphertext
		}{{wQ, qCts}, {wK, kCts}, {wV, vCts}} {
			if p.dst[i], err = ctx.MatVecBSGS(normed, babies, p.w, pAttn, dModel, pHid, pAttn, nil, ctx.Params.DefaultScale()); err != nil {
				return nil, fmt.Errorf("Attn token %d projection: %w", i, err)
			}
		}
	}

	type pair struct{ i, j int }
	var pairs []pair
	for i := 0; i < seqLen; i++ {
		for j := 0; j <= i; j++ {
			pairs = append(pairs, pair{i, j})
		}
	}
	weights := make([]*rlwe.Ciphertext, len(pairs))
	weighted := make([]*rlwe.Ciphertext, len(pairs))
	err = ctx.ParallelFor(len(pairs), func(k int, w *CKKSContext) error {
		i, j := pairs[k].i, pairs[k].j
		prod, err := w.MulRelinRescale(qCts[i], kCts[j])
		if err != nil {
			return fmt.Errorf("Q[%d]*K[%d]: %w", i, j, err)
		}
		headSum, err := w.SumWithinBlocks(prod, dPad)
		if err != nil {
			return err
		}
		masked, err := w.MulPlainRescale(headSum, scoreScale, w.Params.DefaultScale())
		if err != nil {
			return err
		}
		t, err := w.ReplicateWithinBlock(masked, dPad)
		if err != nil {
			return err
		}
		if err := w.Eval.Add(t, scoreOffset, t); err != nil {
			return err
		}
		if weights[k], err = EvalChebyshevNormalized(w, t, cfg.ExpChebCoeffs); err != nil {
			return fmt.Errorf("score poly (%d,%d): %w", i, j, err)
		}
		if weighted[k], err = w.MulRelinRescale(weights[k], vCts[j]); err != nil {
			return fmt.Errorf("w*V (%d,%d): %w", i, j, err)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("Attn scores: %w", err)
	}

	outCts := make([]*rlwe.Ciphertext, seqLen)
	k := 0
	for i := 0; i < seqLen; i++ {
		z, num := weights[k], weighted[k]
		for j := 1; j <= i; j++ {
			if z, err = ctx.AddAligned(z, weights[k+j]); err != nil {
				return nil, err
			}
			if num, err = ctx.AddAligned(num, weighted[k+j]); err != nil {
				return nil, err
			}
		}
		k += i + 1
		tZ, err := ctx.MulPlainRescale(z, invScale, ctx.Params.DefaultScale())
		if err != nil {
			return nil, fmt.Errorf("Attn inv_sum scale(%d): %w", i, err)
		}
		if err := ctx.Eval.Add(tZ, invOffset, tZ); err != nil {
			return nil, err
		}
		invZ, err := EvalChebyshevVectorNormalized(ctx, tZ, cfg.InvChebCoeffs, headSlots)
		if err != nil {
			return nil, fmt.Errorf("Attn PolyInvSum(%d): %w", i, err)
		}
		ctxOut, err := ctx.MulRelinRescale(num, invZ)
		if err != nil {
			return nil, fmt.Errorf("Attn num*invZ(%d): %w", i, err)
		}
		babies, err := ctx.BabySteps(ctxOut, pAttn, pHid)
		if err != nil {
			return nil, err
		}
		branch, err := ctx.MatVecBSGS(ctxOut, babies, wO, dModel, pAttn, pAttn, pHid, nil, xCts[i].Scale)
		if err != nil {
			return nil, fmt.Errorf("Attn o_proj(%d): %w", i, err)
		}
		if outCts[i], err = ctx.AddAligned(branch, xCts[i]); err != nil {
			return nil, fmt.Errorf("Attn residual(%d): %w", i, err)
		}
	}
	tm.eval = tm.lap()

	observed := make([]float64, seqLen*dModel)
	for i := 0; i < seqLen; i++ {
		dec, err := ctx.Decrypt(outCts[i], dModel)
		if err != nil {
			return nil, err
		}
		copy(observed[i*dModel:], dec)
	}
	tm.decr = tm.lap()
	return buildReceipt(f, ctx, cfg.Mode, tm, tol, observed, ts["expected_output"], nil, nil)
}

// VerifyFixture dispatches a fixture to its block verifier.
func VerifyFixture(f *BlockFixture, profile ProfileName, tol float64, workers int) (*BlockReceipt, error) {
	switch f.BlockType {
	case "mlp":
		return VerifyMLPBlock(f, profile, tol, workers)
	case "mamba":
		return VerifyMamba2Block(f, profile, tol, workers)
	case "attention":
		return VerifyAttentionBlock(f, profile, tol, workers)
	default:
		return nil, fmt.Errorf("unsupported block_type %q (expected mlp, mamba or attention)", f.BlockType)
	}
}
