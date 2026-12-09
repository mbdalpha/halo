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
	"runtime"
	"sync"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// TensorRef locates a float64 tensor either inline in JSON or inside a companion
// little-endian float64 binary file (weights_file) at byte offset OffsetBytes.
type TensorRef struct {
	Shape       []int     `json:"shape"`
	OffsetBytes int64     `json:"offset_bytes,omitempty"`
	Length      int       `json:"length"`
	Inline      []float64 `json:"inline,omitempty"`
}

// NormConfig matches Section 4.1 of fhe_nemotron_master_spec.md for PolyRMSNorm.
type NormConfig struct {
	Deg        int       `json:"deg"`
	VMin       float64   `json:"v_min"`
	VMax       float64   `json:"v_max"`
	Eps        float64   `json:"eps"`
	ChebCoeffs []float64 `json:"cheb_coeffs"`
}

// GroupNormConfig matches Section 4.1 for Mamba-2 GroupPolyRMSNorm (G groups).
type GroupNormConfig struct {
	Deg        int         `json:"deg"`
	VMin       []float64   `json:"v_min"`
	VMax       []float64   `json:"v_max"`
	Eps        float64     `json:"eps"`
	ChebCoeffs [][]float64 `json:"cheb_coeffs"`
}

// ActPolyConfig matches Section 4.1 for PolyReLU2 and PolySiLU on [-Bound, Bound].
type ActPolyConfig struct {
	Deg        int       `json:"deg"`
	Bound      float64   `json:"bound"`
	ChebCoeffs []float64 `json:"cheb_coeffs"`
}

// MambaDecayConfig matches Section 4.1 for PolyMamba2Decay (poly_selective or static).
type MambaDecayConfig struct {
	Mode         string      `json:"mode"` // "poly_selective" or "static"
	Deg          int         `json:"deg"`
	UMin         []float64   `json:"u_min,omitempty"`
	UMax         []float64   `json:"u_max,omitempty"`
	DtChebCoeffs [][]float64 `json:"dt_cheb_coeffs,omitempty"`
	DAChebCoeffs [][]float64 `json:"dA_cheb_coeffs,omitempty"`
	StaticDt     []float64   `json:"static_dt,omitempty"`
	StaticDA     []float64   `json:"static_dA,omitempty"`
}

// AttnPolyConfig matches Section 4.1 for NoPE PolyAttention (bounded_poly_exp or power_relu2).
type AttnPolyConfig struct {
	Mode           string      `json:"mode"` // "bounded_poly_exp" or "power_relu2"
	ShiftM         []float64   `json:"shift_m"`
	ScoreShiftSign float64     `json:"score_shift_sign,omitempty"` // default -1 (s - m) for bounded_poly_exp, +1 (s + c) if set
	LogitRangeB    float64     `json:"logit_range_B"`
	ScoreLo        *float64    `json:"score_lo,omitempty"` // default -B
	ScoreHi        *float64    `json:"score_hi,omitempty"` // default 0 for bounded_poly_exp, +B for power_relu2
	ExpDeg         int         `json:"exp_deg"`
	ExpChebCoeffs  []float64   `json:"exp_cheb_coeffs"`
	InvDeg         int         `json:"inv_deg"`
	InvSumMin      []float64   `json:"inv_sum_min"`
	InvSumMax      []float64   `json:"inv_sum_max"`
	InvChebCoeffs  [][]float64 `json:"inv_cheb_coeffs"`
}

// BlockFixture is the self-contained JSON manifest for one verifiable block
// (MLP, Mamba-2, or NoPE Attention).
type BlockFixture struct {
	SchemaVersion int    `json:"schema_version"`
	BlockName     string `json:"block_name"`
	BlockType     string `json:"block_type"` // "mlp", "mamba", "attention"
	LayerIndex    int    `json:"layer_index"`
	Preset        string `json:"preset"`
	WeightsFile   string `json:"weights_file,omitempty"`
	WeightsSHA256 string `json:"weights_sha256,omitempty"`

	// Common dimensions
	HiddenSize int `json:"hidden_size"`

	// MLP dimensions & config
	IntermediateSize int            `json:"intermediate_size,omitempty"`
	Norm             *NormConfig    `json:"norm,omitempty"`
	ReLU2            *ActPolyConfig `json:"relu2,omitempty"`

	// Mamba-2 dimensions & config
	MambaNumHeads int               `json:"mamba_num_heads,omitempty"`
	MambaHeadDim  int               `json:"mamba_head_dim,omitempty"`
	NGroups       int               `json:"n_groups,omitempty"`
	SSMStateSize  int               `json:"ssm_state_size,omitempty"`
	ConvKernel    int               `json:"conv_kernel,omitempty"`
	ConvSiLU      *ActPolyConfig    `json:"conv_silu,omitempty"`
	GateSiLU      *ActPolyConfig    `json:"gate_silu,omitempty"`
	MambaDecay    *MambaDecayConfig `json:"mamba_decay,omitempty"`
	GroupNorm     *GroupNormConfig  `json:"group_norm,omitempty"`

	// Attention dimensions & config
	NumAttentionHeads int             `json:"num_attention_heads,omitempty"`
	NumKeyValueHeads  int             `json:"num_key_value_heads,omitempty"`
	HeadDim           int             `json:"head_dim,omitempty"`
	SeqLen            int             `json:"seq_len,omitempty"`
	Attn              *AttnPolyConfig `json:"attn,omitempty"`

	// Named tensors (weights, inputs, carried states, expected PyTorch references)
	Tensors map[string]TensorRef `json:"tensors"`

	// Computed on load (never trusted solely from JSON)
	FixtureSHA256 string `json:"-"`
	baseDir       string `json:"-"`
	rawBin        []byte `json:"-"`
}

// BlockReceipt is the structured verification receipt emitted by ckks_verify.
type BlockReceipt struct {
	BlockName        string       `json:"block_name"`
	BlockType        string       `json:"block_type"`
	LayerIndex       int          `json:"layer_index"`
	Mode             string       `json:"mode"`
	Preset           string       `json:"preset"`
	Profile          string       `json:"profile"`
	SecurityBits     int          `json:"security_bits"`
	RingDegree       int          `json:"ring_degree"`
	Slots            int          `json:"slots"`
	LogQP            float64      `json:"log_qp"`
	Max128BitLogQP   float64      `json:"max_128bit_log_qp"`
	LevelsConsumed   int          `json:"levels_consumed"`
	Refreshes        int          `json:"refreshes"`
	MaxAbsError      float64      `json:"max_abs_error"`
	RMSE             float64      `json:"rmse"`
	RelativeL2Error  float64      `json:"relative_l2_error"`
	StateMaxAbsError float64      `json:"state_max_abs_error,omitempty"`
	StateRMSE        float64      `json:"state_rmse,omitempty"`
	NumCheckedValues int          `json:"num_checked_values"`
	WallTimeS        float64      `json:"wall_time_s"`
	KeygenTimeS      float64      `json:"keygen_time_s"`
	EvalTimeS        float64      `json:"eval_time_s"`
	FixtureSHA256    string       `json:"fixture_sha256"`
	Passed           bool         `json:"passed"`
	Tolerance        float64      `json:"tolerance"`
	SecuritySpec     SecuritySpec `json:"security_spec"`
}

// LoadBlockFixture reads a JSON fixture manifest (and optional companion .bin weights)
// and computes a deterministic combined SHA-256 digest over manifest + binary weights.
func LoadBlockFixture(path string) (*BlockFixture, error) {
	jsonBytes, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read fixture %s: %w", path, err)
	}
	var f BlockFixture
	if err := json.Unmarshal(jsonBytes, &f); err != nil {
		return nil, fmt.Errorf("parse fixture %s: %w", path, err)
	}
	f.baseDir = filepath.Dir(path)

	h := sha256.New()
	h.Write(jsonBytes)

	if f.WeightsFile != "" {
		binPath := f.WeightsFile
		if !filepath.IsAbs(binPath) {
			binPath = filepath.Join(f.baseDir, binPath)
		}
		binBytes, err := os.ReadFile(binPath)
		if err != nil {
			return nil, fmt.Errorf("read weights %s: %w", binPath, err)
		}
		binSum := sha256.Sum256(binBytes)
		binHex := hex.EncodeToString(binSum[:])
		if f.WeightsSHA256 != "" && f.WeightsSHA256 != binHex {
			return nil, fmt.Errorf("weights sha256 mismatch: manifest %s != actual %s", f.WeightsSHA256, binHex)
		}
		f.rawBin = binBytes
		h.Write(binBytes)
	}
	f.FixtureSHA256 = hex.EncodeToString(h.Sum(nil))
	return &f, nil
}

// Tensor reads a named float64 tensor from either inline JSON or the binary blob.
func (f *BlockFixture) Tensor(name string) ([]float64, error) {
	ref, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("fixture %s missing required tensor %q", f.BlockName, name)
	}
	if len(ref.Inline) > 0 {
		out := make([]float64, len(ref.Inline))
		copy(out, ref.Inline)
		return out, nil
	}
	if ref.Length == 0 {
		return nil, nil
	}
	byteLen := int64(ref.Length) * 8
	if ref.OffsetBytes < 0 || ref.OffsetBytes+byteLen > int64(len(f.rawBin)) {
		return nil, fmt.Errorf("tensor %q offset=%d len=%d exceeds weights file (%d bytes)", name, ref.OffsetBytes, byteLen, len(f.rawBin))
	}
	out := make([]float64, ref.Length)
	slice := f.rawBin[ref.OffsetBytes : ref.OffsetBytes+byteLen]
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(slice[i*8 : (i+1)*8]))
	}
	return out, nil
}

// OptionalTensor returns nil, nil if the named tensor is absent.
func (f *BlockFixture) OptionalTensor(name string) ([]float64, error) {
	if _, ok := f.Tensors[name]; !ok {
		return nil, nil
	}
	return f.Tensor(name)
}

// ComputeErrorMetrics returns (maxAbs, rmse, relL2) between observed and expected vectors.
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
			return math.NaN(), math.NaN(), math.NaN(), fmt.Errorf("non-finite observed value at index %d: %v", i, observed[i])
		}
		d := math.Abs(observed[i] - expected[i])
		if d > maxAbs {
			maxAbs = d
		}
		errSq += d * d
		refSq += expected[i] * expected[i]
	}
	rmse = math.Sqrt(errSq / float64(len(expected)))
	if refSq > 0 {
		relL2 = math.Sqrt(errSq / refSq)
	}
	return maxAbs, rmse, relL2, nil
}

// -----------------------------------------------------------------------------
// Homomorphic Normalization Primitives
// -----------------------------------------------------------------------------

// HomomorphicPolyRMSNorm evaluates w * x * inv_rms_poly(mean(x^2) + eps)
// on a ciphertext x storing d channels in periodic tiles of tileSize across ctx.Slots.
func HomomorphicPolyRMSNorm(
	ctx *CKKSContext,
	x *rlwe.Ciphertext,
	gain []float64,
	d, tileSize int,
	cfg *NormConfig,
) (*rlwe.Ciphertext, error) {
	eps := cfg.Eps
	if eps <= 0 {
		eps = 1e-5
	}
	span := cfg.VMax - cfg.VMin
	if span <= 0 {
		return nil, fmt.Errorf("invalid PolyRMSNorm interval [%.6g, %.6g]", cfg.VMin, cfg.VMax)
	}

	// Power-of-two exact integer amplification keeps tiny variances above the CKKS noise floor.
	amp := math.Exp2(math.Max(0, math.Floor(-math.Log2(cfg.VMax)/2.0)))
	ampInt := int64(amp)
	var ampX *rlwe.Ciphertext
	var err error
	if ampInt > 1 {
		ampX, err = ctx.Eval.MulNew(x, ampInt)
		if err != nil {
			return nil, fmt.Errorf("rms amplify: %w", err)
		}
	} else {
		ampX = x
	}

	// 1. x^2 (1 level)
	sq, err := ctx.MulRelinRescale(ampX, ampX)
	if err != nil {
		return nil, fmt.Errorf("rms square: %w", err)
	}

	// 2. Periodic inner sum across tileSize -> exact sum(x^2) in every slot (0 levels)
	sumSq, err := ctx.InnerSumPeriodic(sq, tileSize)
	if err != nil {
		return nil, fmt.Errorf("rms inner sum: %w", err)
	}

	// 3. Affine map (sum(x^2)/(d*amp^2) + eps) -> [-1, 1] (1 level)
	scale := 2.0 / (span * amp * amp * float64(d))
	offset := (2.0*eps - cfg.VMin - cfg.VMax) / span
	t, err := ctx.MulScalarRescale(sumSq, scale, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("rms scale mean sq: %w", err)
	}
	if err := ctx.Eval.Add(t, offset, t); err != nil {
		return nil, fmt.Errorf("rms offset: %w", err)
	}

	// 4. Chebyshev inv_rms(v) / amp (ceil(log2(deg+1)) levels)
	scaledCoeffs := make([]float64, len(cfg.ChebCoeffs))
	for i, c := range cfg.ChebCoeffs {
		scaledCoeffs[i] = c / amp
	}
	invRMS, err := EvalChebyshevNormalized(ctx, t, scaledCoeffs)
	if err != nil {
		return nil, fmt.Errorf("rms chebyshev: %w", err)
	}

	// 5. (amp * x * gain) * (inv_rms / amp) (1 level in parallel with step 1..4, then 1 final ct*ct level)
	tiledGain := TileVector(gain, tileSize, ctx.Slots)
	weighted, err := ctx.MulPlainRescale(ampX, tiledGain, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("rms gain: %w", err)
	}
	out, err := ctx.MulRelinRescale(weighted, invRMS)
	if err != nil {
		return nil, fmt.Errorf("rms final mul: %w", err)
	}
	return out, nil
}

// HomomorphicGroupPolyRMSNorm evaluates groupwise PolyRMSNorm over nGroups groups of
// groupSize active channels packed into blocks of groupPad slots (group g at
// [g*groupPad .. g*groupPad + groupSize - 1], periodically tiled across ctx.Slots).
func HomomorphicGroupPolyRMSNorm(
	ctx *CKKSContext,
	x *rlwe.Ciphertext,
	packedGain []float64, // length pInner = nGroups * groupPad (zero in padding slots)
	nGroups, groupSize, groupPad int,
	cfg *GroupNormConfig,
) (*rlwe.Ciphertext, error) {
	eps := cfg.Eps
	if eps <= 0 {
		eps = 1e-5
	}
	if len(cfg.VMin) != nGroups || len(cfg.VMax) != nGroups || len(cfg.ChebCoeffs) != nGroups {
		return nil, fmt.Errorf("group norm expects %d groups, got vmin=%d vmax=%d coeffs=%d", nGroups, len(cfg.VMin), len(cfg.VMax), len(cfg.ChebCoeffs))
	}
	pInner := nGroups * groupPad

	// Choose one common integer amplification across all groups based on max(vMax).
	maxV := 0.0
	for _, v := range cfg.VMax {
		if v > maxV {
			maxV = v
		}
	}
	amp := math.Exp2(math.Max(0, math.Floor(-math.Log2(maxV)/2.0)))
	ampInt := int64(amp)
	var ampX *rlwe.Ciphertext
	var err error
	if ampInt > 1 {
		ampX, err = ctx.Eval.MulNew(x, ampInt)
		if err != nil {
			return nil, fmt.Errorf("group rms amplify: %w", err)
		}
	} else {
		ampX = x
	}

	// 1. x^2 (1 level)
	sq, err := ctx.MulRelinRescale(ampX, ampX)
	if err != nil {
		return nil, fmt.Errorf("group rms square: %w", err)
	}

	// 2. Sum within each groupPad block into slot g*groupPad (0 levels)
	sumHead, err := ctx.BlockSumToHead(sq, groupPad)
	if err != nil {
		return nil, fmt.Errorf("group rms block sum: %w", err)
	}

	// 3. Fused group-head mask AND affine scale 2/(span_g * amp^2 * groupSize) (1 level total!)
	maskScale := make([]float64, ctx.Slots)
	offsetVec := make([]float64, ctx.Slots)
	for base := 0; base < ctx.Slots; base += pInner {
		for g := 0; g < nGroups; g++ {
			span := cfg.VMax[g] - cfg.VMin[g]
			if span <= 0 {
				return nil, fmt.Errorf("invalid group %d norm interval [%.6g, %.6g]", g, cfg.VMin[g], cfg.VMax[g])
			}
			maskScale[base+g*groupPad] = 2.0 / (span * amp * amp * float64(groupSize))
			off := (2.0*eps - cfg.VMin[g] - cfg.VMax[g]) / span
			for j := 0; j < groupPad; j++ {
				offsetVec[base+g*groupPad+j] = off
			}
		}
	}
	masked, err := ctx.MulPlainRescale(sumHead, maskScale, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("group rms mask+scale: %w", err)
	}

	// 4. Replicate each group's head slot across its groupPad slots + add per-group offset (0 levels)
	t, err := ctx.ReplicateWithinBlock(masked, groupPad)
	if err != nil {
		return nil, fmt.Errorf("group rms replicate: %w", err)
	}
	if err := ctx.Eval.Add(t, offsetVec, t); err != nil {
		return nil, fmt.Errorf("group rms add offset: %w", err)
	}

	// 5. Evaluate per-group Chebyshev PolynomialVector (ceil(log2(deg+1)) levels)
	scaledPolys := make([][]float64, nGroups)
	mapping := make(map[int][]int, nGroups)
	for g := 0; g < nGroups; g++ {
		scaledPolys[g] = make([]float64, len(cfg.ChebCoeffs[g]))
		for k, c := range cfg.ChebCoeffs[g] {
			scaledPolys[g][k] = c / amp
		}
		var sl []int
		for base := 0; base < ctx.Slots; base += pInner {
			for j := 0; j < groupSize; j++ {
				sl = append(sl, base+g*groupPad+j)
			}
		}
		mapping[g] = sl
	}
	invRMS, err := EvalChebyshevVectorNormalized(ctx, t, scaledPolys, mapping)
	if err != nil {
		return nil, fmt.Errorf("group rms cheb vector: %w", err)
	}

	// 6. (amp * x * gain) * (inv_rms / amp)
	tiledGain := TileVector(packedGain, pInner, ctx.Slots)
	weighted, err := ctx.MulPlainRescale(ampX, tiledGain, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("group rms gain: %w", err)
	}
	return ctx.MulRelinRescale(weighted, invRMS)
}

// -----------------------------------------------------------------------------
// Block 1: Homomorphic MLP (ReLU^2 Poly) Block
// PolyRMSNorm -> up_proj -> PolyReLU2 -> down_proj + residual
// -----------------------------------------------------------------------------

func VerifyMLPBlock(f *BlockFixture, profile ProfileName, tol float64) (*BlockReceipt, error) {
	totalStart := time.Now()
	dModel := f.HiddenSize
	dInter := f.IntermediateSize
	if dModel <= 0 || dInter <= 0 || f.Norm == nil || f.ReLU2 == nil {
		return nil, fmt.Errorf("invalid MLP fixture metadata")
	}

	pHid := NextPow2(dModel)
	pInter := NextPow2(dInter)
	slots := pHid
	if pInter > slots {
		slots = pInter
	}

	// Collect exact rotation set for PolyRMSNorm + up_proj + down_proj.
	var rots []int
	rots = CollectBlockSumRotations(rots, pHid, false)
	rots = CollectMatVecRotations(rots, pHid, pInter)
	rots = CollectMatVecRotations(rots, pInter, pHid)

	kgStart := time.Now()
	ctx, err := NewCKKSContext(profile, slots, rots)
	if err != nil {
		return nil, err
	}
	kgTime := time.Since(kgStart).Seconds()

	// Load tensors from fixture.
	xIn, err := f.Tensor("input")
	if err != nil {
		return nil, err
	}
	normWeight, err := f.Tensor("norm_weight")
	if err != nil {
		return nil, err
	}
	upProj, err := f.Tensor("up_proj")
	if err != nil {
		return nil, err
	}
	downProj, err := f.Tensor("down_proj")
	if err != nil {
		return nil, err
	}
	upBias, err := f.OptionalTensor("up_bias")
	if err != nil {
		return nil, err
	}
	downBias, err := f.OptionalTensor("down_bias")
	if err != nil {
		return nil, err
	}
	expected, err := f.Tensor("expected_output")
	if err != nil {
		return nil, err
	}

	// Fold 1 / relu2_bound into up_proj weights & bias (exact affine change of basis to [-1, 1], saves 1 level!).
	invR := 1.0 / f.ReLU2.Bound
	upScaled := make([]float64, len(upProj))
	for i, w := range upProj {
		upScaled[i] = w * invR
	}
	var upBiasScaled []float64
	if len(upBias) > 0 {
		upBiasScaled = make([]float64, len(upBias))
		for i, b := range upBias {
			upBiasScaled[i] = b * invR
		}
	}

	// Encrypt input vector under periodic tiling.
	xCt, err := ctx.Encrypt(TileVector(xIn, pHid, slots))
	if err != nil {
		return nil, err
	}

	evalStart := time.Now()
	// 1. PolyRMSNorm
	normed, err := HomomorphicPolyRMSNorm(ctx, xCt, normWeight, dModel, pHid, f.Norm)
	if err != nil {
		return nil, fmt.Errorf("MLP PolyRMSNorm: %w", err)
	}
	// 2. up_proj (with 1/R folded)
	upCt, err := ctx.MatVecBSGS(normed, upScaled, dInter, dModel, pHid, pInter, upBiasScaled, ctx.Params.DefaultScale(), nil)
	if err != nil {
		return nil, fmt.Errorf("MLP up_proj: %w", err)
	}
	// 3. PolyReLU2 on [-1, 1]
	actCt, err := EvalChebyshevNormalized(ctx, upCt, f.ReLU2.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("MLP PolyReLU2: %w", err)
	}
	// 4. down_proj (scale-compensated to xCt.Scale for exact residual addition!)
	downCt, err := ctx.MatVecBSGS(actCt, downProj, dModel, dInter, pInter, pHid, downBias, xCt.Scale, nil)
	if err != nil {
		return nil, fmt.Errorf("MLP down_proj: %w", err)
	}
	// 5. Residual addition
	outCt, err := ctx.AddAligned(downCt, xCt)
	if err != nil {
		return nil, fmt.Errorf("MLP residual: %w", err)
	}
	evalTime := time.Since(evalStart).Seconds()

	observed, err := ctx.Decrypt(outCt, dModel)
	if err != nil {
		return nil, err
	}
	maxAbs, rmse, relL2, err := ComputeErrorMetrics(observed, expected)
	if err != nil {
		return nil, err
	}

	return &BlockReceipt{
		BlockName:        f.BlockName,
		BlockType:        "mlp",
		LayerIndex:       f.LayerIndex,
		Mode:             "poly_relu2",
		Preset:           f.Preset,
		Profile:          string(profile),
		SecurityBits:     ctx.Spec.SecurityBits,
		RingDegree:       ctx.Spec.RingDegree,
		Slots:            slots,
		LogQP:            ctx.Spec.LogQP,
		Max128BitLogQP:   ctx.Spec.Max128BitLogQP,
		LevelsConsumed:   ctx.LevelsConsumed(),
		Refreshes:        ctx.Refreshes,
		MaxAbsError:      maxAbs,
		RMSE:             rmse,
		RelativeL2Error:  relL2,
		NumCheckedValues: len(expected),
		WallTimeS:        time.Since(totalStart).Seconds(),
		KeygenTimeS:      kgTime,
		EvalTimeS:        evalTime,
		FixtureSHA256:    f.FixtureSHA256,
		Passed:           maxAbs < tol,
		Tolerance:        tol,
		SecuritySpec:     ctx.Spec,
	}, nil
}

// -----------------------------------------------------------------------------
// Block 2: Homomorphic Mamba-2 Single-Token Recurrent Step
// PolyRMSNorm -> in_proj -> conv1d -> PolySiLU -> PolyMamba2Decay (poly_selective|static)
// -> state = state*dA + dB*x -> y = state@C + D*x -> GroupPolyRMSNorm(y * PolySiLU(z))
// -> out_proj + residual
// -----------------------------------------------------------------------------

func VerifyMamba2Block(f *BlockFixture, profile ProfileName, tol float64) (*BlockReceipt, error) {
	totalStart := time.Now()
	dModel := f.HiddenSize
	nHeads := f.MambaNumHeads
	headDim := f.MambaHeadDim
	nGroups := f.NGroups
	dState := f.SSMStateSize
	convK := f.ConvKernel
	if dModel <= 0 || nHeads <= 0 || headDim <= 0 || nGroups <= 0 || dState <= 0 || convK <= 0 {
		return nil, fmt.Errorf("invalid Mamba-2 fixture dimensions")
	}
	if nHeads%nGroups != 0 {
		return nil, fmt.Errorf("mamba_num_heads (%d) must be divisible by n_groups (%d)", nHeads, nGroups)
	}
	if f.Norm == nil || f.ConvSiLU == nil || f.GateSiLU == nil || f.MambaDecay == nil || f.GroupNorm == nil {
		return nil, fmt.Errorf("missing Mamba-2 polynomial configs")
	}

	dInner := nHeads * headDim
	headsPerGroup := nHeads / nGroups
	groupSize := headsPerGroup * headDim
	convDim := dInner + 2*nGroups*dState

	pHid := NextPow2(dModel)
	groupPad := NextPow2(groupSize)
	if ps := NextPow2(dState); ps > groupPad {
		groupPad = ps
	}
	nGroupsPad := NextPow2(nGroups)
	pInner := nGroupsPad * groupPad
	slots := pHid
	if pInner > slots {
		slots = pInner
	}

	innerSlot := func(h, p int) int {
		g := h / headsPerGroup
		localH := h % headsPerGroup
		return g*groupPad + localH*headDim + p
	}
	bcSlot := func(g, n int) int {
		return g*groupPad + n
	}

	// Collect exact rotations required for Mamba-2 block.
	var rots []int
	rots = CollectBlockSumRotations(rots, pHid, false)
	rots = CollectMatVecRotations(rots, pHid, pInner)
	rots = CollectMatVecRotations(rots, pInner, pHid)
	rots = CollectBlockSumRotations(rots, groupPad, true)
	for n := 1; n < dState; n++ {
		rots = append(rots, n)
	}

	kgStart := time.Now()
	ctx, err := NewCKKSContext(profile, slots, rots)
	if err != nil {
		return nil, err
	}
	kgTime := time.Since(kgStart).Seconds()

	// Load tensors.
	xIn, err := f.Tensor("input")
	if err != nil {
		return nil, err
	}
	normWeight, err := f.Tensor("norm_weight")
	if err != nil {
		return nil, err
	}
	inProj, err := f.Tensor("in_proj") // [(dInner + convDim + nHeads) x dModel]
	if err != nil {
		return nil, err
	}
	convWeight, err := f.Tensor("conv_weight") // [convDim x convK]
	if err != nil {
		return nil, err
	}
	convBias, err := f.Tensor("conv_bias") // [convDim]
	if err != nil {
		return nil, err
	}
	dtBias, err := f.Tensor("dt_bias") // [nHeads]
	if err != nil {
		return nil, err
	}
	dSkip, err := f.Tensor("D") // [nHeads]
	if err != nil {
		return nil, err
	}
	groupNormWeight, err := f.Tensor("group_norm_weight") // [dInner]
	if err != nil {
		return nil, err
	}
	outProj, err := f.Tensor("out_proj") // [dModel x dInner]
	if err != nil {
		return nil, err
	}
	convStatePrev, err := f.Tensor("conv_state") // [(convK - 1) x convDim]
	if err != nil {
		return nil, err
	}
	ssmStatePrev, err := f.Tensor("ssm_state") // [nHeads x headDim x dState]
	if err != nil {
		return nil, err
	}
	expectedOut, err := f.Tensor("expected_output")
	if err != nil {
		return nil, err
	}
	expectedState, err := f.OptionalTensor("expected_ssm_state")
	if err != nil {
		return nil, err
	}

	// Verify shapes before packing.
	inProjRows := dInner + convDim + nHeads
	if len(inProj) != inProjRows*dModel {
		return nil, fmt.Errorf("in_proj size %d != (%d * %d)", len(inProj), inProjRows, dModel)
	}
	if len(convStatePrev) != (convK-1)*convDim {
		return nil, fmt.Errorf("conv_state size %d != (%d * %d)", len(convStatePrev), convK-1, convDim)
	}
	if len(ssmStatePrev) != nHeads*headDim*dState {
		return nil, fmt.Errorf("ssm_state size %d != (%d * %d * %d)", len(ssmStatePrev), nHeads, headDim, dState)
	}

	// Pre-pack plaintext weight matrices directly into the group-aligned pInner layout!
	// Zero homomorphic permutation overhead!
	wZPacked := make([]float64, pInner*dModel)
	wXPacked := make([]float64, pInner*dModel)
	wBPacked := make([]float64, pInner*dModel)
	wCPacked := make([]float64, pInner*dModel)
	wDtPacked := make([]float64, pInner*dModel)
	dtOffsetPacked := make([]float64, pInner)

	invGateR := 1.0 / f.GateSiLU.Bound
	for h := 0; h < nHeads; h++ {
		for p := 0; p < headDim; p++ {
			chanIdx := h*headDim + p
			s := innerSlot(h, p)
			zRow := inProj[chanIdx*dModel : (chanIdx+1)*dModel]
			xRow := inProj[(dInner+chanIdx)*dModel : (dInner+chanIdx+1)*dModel]
			for c := 0; c < dModel; c++ {
				wZPacked[s*dModel+c] = zRow[c] * invGateR
				wXPacked[s*dModel+c] = xRow[c]
			}
			if f.MambaDecay.Mode == "poly_selective" {
				span := f.MambaDecay.UMax[h] - f.MambaDecay.UMin[h]
				scale := 2.0 / span
				dtRow := inProj[(dInner+convDim+h)*dModel : (dInner+convDim+h+1)*dModel]
				for c := 0; c < dModel; c++ {
					wDtPacked[s*dModel+c] = dtRow[c] * scale
				}
				dtOffsetPacked[s] = (2.0*dtBias[h] - (f.MambaDecay.UMax[h] + f.MambaDecay.UMin[h])) / span
			}
		}
	}
	for g := 0; g < nGroups; g++ {
		for n := 0; n < dState; n++ {
			gn := g*dState + n
			s := bcSlot(g, n)
			bRow := inProj[(dInner+dInner+gn)*dModel : (dInner+dInner+gn+1)*dModel]
			cRow := inProj[(dInner+dInner+nGroups*dState+gn)*dModel : (dInner+dInner+nGroups*dState+gn+1)*dModel]
			for c := 0; c < dModel; c++ {
				wBPacked[s*dModel+c] = bRow[c]
				wCPacked[s*dModel+c] = cRow[c]
			}
		}
	}

	// Pre-pack depthwise conv1d weights & biases (folding 1 / conv_silu_bound so output is in [-1, 1]!).
	invConvR := 1.0 / f.ConvSiLU.Bound
	convWX := make([][]float64, convK)
	convWB := make([][]float64, convK)
	convWC := make([][]float64, convK)
	for k := 0; k < convK; k++ {
		convWX[k] = make([]float64, pInner)
		convWB[k] = make([]float64, pInner)
		convWC[k] = make([]float64, pInner)
	}
	convBX := make([]float64, pInner)
	convBB := make([]float64, pInner)
	convBC := make([]float64, pInner)

	for h := 0; h < nHeads; h++ {
		for p := 0; p < headDim; p++ {
			ch := h*headDim + p
			s := innerSlot(h, p)
			convBX[s] = convBias[ch] * invConvR
			for k := 0; k < convK; k++ {
				convWX[k][s] = convWeight[ch*convK+k] * invConvR
			}
		}
	}
	for g := 0; g < nGroups; g++ {
		for n := 0; n < dState; n++ {
			gn := g*dState + n
			s := bcSlot(g, n)
			chB := dInner + gn
			chC := dInner + nGroups*dState + gn
			convBB[s] = convBias[chB] * invConvR
			convBC[s] = convBias[chC] * invConvR
			for k := 0; k < convK; k++ {
				convWB[k][s] = convWeight[chB*convK+k] * invConvR
				convWC[k][s] = convWeight[chC*convK+k] * invConvR
			}
		}
	}

	// Pre-pack D skip vector, groupNormWeight, outProj into pInner layout.
	dPacked := make([]float64, pInner)
	gnWeightPacked := make([]float64, pInner)
	wOutPacked := make([]float64, dModel*pInner)
	for h := 0; h < nHeads; h++ {
		for p := 0; p < headDim; p++ {
			ch := h*headDim + p
			s := innerSlot(h, p)
			dPacked[s] = dSkip[h]
			gnWeightPacked[s] = groupNormWeight[ch]
			for r := 0; r < dModel; r++ {
				wOutPacked[r*pInner+s] = outProj[r*dInner+ch]
			}
		}
	}

	// Encrypt inputs & carried recurrent states (conv_state + ssm_state).
	xCt, err := ctx.Encrypt(TileVector(xIn, pHid, slots))
	if err != nil {
		return nil, err
	}
	convPrevX := make([]*rlwe.Ciphertext, convK-1)
	convPrevB := make([]*rlwe.Ciphertext, convK-1)
	convPrevC := make([]*rlwe.Ciphertext, convK-1)
	for k := 0; k < convK-1; k++ {
		row := convStatePrev[k*convDim : (k+1)*convDim]
		xv := make([]float64, pInner)
		bv := make([]float64, pInner)
		cv := make([]float64, pInner)
		for h := 0; h < nHeads; h++ {
			for p := 0; p < headDim; p++ {
				xv[innerSlot(h, p)] = row[h*headDim+p]
			}
		}
		for g := 0; g < nGroups; g++ {
			for n := 0; n < dState; n++ {
				gn := g*dState + n
				bv[bcSlot(g, n)] = row[dInner+gn]
				cv[bcSlot(g, n)] = row[dInner+nGroups*dState+gn]
			}
		}
		if convPrevX[k], err = ctx.Encrypt(TileVector(xv, pInner, slots)); err != nil {
			return nil, err
		}
		if convPrevB[k], err = ctx.Encrypt(TileVector(bv, pInner, slots)); err != nil {
			return nil, err
		}
		if convPrevC[k], err = ctx.Encrypt(TileVector(cv, pInner, slots)); err != nil {
			return nil, err
		}
	}

	ssmPrevCt := make([]*rlwe.Ciphertext, dState)
	for n := 0; n < dState; n++ {
		sv := make([]float64, pInner)
		for h := 0; h < nHeads; h++ {
			for p := 0; p < headDim; p++ {
				sv[innerSlot(h, p)] = ssmStatePrev[(h*headDim+p)*dState+n]
			}
		}
		if ssmPrevCt[n], err = ctx.Encrypt(TileVector(sv, pInner, slots)); err != nil {
			return nil, err
		}
	}

	evalStart := time.Now()

	// 1. Pre-norm (PolyRMSNorm)
	normed, err := HomomorphicPolyRMSNorm(ctx, xCt, normWeight, dModel, pHid, f.Norm)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolyRMSNorm: %w", err)
	}

	// 2. in_proj sharing hoisted baby-step rotations on normed!
	numDiags := pHid
	if pInner < numDiags {
		numDiags = pInner
	}
	baby := ChooseBabyStep(numDiags)
	hoisted, err := ctx.PrepareBabySteps(normed, baby)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 in_proj baby steps: %w", err)
	}
	zNorm, err := ctx.MatVecBSGS(normed, wZPacked, pInner, dModel, pHid, pInner, nil, ctx.Params.DefaultScale(), hoisted)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 W_z: %w", err)
	}
	xRaw, err := ctx.MatVecBSGS(normed, wXPacked, pInner, dModel, pHid, pInner, nil, ctx.Params.DefaultScale(), hoisted)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 W_x: %w", err)
	}
	bRaw, err := ctx.MatVecBSGS(normed, wBPacked, pInner, dModel, pHid, pInner, nil, ctx.Params.DefaultScale(), hoisted)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 W_B: %w", err)
	}
	cRaw, err := ctx.MatVecBSGS(normed, wCPacked, pInner, dModel, pHid, pInner, nil, ctx.Params.DefaultScale(), hoisted)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 W_C: %w", err)
	}

	// 3. Depthwise conv1d over [prev[0..K-2], cur] (1 level total, 1/R already folded!)
	evalConv1d := func(prev []*rlwe.Ciphertext, cur *rlwe.Ciphertext, weights [][]float64, bias []float64) (*rlwe.Ciphertext, error) {
		acc, err := ctx.MulPlainRescale(cur, TileVector(weights[convK-1], pInner, slots), ctx.Params.DefaultScale())
		if err != nil {
			return nil, err
		}
		for k := 0; k < convK-1; k++ {
			pDropped := prev[k].CopyNew()
			if pDropped.Level() > cur.Level() {
				ctx.Eval.DropLevel(pDropped, pDropped.Level()-cur.Level())
			}
			term, err := ctx.MulPlainRescale(pDropped, TileVector(weights[k], pInner, slots), ctx.Params.DefaultScale())
			if err != nil {
				return nil, err
			}
			acc, err = ctx.AddAligned(acc, term)
			if err != nil {
				return nil, err
			}
		}
		if err := ctx.Eval.Add(acc, TileVector(bias, pInner, slots), acc); err != nil {
			return nil, err
		}
		return acc, nil
	}

	xConv, err := evalConv1d(convPrevX, xRaw, convWX, convBX)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 conv1d(x): %w", err)
	}
	bConv, err := evalConv1d(convPrevB, bRaw, convWB, convBB)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 conv1d(B): %w", err)
	}
	cConv, err := evalConv1d(convPrevC, cRaw, convWC, convBC)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 conv1d(C): %w", err)
	}

	// 4. PolySiLU on z, x, B, C
	zGate, err := EvalChebyshevNormalized(ctx, zNorm, f.GateSiLU.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolySiLU(z): %w", err)
	}
	xAct, err := EvalChebyshevNormalized(ctx, xConv, f.ConvSiLU.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolySiLU(x): %w", err)
	}
	bAct, err := EvalChebyshevNormalized(ctx, bConv, f.ConvSiLU.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolySiLU(B): %w", err)
	}
	cAct, err := EvalChebyshevNormalized(ctx, cConv, f.ConvSiLU.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolySiLU(C): %w", err)
	}

	// 5. PolyMamba2Decay (mode == "poly_selective" or "static")
	var dtCt, dACt *rlwe.Ciphertext
	var dtStaticVec, dAStaticVec []float64
	switch f.MambaDecay.Mode {
	case "poly_selective":
		uNorm, err := ctx.MatVecBSGS(normed, wDtPacked, pInner, dModel, pHid, pInner, dtOffsetPacked, ctx.Params.DefaultScale(), hoisted)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 W_dt: %w", err)
		}
		headMap := make(map[int][]int, nHeads)
		for h := 0; h < nHeads; h++ {
			var sl []int
			for base := 0; base < slots; base += pInner {
				for p := 0; p < headDim; p++ {
					sl = append(sl, base+innerSlot(h, p))
				}
			}
			headMap[h] = sl
		}
		dtCt, dACt, err = EvalChebyshevVectorPairNormalized(ctx, uNorm, f.MambaDecay.DtChebCoeffs, f.MambaDecay.DAChebCoeffs, headMap)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 PolyMamba2Decay: %w", err)
		}
	case "static":
		if len(f.MambaDecay.StaticDt) != nHeads || len(f.MambaDecay.StaticDA) != nHeads {
			return nil, fmt.Errorf("static decay requires %d heads", nHeads)
		}
		dtP := make([]float64, pInner)
		dAP := make([]float64, pInner)
		for h := 0; h < nHeads; h++ {
			for p := 0; p < headDim; p++ {
				s := innerSlot(h, p)
				dtP[s] = f.MambaDecay.StaticDt[h]
				dAP[s] = f.MambaDecay.StaticDA[h]
			}
		}
		dtStaticVec = TileVector(dtP, pInner, slots)
		dAStaticVec = TileVector(dAP, pInner, slots)
	default:
		return nil, fmt.Errorf("unknown Mamba decay mode %q", f.MambaDecay.Mode)
	}

	// 6. SSM Recurrence:
	//    dt_x = dt * x
	//    state_new[n] = state_prev[n] * dA + dt_x * B_rep[n]
	//    y = D * x + sum_n (state_new[n] * C_rep[n])
	var dtX *rlwe.Ciphertext
	if f.MambaDecay.Mode == "poly_selective" {
		dtX, err = ctx.MulRelinRescale(dtCt, xAct)
	} else {
		dtX, err = ctx.MulPlainRescale(xAct, dtStaticVec, ctx.Params.DefaultScale())
	}
	if err != nil {
		return nil, fmt.Errorf("Mamba2 dt*x: %w", err)
	}

	yAcc, err := ctx.MulPlainRescale(xAct, TileVector(dPacked, pInner, slots), ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("Mamba2 D*x: %w", err)
	}

	maskGroupHead := make([]float64, slots)
	for base := 0; base < slots; base += pInner {
		for g := 0; g < nGroups; g++ {
			maskGroupHead[base+g*groupPad] = 1.0
		}
	}

	extractAndReplicate := func(ct *rlwe.Ciphertext, n int) (*rlwe.Ciphertext, error) {
		shifted, err := ctx.RotateLeft(ct, n)
		if err != nil {
			return nil, err
		}
		masked, err := ctx.MulPlainRescale(shifted, maskGroupHead, ctx.Params.DefaultScale())
		if err != nil {
			return nil, err
		}
		return ctx.ReplicateWithinBlock(masked, groupPad)
	}

	ssmNewCt := make([]*rlwe.Ciphertext, dState)
	for n := 0; n < dState; n++ {
		bRep, err := extractAndReplicate(bAct, n)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 B_rep[%d]: %w", n, err)
		}
		cRep, err := extractAndReplicate(cAct, n)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 C_rep[%d]: %w", n, err)
		}
		dBx, err := ctx.MulRelinRescale(dtX, bRep)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 dB*x[%d]: %w", n, err)
		}
		var decayedPrev *rlwe.Ciphertext
		if f.MambaDecay.Mode == "poly_selective" {
			decayedPrev, err = ctx.MulRelinRescale(ssmPrevCt[n], dACt)
		} else {
			prevDrop := ssmPrevCt[n].CopyNew()
			if prevDrop.Level() > dBx.Level()+1 {
				ctx.Eval.DropLevel(prevDrop, prevDrop.Level()-(dBx.Level()+1))
			}
			decayedPrev, err = ctx.MulPlainRescale(prevDrop, dAStaticVec, dBx.Scale)
		}
		if err != nil {
			return nil, fmt.Errorf("Mamba2 state*dA[%d]: %w", n, err)
		}
		ssmNewCt[n], err = ctx.AddAligned(decayedPrev, dBx)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 state_new[%d]: %w", n, err)
		}
		contrib, err := ctx.MulRelinRescale(ssmNewCt[n], cRep)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 state*C[%d]: %w", n, err)
		}
		yAcc, err = ctx.AddAligned(yAcc, contrib)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 accumulate y[%d]: %w", n, err)
		}
	}

	// 7. Gate BEFORE groupwise RMSNorm (norm_before_gate = False): g = y * PolySiLU(z)
	gCt, err := ctx.MulRelinRescale(yAcc, zGate)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 gate y*silu(z): %w", err)
	}
	normedG, err := HomomorphicGroupPolyRMSNorm(ctx, gCt, gnWeightPacked, nGroups, groupSize, groupPad, f.GroupNorm)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 GroupPolyRMSNorm: %w", err)
	}

	// 8. out_proj + residual
	branchCt, err := ctx.MatVecBSGS(normedG, wOutPacked, dModel, pInner, pInner, pHid, nil, xCt.Scale, nil)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 out_proj: %w", err)
	}
	outCt, err := ctx.AddAligned(branchCt, xCt)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 residual: %w", err)
	}
	evalTime := time.Since(evalStart).Seconds()

	observed, err := ctx.Decrypt(outCt, dModel)
	if err != nil {
		return nil, err
	}
	maxAbs, rmse, relL2, err := ComputeErrorMetrics(observed, expectedOut)
	if err != nil {
		return nil, err
	}

	var stateMaxAbs, stateRMSE float64
	if len(expectedState) > 0 {
		obsState := make([]float64, nHeads*headDim*dState)
		for n := 0; n < dState; n++ {
			dec, err := ctx.Decrypt(ssmNewCt[n], pInner)
			if err != nil {
				return nil, err
			}
			for h := 0; h < nHeads; h++ {
				for p := 0; p < headDim; p++ {
					obsState[(h*headDim+p)*dState+n] = dec[innerSlot(h, p)]
				}
			}
		}
		stateMaxAbs, stateRMSE, _, err = ComputeErrorMetrics(obsState, expectedState)
		if err != nil {
			return nil, err
		}
	}

	passed := maxAbs < tol && (len(expectedState) == 0 || stateMaxAbs < tol)

	return &BlockReceipt{
		BlockName:        f.BlockName,
		BlockType:        "mamba",
		LayerIndex:       f.LayerIndex,
		Mode:             f.MambaDecay.Mode,
		Preset:           f.Preset,
		Profile:          string(profile),
		SecurityBits:     ctx.Spec.SecurityBits,
		RingDegree:       ctx.Spec.RingDegree,
		Slots:            slots,
		LogQP:            ctx.Spec.LogQP,
		Max128BitLogQP:   ctx.Spec.Max128BitLogQP,
		LevelsConsumed:   ctx.LevelsConsumed(),
		Refreshes:        ctx.Refreshes,
		MaxAbsError:      maxAbs,
		RMSE:             rmse,
		RelativeL2Error:  relL2,
		StateMaxAbsError: stateMaxAbs,
		StateRMSE:        stateRMSE,
		NumCheckedValues: len(expectedOut) + len(expectedState),
		WallTimeS:        time.Since(totalStart).Seconds(),
		KeygenTimeS:      kgTime,
		EvalTimeS:        evalTime,
		FixtureSHA256:    f.FixtureSHA256,
		Passed:           passed,
		Tolerance:        tol,
		SecuritySpec:     ctx.Spec,
	}, nil
}

// -----------------------------------------------------------------------------
// Block 3: Homomorphic NoPE Attention Block (bounded_poly_exp & power_relu2)
// PolyRMSNorm -> Q/K/V -> Q K^T / sqrt(d) -> ScorePoly(s +- m) -> causal sum
// -> PolyInvSum -> Attn * V -> o_proj + residual
// -----------------------------------------------------------------------------

func VerifyAttentionBlock(f *BlockFixture, profile ProfileName, tol float64) (*BlockReceipt, error) {
	totalStart := time.Now()
	dModel := f.HiddenSize
	nHeads := f.NumAttentionHeads
	nKVHeads := f.NumKeyValueHeads
	headDim := f.HeadDim
	seqLen := f.SeqLen
	if dModel <= 0 || nHeads <= 0 || nKVHeads <= 0 || headDim <= 0 || seqLen <= 0 {
		return nil, fmt.Errorf("invalid Attention fixture dimensions")
	}
	if nHeads%nKVHeads != 0 {
		return nil, fmt.Errorf("num_attention_heads (%d) not divisible by num_key_value_heads (%d)", nHeads, nKVHeads)
	}
	if f.Norm == nil || f.Attn == nil {
		return nil, fmt.Errorf("missing Attention polynomial configs")
	}
	if f.Attn.Mode != "bounded_poly_exp" && f.Attn.Mode != "power_relu2" {
		return nil, fmt.Errorf("unknown Attention mode %q", f.Attn.Mode)
	}

	kvRepeat := nHeads / nKVHeads
	pHid := NextPow2(dModel)
	dPad := NextPow2(headDim)
	pAttn := NextPow2(nHeads) * dPad
	slots := pHid
	if pAttn > slots {
		slots = pAttn
	}

	// Resolve score domain [scoreLo, scoreHi] and shift sign.
	scoreLo := -f.Attn.LogitRangeB
	if f.Attn.ScoreLo != nil {
		scoreLo = *f.Attn.ScoreLo
	}
	scoreHi := 0.0
	if f.Attn.Mode == "power_relu2" {
		scoreHi = f.Attn.LogitRangeB
	}
	if f.Attn.ScoreHi != nil {
		scoreHi = *f.Attn.ScoreHi
	}
	shiftSign := f.Attn.ScoreShiftSign
	if shiftSign == 0 {
		if f.Attn.Mode == "power_relu2" {
			shiftSign = 1.0 // s + c
		} else {
			shiftSign = -1.0 // s - m
		}
	}
	scoreSpan := scoreHi - scoreLo
	if scoreSpan <= 0 {
		return nil, fmt.Errorf("invalid Attention score interval [%.6g, %.6g]", scoreLo, scoreHi)
	}

	// Collect exact rotations required for Attention block.
	var rots []int
	rots = CollectBlockSumRotations(rots, pHid, false)
	rots = CollectMatVecRotations(rots, pHid, pAttn)
	rots = CollectMatVecRotations(rots, pAttn, pHid)
	rots = CollectBlockSumRotations(rots, dPad, true)

	kgStart := time.Now()
	ctx, err := NewCKKSContext(profile, slots, rots)
	if err != nil {
		return nil, err
	}
	kgTime := time.Since(kgStart).Seconds()

	// Load tensors.
	xInFlat, err := f.Tensor("input") // [seqLen x dModel]
	if err != nil {
		return nil, err
	}
	normWeight, err := f.Tensor("norm_weight")
	if err != nil {
		return nil, err
	}
	qProj, err := f.Tensor("q_proj") // [(nHeads*headDim) x dModel]
	if err != nil {
		return nil, err
	}
	kProj, err := f.Tensor("k_proj") // [(nKVHeads*headDim) x dModel]
	if err != nil {
		return nil, err
	}
	vProj, err := f.Tensor("v_proj") // [(nKVHeads*headDim) x dModel]
	if err != nil {
		return nil, err
	}
	oProj, err := f.Tensor("o_proj") // [dModel x (nHeads*headDim)]
	if err != nil {
		return nil, err
	}
	expectedFlat, err := f.Tensor("expected_output") // [seqLen x dModel]
	if err != nil {
		return nil, err
	}

	// Pack Q (with 1/sqrt(headDim) folded!), GQA-expanded K, GQA-expanded V, and O into pAttn layout.
	invSqrtD := 1.0 / math.Sqrt(float64(headDim))
	wQPacked := make([]float64, pAttn*dModel)
	wKPacked := make([]float64, pAttn*dModel)
	wVPacked := make([]float64, pAttn*dModel)
	wOPacked := make([]float64, dModel*pAttn)

	for h := 0; h < nHeads; h++ {
		kvH := h / kvRepeat
		for d := 0; d < headDim; d++ {
			s := h*dPad + d
			qRow := qProj[(h*headDim+d)*dModel : (h*headDim+d+1)*dModel]
			kRow := kProj[(kvH*headDim+d)*dModel : (kvH*headDim+d+1)*dModel]
			vRow := vProj[(kvH*headDim+d)*dModel : (kvH*headDim+d+1)*dModel]
			for c := 0; c < dModel; c++ {
				wQPacked[s*dModel+c] = qRow[c] * invSqrtD
				wKPacked[s*dModel+c] = kRow[c]
				wVPacked[s*dModel+c] = vRow[c]
			}
			for r := 0; r < dModel; r++ {
				wOPacked[r*pAttn+s] = oProj[r*(nHeads*headDim)+(h*headDim+d)]
			}
		}
	}

	// Precompute head masks, score affine offsets, and PolyInvSum normalization vectors.
	maskHeadScoreScale := make([]float64, slots)
	scoreOffsetVec := make([]float64, slots)
	invScaleVec := make([]float64, slots)
	invOffsetVec := make([]float64, slots)
	headSlotMap := make(map[int][]int, nHeads)

	for base := 0; base < slots; base += pAttn {
		for h := 0; h < nHeads; h++ {
			maskHeadScoreScale[base+h*dPad] = 2.0 / scoreSpan
			sOff := (2.0*shiftSign*f.Attn.ShiftM[h] - (scoreHi + scoreLo)) / scoreSpan
			zSpan := f.Attn.InvSumMax[h] - f.Attn.InvSumMin[h]
			if zSpan <= 0 {
				return nil, fmt.Errorf("invalid inv_sum interval for head %d: [%.6g, %.6g]", h, f.Attn.InvSumMin[h], f.Attn.InvSumMax[h])
			}
			zScale := 2.0 / zSpan
			zOff := -(f.Attn.InvSumMax[h] + f.Attn.InvSumMin[h]) / zSpan
			for d := 0; d < dPad; d++ {
				idx := base + h*dPad + d
				scoreOffsetVec[idx] = sOff
				invScaleVec[idx] = zScale
				invOffsetVec[idx] = zOff
				if d < headDim {
					headSlotMap[h] = append(headSlotMap[h], idx)
				}
			}
		}
	}

	// Encrypt all L token hidden states.
	xCts := make([]*rlwe.Ciphertext, seqLen)
	for i := 0; i < seqLen; i++ {
		tok := xInFlat[i*dModel : (i+1)*dModel]
		xCts[i], err = ctx.Encrypt(TileVector(tok, pHid, slots))
		if err != nil {
			return nil, err
		}
	}

	evalStart := time.Now()

	// Parallel worker cap (when bootstrapping is disabled, ShallowCopy allows safe concurrent execution).
	maxWorkers := runtime.GOMAXPROCS(0)
	if ctx.Boot != nil || maxWorkers < 1 {
		maxWorkers = 1
	}
	if maxWorkers > seqLen {
		maxWorkers = seqLen
	}

	// Stage 1: PolyRMSNorm + Q/K/V projections for each token i = 0..L-1.
	qCts := make([]*rlwe.Ciphertext, seqLen)
	kCts := make([]*rlwe.Ciphertext, seqLen)
	vCts := make([]*rlwe.Ciphertext, seqLen)
	numDiags := pHid
	if pAttn < numDiags {
		numDiags = pAttn
	}
	baby := ChooseBabyStep(numDiags)

	runParallel := func(n int, fn func(idx int, workerCtx *CKKSContext) error) error {
		if maxWorkers == 1 || n <= 1 {
			for idx := 0; idx < n; idx++ {
				if err := fn(idx, ctx); err != nil {
					return err
				}
			}
			return nil
		}
		var wg sync.WaitGroup
		sem := make(chan struct{}, maxWorkers)
		errs := make([]error, n)
		ctxs := make([]*CKKSContext, n)
		for idx := 0; idx < n; idx++ {
			wg.Add(1)
			sem <- struct{}{}
			go func(i int) {
				defer wg.Done()
				defer func() { <-sem }()
				w := ctx.ShallowCopy()
				ctxs[i] = w
				errs[i] = fn(i, w)
			}(idx)
		}
		wg.Wait()
		for i := 0; i < n; i++ {
			if errs[i] != nil {
				return errs[i]
			}
			if ctxs[i] != nil && ctxs[i].MinLevel < ctx.MinLevel {
				ctx.MinLevel = ctxs[i].MinLevel
			}
		}
		return nil
	}

	err = runParallel(seqLen, func(i int, w *CKKSContext) error {
		normed, err := HomomorphicPolyRMSNorm(w, xCts[i], normWeight, dModel, pHid, f.Norm)
		if err != nil {
			return fmt.Errorf("Attn token %d PolyRMSNorm: %w", i, err)
		}
		hb, err := w.PrepareBabySteps(normed, baby)
		if err != nil {
			return err
		}
		if qCts[i], err = w.MatVecBSGS(normed, wQPacked, pAttn, dModel, pHid, pAttn, nil, w.Params.DefaultScale(), hb); err != nil {
			return fmt.Errorf("Attn token %d Q: %w", i, err)
		}
		if kCts[i], err = w.MatVecBSGS(normed, wKPacked, pAttn, dModel, pHid, pAttn, nil, w.Params.DefaultScale(), hb); err != nil {
			return fmt.Errorf("Attn token %d K: %w", i, err)
		}
		if vCts[i], err = w.MatVecBSGS(normed, wVPacked, pAttn, dModel, pHid, pAttn, nil, w.Params.DefaultScale(), hb); err != nil {
			return fmt.Errorf("Attn token %d V: %w", i, err)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	// Stage 2: Causal attention per query token i = 0..L-1, leveraging the exact factorization
	// O_i = invZ_i * sum_{j<=i} (e_{ij} * V_j) so numerator & PolyInvSum execute in parallel!
	outCts := make([]*rlwe.Ciphertext, seqLen)
	err = runParallel(seqLen, func(i int, w *CKKSContext) error {
		var zAcc *rlwe.Ciphertext
		var numAcc *rlwe.Ciphertext
		for j := 0; j <= i; j++ {
			prod, err := w.MulRelinRescale(qCts[i], kCts[j])
			if err != nil {
				return fmt.Errorf("Attn Q[%d]*K[%d]: %w", i, j, err)
			}
			headSum, err := w.BlockSumToHead(prod, dPad)
			if err != nil {
				return err
			}
			// Fused head isolation + affine score scale 2/(scoreHi - scoreLo) (1 level)
			masked, err := w.MulPlainRescale(headSum, maskHeadScoreScale, w.Params.DefaultScale())
			if err != nil {
				return err
			}
			tScore, err := w.ReplicateWithinBlock(masked, dPad)
			if err != nil {
				return err
			}
			if err := w.Eval.Add(tScore, scoreOffsetVec, tScore); err != nil {
				return err
			}
			// Evaluate BoundedPolyExp or PowerReLU2
			eIJ, err := EvalChebyshevNormalized(w, tScore, f.Attn.ExpChebCoeffs)
			if err != nil {
				return fmt.Errorf("Attn score poly (%d,%d): %w", i, j, err)
			}
			if zAcc == nil {
				zAcc = eIJ.CopyNew()
			} else {
				zAcc, err = w.AddAligned(zAcc, eIJ)
				if err != nil {
					return err
				}
			}
			evTerm, err := w.MulRelinRescale(eIJ, vCts[j])
			if err != nil {
				return fmt.Errorf("Attn e*V (%d,%d): %w", i, j, err)
			}
			if numAcc == nil {
				numAcc = evTerm
			} else {
				numAcc, err = w.AddAligned(numAcc, evTerm)
				if err != nil {
					return err
				}
			}
		}

		// Per-head PolyInvSum(Z_i) on [inv_sum_min[h], inv_sum_max[h]]
		tZ, err := w.MulPlainRescale(zAcc, invScaleVec, w.Params.DefaultScale())
		if err != nil {
			return fmt.Errorf("Attn inv_sum scale(%d): %w", i, err)
		}
		if err := w.Eval.Add(tZ, invOffsetVec, tZ); err != nil {
			return fmt.Errorf("Attn inv_sum offset(%d): %w", i, err)
		}
		invZ, err := EvalChebyshevVectorNormalized(w, tZ, f.Attn.InvChebCoeffs, headSlotMap)
		if err != nil {
			return fmt.Errorf("Attn PolyInvSum(%d): %w", i, err)
		}

		// Context O_i = num_i * invZ_i
		ctxOut, err := w.MulRelinRescale(numAcc, invZ)
		if err != nil {
			return fmt.Errorf("Attn num*invZ(%d): %w", i, err)
		}

		// o_proj + residual
		branch, err := w.MatVecBSGS(ctxOut, wOPacked, dModel, pAttn, pAttn, pHid, nil, xCts[i].Scale, nil)
		if err != nil {
			return fmt.Errorf("Attn o_proj(%d): %w", i, err)
		}
		outCts[i], err = w.AddAligned(branch, xCts[i])
		if err != nil {
			return fmt.Errorf("Attn residual(%d): %w", i, err)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	evalTime := time.Since(evalStart).Seconds()

	observedFlat := make([]float64, seqLen*dModel)
	for i := 0; i < seqLen; i++ {
		dec, err := ctx.Decrypt(outCts[i], dModel)
		if err != nil {
			return nil, err
		}
		copy(observedFlat[i*dModel:(i+1)*dModel], dec)
	}
	maxAbs, rmse, relL2, err := ComputeErrorMetrics(observedFlat, expectedFlat)
	if err != nil {
		return nil, err
	}

	return &BlockReceipt{
		BlockName:        f.BlockName,
		BlockType:        "attention",
		LayerIndex:       f.LayerIndex,
		Mode:             f.Attn.Mode,
		Preset:           f.Preset,
		Profile:          string(profile),
		SecurityBits:     ctx.Spec.SecurityBits,
		RingDegree:       ctx.Spec.RingDegree,
		Slots:            slots,
		LogQP:            ctx.Spec.LogQP,
		Max128BitLogQP:   ctx.Spec.Max128BitLogQP,
		LevelsConsumed:   ctx.LevelsConsumed(),
		Refreshes:        ctx.Refreshes,
		MaxAbsError:      maxAbs,
		RMSE:             rmse,
		RelativeL2Error:  relL2,
		NumCheckedValues: len(expectedFlat),
		WallTimeS:        time.Since(totalStart).Seconds(),
		KeygenTimeS:      kgTime,
		EvalTimeS:        evalTime,
		FixtureSHA256:    f.FixtureSHA256,
		Passed:           maxAbs < tol,
		Tolerance:        tol,
		SecuritySpec:     ctx.Spec,
	}, nil
}

// VerifyFixture dispatches a BlockFixture to the appropriate homomorphic verifier.
func VerifyFixture(f *BlockFixture, profile ProfileName, tol float64) (*BlockReceipt, error) {
	switch f.BlockType {
	case "mlp":
		return VerifyMLPBlock(f, profile, tol)
	case "mamba":
		return VerifyMamba2Block(f, profile, tol)
	case "attention":
		return VerifyAttentionBlock(f, profile, tol)
	default:
		return nil, fmt.Errorf("unsupported block_type %q (expected mlp, mamba, or attention)", f.BlockType)
	}
}
