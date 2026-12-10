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
	BlockName      string             `json:"block_name"`
	BlockType      string             `json:"block_type"`
	LayerIndex     int                `json:"layer_index"`
	Mode           string             `json:"mode"`
	Preset         string             `json:"preset"`
	Profile        string             `json:"profile"`
	RingDegree     int                `json:"ring_degree"`
	Slots          int                `json:"slots"`
	MaxLevel       int                `json:"max_level"`
	LevelsConsumed int                `json:"levels_consumed"`
	GaloisKeys     int                `json:"galois_keys"`
	Workers        int                `json:"workers"`
	RefreshStats                      // bootstraps (bootstrapping profiles only)
	OpCounts       OpCounts           `json:"op_counts"`
	PhaseTimesS    map[string]float64 `json:"phase_times_s,omitempty"`
	BlockErrors                       // vs the fixture's expected output and SSM state
	KeygenTimeS    float64            `json:"keygen_time_s"`
	EncryptTimeS   float64            `json:"encrypt_time_s"`
	EvalTimeS      float64            `json:"eval_time_s"`
	DecryptTimeS   float64            `json:"decrypt_time_s"`
	WallTimeS      float64            `json:"wall_time_s"`
	FixtureSHA256  string             `json:"fixture_sha256"`
	Tolerance      float64            `json:"tolerance"`
	Passed         bool               `json:"passed"`
	SecuritySpec   SecuritySpec       `json:"security_spec"`

	Observed      []float64 `json:"-"`
	ObservedState []float64 `json:"-"`
}

// BlockErrors compares decrypted outputs (and the Mamba SSM state) with the fixture.
type BlockErrors struct {
	MaxAbsError          float64 `json:"max_abs_error"`
	RMSE                 float64 `json:"rmse"`
	RelativeL2Error      float64 `json:"relative_l2_error"`
	StateMaxAbsError     float64 `json:"state_max_abs_error,omitempty"`
	StateRMSE            float64 `json:"state_rmse,omitempty"`
	StateRelativeL2Error float64 `json:"state_relative_l2_error,omitempty"`
	NumCheckedValues     int     `json:"num_checked_values"`
}

func compareBlock(f *BlockFixture, observed, obsState []float64) (BlockErrors, error) {
	var e BlockErrors
	expected, err := f.Tensor("expected_output")
	if err != nil {
		return e, err
	}
	if e.MaxAbsError, e.RMSE, e.RelativeL2Error, err = ComputeErrorMetrics(observed, expected); err != nil {
		return e, err
	}
	e.NumCheckedValues = len(expected)
	if obsState != nil {
		expState, err := f.Tensor("expected_ssm_state")
		if err != nil {
			return e, err
		}
		if e.StateMaxAbsError, e.StateRMSE, e.StateRelativeL2Error, err = ComputeErrorMetrics(obsState, expState); err != nil {
			return e, err
		}
		e.NumCheckedValues += len(expState)
	}
	return e, nil
}

func (e BlockErrors) within(tol float64) bool {
	return e.MaxAbsError < tol && e.StateMaxAbsError < tol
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
	start, mark time.Time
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

// encryptTokens encrypts the fixture input, one ciphertext per token tiled with period NextPow2(hidden).
func encryptTokens(ctx *CKKSContext, f *BlockFixture) ([]*rlwe.Ciphertext, error) {
	input, err := f.Tensor("input")
	if err != nil {
		return nil, err
	}
	d := f.HiddenSize
	if d <= 0 || len(input)%d != 0 {
		return nil, fmt.Errorf("input length %d is not a multiple of hidden_size %d", len(input), d)
	}
	cts := make([]*rlwe.Ciphertext, len(input)/d)
	for i := range cts {
		if cts[i], err = ctx.Encrypt(TileVector(input[i*d:(i+1)*d], NextPow2(d), ctx.Slots)); err != nil {
			return nil, err
		}
	}
	return cts, nil
}

func decryptTokens(ctx *CKKSContext, cts []*rlwe.Ciphertext, d int) ([]float64, error) {
	out := make([]float64, 0, len(cts)*d)
	for _, ct := range cts {
		dec, err := ctx.Decrypt(ct, d)
		if err != nil {
			return nil, err
		}
		out = append(out, dec...)
	}
	return out, nil
}

// VerifyFixture evaluates one block on fresh encryptions of its fixture input and state.
func VerifyFixture(f *BlockFixture, profile ProfileName, tol float64, workers int) (*BlockReceipt, error) {
	tm := newBlockTimer()
	c, err := newCircuit(f)
	if err != nil {
		return nil, err
	}
	ctx, err := NewCKKSContext(profile, c.padSlots(), c.rotations(), workers)
	if err != nil {
		return nil, err
	}
	keygen := tm.lap()
	xs, err := encryptTokens(ctx, f)
	if err != nil {
		return nil, err
	}
	if err := c.encryptState(ctx); err != nil {
		return nil, err
	}
	encrypt := tm.lap()
	outs, err := c.eval(ctx, xs)
	if err != nil {
		return nil, err
	}
	eval := tm.lap()
	observed, err := decryptTokens(ctx, outs, f.HiddenSize)
	if err != nil {
		return nil, err
	}
	obsState, err := c.decryptState(ctx)
	if err != nil {
		return nil, err
	}
	decrypt := tm.lap()
	errs, err := compareBlock(f, observed, obsState)
	if err != nil {
		return nil, err
	}
	return &BlockReceipt{
		BlockName:      f.BlockName,
		BlockType:      f.BlockType,
		LayerIndex:     f.LayerIndex,
		Mode:           c.mode(),
		Preset:         f.Preset,
		Profile:        ctx.Spec.Profile,
		RingDegree:     ctx.Spec.RingDegree,
		Slots:          ctx.Slots,
		MaxLevel:       ctx.Params.MaxLevel(),
		LevelsConsumed: ctx.LevelsConsumed(),
		GaloisKeys:     ctx.GaloisKeys,
		Workers:        ctx.Workers,
		RefreshStats:   ctx.RefreshStats(),
		OpCounts:       ctx.OpCounts(),
		PhaseTimesS:    c.phases(),
		BlockErrors:    errs,
		KeygenTimeS:    keygen,
		EncryptTimeS:   encrypt,
		EvalTimeS:      eval,
		DecryptTimeS:   decrypt,
		WallTimeS:      time.Since(tm.start).Seconds(),
		FixtureSHA256:  f.FixtureSHA256,
		Tolerance:      tol,
		Passed:         errs.within(tol),
		SecuritySpec:   ctx.Spec,
		Observed:       observed,
		ObservedState:  obsState,
	}, nil
}

// StackLayerReceipt is one layer of a chained encrypted run.
type StackLayerReceipt struct {
	BlockName      string   `json:"block_name"`
	BlockType      string   `json:"block_type"`
	LayerIndex     int      `json:"layer_index"`
	Mode           string   `json:"mode"`
	FixtureSHA256  string   `json:"fixture_sha256"`
	StateEncryptS  float64  `json:"state_encrypt_time_s"`
	EvalTimeS      float64  `json:"eval_time_s"`
	Bootstraps     int      `json:"bootstraps"`
	BootstrapTimeS float64  `json:"bootstrap_time_s"`
	OpCounts       OpCounts `json:"op_counts"`
	OutputLevel    int      `json:"output_level"`
	BlockErrors

	Observed      []float64 `json:"-"`
	ObservedState []float64 `json:"-"`
}

// StackReceipt is one token pushed through consecutive layers without decrypting in between.
type StackReceipt struct {
	Profile           string               `json:"profile"`
	RingDegree        int                  `json:"ring_degree"`
	Slots             int                  `json:"slots"`
	MaxLevel          int                  `json:"max_level"`
	GaloisKeys        int                  `json:"galois_keys"`
	BootstrapKeyBytes int                  `json:"bootstrap_key_bytes"`
	Workers           int                  `json:"workers"`
	KeygenTimeS       float64              `json:"keygen_time_s"`
	EncryptTimeS      float64              `json:"input_encrypt_time_s"`
	EvalTimeS         float64              `json:"eval_time_s"`
	DecryptTimeS      float64              `json:"decrypt_time_s"`
	WallTimeS         float64              `json:"wall_time_s"`
	RefreshStats                           // totals over the stack
	OpCounts          OpCounts             `json:"op_counts"`
	Layers            []*StackLayerReceipt `json:"layers"`
	Tolerance         float64              `json:"tolerance"`
	Passed            bool                 `json:"passed"`
	SecuritySpec      SecuritySpec         `json:"security_spec"`
}

// VerifyStack encrypts the first fixture's input once and feeds each layer's encrypted output to
// the next. Every fixture's expected output must be the next fixture's input (the student chain).
// Intermediate outputs are decrypted only after the whole stack ran, to measure the error per layer.
func VerifyStack(fixtures []*BlockFixture, profile ProfileName, tol float64, workers int) (*StackReceipt, error) {
	tm := newBlockTimer()
	circuits := make([]circuit, len(fixtures))
	slots := 0
	var rots []int
	for i, f := range fixtures {
		c, err := newCircuit(f)
		if err != nil {
			return nil, err
		}
		if f.BlockType == "attention" {
			return nil, fmt.Errorf("stack runs one token; %s is attention over %d tokens", f.BlockName, f.SeqLen)
		}
		if i > 0 {
			if err := requireChained(fixtures[i-1], f); err != nil {
				return nil, err
			}
		}
		circuits[i] = c
		slots = max(slots, c.padSlots())
		rots = append(rots, c.rotations()...)
	}
	ctx, err := NewCKKSContext(profile, slots, rots, workers)
	if err != nil {
		return nil, err
	}
	rec := &StackReceipt{
		Profile: ctx.Spec.Profile, RingDegree: ctx.Spec.RingDegree, Slots: slots, MaxLevel: ctx.Params.MaxLevel(),
		GaloisKeys: ctx.GaloisKeys, BootstrapKeyBytes: ctx.BootstrapKeyBytes(), Workers: workers,
		Tolerance: tol, SecuritySpec: ctx.Spec,
	}
	rec.KeygenTimeS = tm.lap()
	xs, err := encryptTokens(ctx, fixtures[0])
	if err != nil {
		return nil, err
	}
	rec.EncryptTimeS = tm.lap()

	outputs := make([][]*rlwe.Ciphertext, len(circuits))
	for i, c := range circuits {
		f := c.fixture()
		layer := &StackLayerReceipt{BlockName: f.BlockName, BlockType: f.BlockType, LayerIndex: f.LayerIndex, Mode: c.mode(), FixtureSHA256: f.FixtureSHA256}
		if err := c.encryptState(ctx); err != nil {
			return nil, err
		}
		layer.StateEncryptS = tm.lap()
		before, opsBefore := ctx.RefreshStats(), ctx.OpCounts()
		if outputs[i], err = c.eval(ctx, xs); err != nil {
			return nil, fmt.Errorf("stack layer %s: %w", f.BlockName, err)
		}
		layer.EvalTimeS = tm.lap()
		after := ctx.RefreshStats()
		layer.Bootstraps = after.Bootstraps - before.Bootstraps
		layer.BootstrapTimeS = after.BootstrapTimeS - before.BootstrapTimeS
		layer.OpCounts = ctx.OpCounts().Sub(opsBefore)
		layer.OutputLevel = outputs[i][0].Level()
		fmt.Fprintf(os.Stderr, "[stack] %s eval=%.1fs bootstraps=%d (%.1fs) output_level=%d\n",
			f.BlockName, layer.EvalTimeS, layer.Bootstraps, layer.BootstrapTimeS, layer.OutputLevel)
		rec.EvalTimeS += layer.EvalTimeS
		rec.Layers = append(rec.Layers, layer)
		ctx.ForgetRefreshes()
		xs = outputs[i]
	}

	for i, c := range circuits {
		layer := rec.Layers[i]
		if layer.Observed, err = decryptTokens(ctx, outputs[i], c.fixture().HiddenSize); err != nil {
			return nil, err
		}
		if layer.ObservedState, err = c.decryptState(ctx); err != nil {
			return nil, err
		}
		if layer.BlockErrors, err = compareBlock(c.fixture(), layer.Observed, layer.ObservedState); err != nil {
			return nil, err
		}
	}
	rec.Passed = rec.Layers[len(rec.Layers)-1].within(tol)
	rec.DecryptTimeS = tm.lap()
	rec.RefreshStats = ctx.RefreshStats()
	rec.OpCounts = ctx.OpCounts()
	rec.WallTimeS = time.Since(tm.start).Seconds()
	return rec, nil
}

// requireChained fails unless next's input is prev's expected output, so the stack compares every
// layer with the PyTorch student run on the same chain.
func requireChained(prev, next *BlockFixture) error {
	out, err := prev.Tensor("expected_output")
	if err != nil {
		return err
	}
	in, err := next.Tensor("input")
	if err != nil {
		return err
	}
	if len(out) != len(in) {
		return fmt.Errorf("stack: %s output has %d values, %s input has %d", prev.BlockName, len(out), next.BlockName, len(in))
	}
	for i := range out {
		if math.Abs(out[i]-in[i]) > 1e-9*math.Max(1, math.Abs(out[i])) {
			return fmt.Errorf("stack: %s input[%d]=%.9g is not %s expected_output %.9g", next.BlockName, i, in[i], prev.BlockName, out[i])
		}
	}
	return nil
}
