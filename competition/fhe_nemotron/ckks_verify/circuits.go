package main

import (
	"fmt"
	"math"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// circuit is one block compiled for CKKS: plaintext weights packed for its slot layout, plus any
// carried encrypted state. eval maps encrypted input tokens to encrypted output tokens.
type circuit interface {
	fixture() *BlockFixture
	mode() string
	padSlots() int
	rotations() []int
	encryptState(ctx *CKKSContext) error
	eval(ctx *CKKSContext, xs []*rlwe.Ciphertext) ([]*rlwe.Ciphertext, error)
	decryptState(ctx *CKKSContext) ([]float64, error)
	phases() map[string]float64
}

type blockBase struct {
	f      *BlockFixture
	ts     map[string][]float64
	phaseS map[string]float64
}

func (b *blockBase) fixture() *BlockFixture                       { return b.f }
func (b *blockBase) encryptState(*CKKSContext) error              { return nil }
func (b *blockBase) decryptState(*CKKSContext) ([]float64, error) { return nil, nil }
func (b *blockBase) phases() map[string]float64                   { return b.phaseS }

func newCircuit(f *BlockFixture) (circuit, error) {
	switch f.BlockType {
	case "mlp":
		return newMLPCircuit(f)
	case "mamba":
		return newMambaCircuit(f)
	case "attention":
		return newAttentionCircuit(f)
	default:
		return nil, fmt.Errorf("unsupported block_type %q (expected mlp, mamba or attention)", f.BlockType)
	}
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
	invRMS, err := EvalChebyshevNormalized(ctx, t, scaled(cfg.ChebCoeffs, 1/amp))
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
		polys[g] = scaled(cfg.ChebCoeffs[g], 1/amp)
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

// mlpCircuit is x + down(PolyReLU2(up(PolyRMSNorm(x)))) on one token.
type mlpCircuit struct {
	blockBase
	dModel, dInter, pHid, pInter int
	upScaled, upBias             []float64
}

func newMLPCircuit(f *BlockFixture) (*mlpCircuit, error) {
	if f.HiddenSize <= 0 || f.IntermediateSize <= 0 || f.Norm == nil || f.ReLU2 == nil {
		return nil, fmt.Errorf("invalid MLP fixture metadata")
	}
	ts, err := f.tensors("input", "norm_weight", "up_proj", "down_proj", "up_bias?", "down_bias?", "expected_output")
	if err != nil {
		return nil, err
	}
	// PolyReLU2 runs on [-1, 1]: fold 1/bound into up_proj.
	invR := 1.0 / f.ReLU2.Bound
	return &mlpCircuit{
		blockBase: blockBase{f: f, ts: ts},
		dModel:    f.HiddenSize, dInter: f.IntermediateSize,
		pHid: NextPow2(f.HiddenSize), pInter: NextPow2(f.IntermediateSize),
		upScaled: scaled(ts["up_proj"], invR), upBias: scaled(ts["up_bias"], invR),
	}, nil
}

func (m *mlpCircuit) mode() string  { return "poly_relu2" }
func (m *mlpCircuit) padSlots() int { return max(m.pHid, m.pInter) }

func (m *mlpCircuit) rotations() []int {
	rots := CollectBlockSumRotations(nil, m.pHid, false)
	rots = CollectMatVecRotations(rots, m.pHid, m.pInter)
	return CollectMatVecRotations(rots, m.pInter, m.pHid)
}

func (m *mlpCircuit) eval(ctx *CKKSContext, xs []*rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	x, err := ctx.Fresh(xs[0])
	if err != nil {
		return nil, err
	}
	normed, err := HomomorphicPolyRMSNorm(ctx, x, m.ts["norm_weight"], m.dModel, m.pHid, m.f.Norm)
	if err != nil {
		return nil, fmt.Errorf("MLP PolyRMSNorm: %w", err)
	}
	babies, err := ctx.BabySteps(normed, m.pHid, m.pInter)
	if err != nil {
		return nil, err
	}
	upCt, err := ctx.MatVecBSGS(babies, m.upScaled, m.dInter, m.dModel, m.pHid, m.pInter, m.upBias, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("MLP up_proj: %w", err)
	}
	actCt, err := EvalChebyshevNormalized(ctx, upCt, m.f.ReLU2.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("MLP PolyReLU2: %w", err)
	}
	if babies, err = ctx.BabySteps(actCt, m.pInter, m.pHid); err != nil {
		return nil, err
	}
	downCt, err := ctx.MatVecBSGS(babies, m.ts["down_proj"], m.dModel, m.dInter, m.pInter, m.pHid, m.ts["down_bias"], x.Scale)
	if err != nil {
		return nil, fmt.Errorf("MLP down_proj: %w", err)
	}
	out, err := ctx.AddAligned(downCt, x)
	if err != nil {
		return nil, fmt.Errorf("MLP residual: %w", err)
	}
	return []*rlwe.Ciphertext{out}, nil
}

// mambaCircuit is one single-token recurrent step of the Mamba-2 block with encrypted conv and SSM
// state: PolyRMSNorm -> in_proj -> conv1d -> PolySiLU -> PolyMamba2Decay -> h = h*dA + dt*x*B ->
// y = h.C + D*x -> GroupPolyRMSNorm(y * PolySiLU(z)) -> out_proj + residual.
// Inner channels of head h sit at innerSlot(h, p): heads of a group share one groupPad block, and
// B[g, n], C[g, n] sit at g*groupPad + n.
type mambaCircuit struct {
	blockBase
	dModel, nHeads, headDim, nGroups, dState, convK int
	dInner, headsPerGroup, groupSize, groupPad      int
	pHid, pInner                                    int
	wZ, wX, wB, wC, wDt, dtOffset                   []float64
	convW                                           [3][][]float64
	convB                                           [3][]float64
	prevVals                                        [3][][]float64
	dPacked, gnWeight, wOut                         []float64

	convPrev [3][]*rlwe.Ciphertext
	ssmPrev  []*rlwe.Ciphertext
	ssmNew   []*rlwe.Ciphertext
}

func (m *mambaCircuit) innerSlot(h, p int) int {
	return (h/m.headsPerGroup)*m.groupPad + (h%m.headsPerGroup)*m.headDim + p
}

func newMambaCircuit(f *BlockFixture) (*mambaCircuit, error) {
	m := &mambaCircuit{
		dModel: f.HiddenSize, nHeads: f.MambaNumHeads, headDim: f.MambaHeadDim,
		nGroups: f.NGroups, dState: f.SSMStateSize, convK: f.ConvKernel,
	}
	if m.dModel <= 0 || m.nHeads <= 0 || m.headDim <= 0 || m.nGroups <= 0 || m.dState <= 0 || m.convK <= 0 || m.nHeads%m.nGroups != 0 {
		return nil, fmt.Errorf("invalid Mamba-2 fixture dimensions")
	}
	if f.Norm == nil || f.ConvSiLU == nil || f.GateSiLU == nil || f.MambaDecay == nil || f.GroupNorm == nil {
		return nil, fmt.Errorf("missing Mamba-2 polynomial configs")
	}
	decay := f.MambaDecay
	if decay.Mode != "poly_selective" && decay.Mode != "static" {
		return nil, fmt.Errorf("unknown Mamba decay mode %q", decay.Mode)
	}
	ts, err := f.tensors("input", "norm_weight", "in_proj", "conv_weight", "conv_bias", "dt_bias", "D",
		"group_norm_weight", "out_proj", "conv_state", "ssm_state", "expected_output", "expected_ssm_state?")
	if err != nil {
		return nil, err
	}
	m.blockBase = blockBase{f: f, ts: ts}
	m.dInner = m.nHeads * m.headDim
	m.headsPerGroup = m.nHeads / m.nGroups
	m.groupSize = m.headsPerGroup * m.headDim
	convDim := m.dInner + 2*m.nGroups*m.dState
	m.pHid = NextPow2(m.dModel)
	m.groupPad = max(NextPow2(m.groupSize), NextPow2(m.dState))
	m.pInner = NextPow2(m.nGroups) * m.groupPad
	bcSlot := func(g, n int) int { return g*m.groupPad + n }

	inProj, convWeight, convBias := ts["in_proj"], ts["conv_weight"], ts["conv_bias"]
	if len(inProj) != (m.dInner+convDim+m.nHeads)*m.dModel || len(convWeight) != convDim*m.convK ||
		len(ts["conv_state"]) != (m.convK-1)*convDim || len(ts["ssm_state"]) != m.dInner*m.dState {
		return nil, fmt.Errorf("Mamba-2 tensor sizes do not match the fixture dimensions")
	}

	// in_proj rows are [z | x B C | dt]; repack each output into the group-aligned pInner layout.
	// z and the conv taps are scaled by 1/bound so PolySiLU runs on [-1, 1]; dt is mapped to [-1, 1].
	rowOf := func(r int) []float64 { return inProj[r*m.dModel : (r+1)*m.dModel] }
	pack := func(dst []float64, slot int, row []float64, s float64) {
		for c, w := range row {
			dst[slot*m.dModel+c] = w * s
		}
	}
	newW := func() []float64 { return make([]float64, m.pInner*m.dModel) }
	m.wZ, m.wX, m.wB, m.wC, m.wDt = newW(), newW(), newW(), newW(), newW()
	m.dtOffset = make([]float64, m.pInner)
	invGate := 1.0 / f.GateSiLU.Bound
	for h := 0; h < m.nHeads; h++ {
		for p := 0; p < m.headDim; p++ {
			ch, s := h*m.headDim+p, m.innerSlot(h, p)
			pack(m.wZ, s, rowOf(ch), invGate)
			pack(m.wX, s, rowOf(m.dInner+ch), 1)
			if decay.Mode == "poly_selective" {
				span := decay.UMax[h] - decay.UMin[h]
				pack(m.wDt, s, rowOf(m.dInner+convDim+h), 2.0/span)
				m.dtOffset[s] = (2.0*ts["dt_bias"][h] - (decay.UMax[h] + decay.UMin[h])) / span
			}
		}
	}
	for g := 0; g < m.nGroups; g++ {
		for n := 0; n < m.dState; n++ {
			gn, s := g*m.dState+n, bcSlot(g, n)
			pack(m.wB, s, rowOf(2*m.dInner+gn), 1)
			pack(m.wC, s, rowOf(2*m.dInner+m.nGroups*m.dState+gn), 1)
		}
	}

	// convPart/convSlot place conv channel ch in its x (0), B (1) or C (2) ciphertext.
	convPart := make([]int, convDim)
	convSlot := make([]int, convDim)
	for h := 0; h < m.nHeads; h++ {
		for p := 0; p < m.headDim; p++ {
			convSlot[h*m.headDim+p] = m.innerSlot(h, p)
		}
	}
	for g := 0; g < m.nGroups; g++ {
		for n := 0; n < m.dState; n++ {
			convPart[m.dInner+g*m.dState+n], convSlot[m.dInner+g*m.dState+n] = 1, bcSlot(g, n)
			convPart[m.dInner+m.nGroups*m.dState+g*m.dState+n], convSlot[m.dInner+m.nGroups*m.dState+g*m.dState+n] = 2, bcSlot(g, n)
		}
	}
	invConv := 1.0 / f.ConvSiLU.Bound
	for part := 0; part < 3; part++ {
		m.convB[part] = make([]float64, m.pInner)
		m.convW[part] = make([][]float64, m.convK)
		for k := range m.convW[part] {
			m.convW[part][k] = make([]float64, m.pInner)
		}
		m.prevVals[part] = make([][]float64, m.convK-1)
		for k := range m.prevVals[part] {
			m.prevVals[part][k] = make([]float64, m.pInner)
		}
	}
	for ch := 0; ch < convDim; ch++ {
		part, s := convPart[ch], convSlot[ch]
		m.convB[part][s] = convBias[ch] * invConv
		for k := 0; k < m.convK; k++ {
			m.convW[part][k][s] = convWeight[ch*m.convK+k] * invConv
		}
		for k := 0; k < m.convK-1; k++ {
			m.prevVals[part][k][s] = ts["conv_state"][k*convDim+ch]
		}
	}

	m.dPacked = make([]float64, m.pInner)
	m.gnWeight = make([]float64, m.pInner)
	m.wOut = make([]float64, m.dModel*m.pInner)
	for h := 0; h < m.nHeads; h++ {
		for p := 0; p < m.headDim; p++ {
			ch, s := h*m.headDim+p, m.innerSlot(h, p)
			m.dPacked[s] = ts["D"][h]
			m.gnWeight[s] = ts["group_norm_weight"][ch]
			for r := 0; r < m.dModel; r++ {
				m.wOut[r*m.pInner+s] = ts["out_proj"][r*m.dInner+ch]
			}
		}
	}
	return m, nil
}

func (m *mambaCircuit) mode() string  { return m.f.MambaDecay.Mode }
func (m *mambaCircuit) padSlots() int { return max(m.pHid, m.pInner) }

func (m *mambaCircuit) rotations() []int {
	rots := CollectBlockSumRotations(nil, m.pHid, false)
	rots = CollectMatVecRotations(rots, m.pHid, m.pInner)
	rots = CollectMatVecRotations(rots, m.pInner, m.pHid)
	return CollectBlockSumRotations(rots, m.groupPad, true)
}

// encryptState encrypts the K-1 previous conv inputs and the SSM state h[:, :, n] (one ciphertext per n).
func (m *mambaCircuit) encryptState(ctx *CKKSContext) error {
	var err error
	for part := 0; part < 3; part++ {
		m.convPrev[part] = make([]*rlwe.Ciphertext, m.convK-1)
		for k := 0; k < m.convK-1; k++ {
			if m.convPrev[part][k], err = ctx.Encrypt(TileVector(m.prevVals[part][k], m.pInner, ctx.Slots)); err != nil {
				return err
			}
		}
	}
	m.ssmPrev = make([]*rlwe.Ciphertext, m.dState)
	for n := 0; n < m.dState; n++ {
		sv := make([]float64, m.pInner)
		for h := 0; h < m.nHeads; h++ {
			for p := 0; p < m.headDim; p++ {
				sv[m.innerSlot(h, p)] = m.ts["ssm_state"][(h*m.headDim+p)*m.dState+n]
			}
		}
		if m.ssmPrev[n], err = ctx.Encrypt(TileVector(sv, m.pInner, ctx.Slots)); err != nil {
			return err
		}
	}
	return nil
}

func (m *mambaCircuit) decryptState(ctx *CKKSContext) ([]float64, error) {
	if m.ts["expected_ssm_state"] == nil {
		return nil, nil
	}
	obs := make([]float64, m.dInner*m.dState)
	for n := 0; n < m.dState; n++ {
		dec, err := ctx.Decrypt(m.ssmNew[n], m.pInner)
		if err != nil {
			return nil, err
		}
		for h := 0; h < m.nHeads; h++ {
			for p := 0; p < m.headDim; p++ {
				obs[(h*m.headDim+p)*m.dState+n] = dec[m.innerSlot(h, p)]
			}
		}
	}
	return obs, nil
}

func (m *mambaCircuit) eval(ctx *CKKSContext, xs []*rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	slots := ctx.Slots
	decay := m.f.MambaDecay
	xCt, err := ctx.Fresh(xs[0])
	if err != nil {
		return nil, err
	}
	normed, err := HomomorphicPolyRMSNorm(ctx, xCt, m.ts["norm_weight"], m.dModel, m.pHid, m.f.Norm)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 PolyRMSNorm: %w", err)
	}
	babies, err := ctx.BabySteps(normed, m.pHid, m.pInner)
	if err != nil {
		return nil, err
	}
	project := func(w, bias []float64) (*rlwe.Ciphertext, error) {
		return ctx.MatVecBSGS(babies, w, m.pInner, m.dModel, m.pHid, m.pInner, bias, ctx.Params.DefaultScale())
	}
	zNorm, err := project(m.wZ, nil)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 W_z: %w", err)
	}
	var raw [3]*rlwe.Ciphertext
	for part, w := range [3][]float64{m.wX, m.wB, m.wC} {
		if raw[part], err = project(w, nil); err != nil {
			return nil, fmt.Errorf("Mamba2 in_proj part %d: %w", part, err)
		}
	}

	// Depthwise conv over [prev_0 .. prev_{K-2}, current], tap K-1 on the current token.
	var act [3]*rlwe.Ciphertext
	for part := 0; part < 3; part++ {
		acc, err := ctx.MulPlainRescale(raw[part], TileVector(m.convW[part][m.convK-1], m.pInner, slots), ctx.Params.DefaultScale())
		if err != nil {
			return nil, err
		}
		for k := 0; k < m.convK-1; k++ {
			prev := ctx.DropTo(m.convPrev[part][k], acc.Level()+1)
			term, err := ctx.MulPlainRescale(prev, TileVector(m.convW[part][k], m.pInner, slots), ctx.Params.DefaultScale())
			if err != nil {
				return nil, err
			}
			if acc, err = ctx.AddAligned(acc, term); err != nil {
				return nil, err
			}
		}
		if err := ctx.Eval.Add(acc, TileVector(m.convB[part], m.pInner, slots), acc); err != nil {
			return nil, err
		}
		if act[part], err = EvalChebyshevNormalized(ctx, acc, m.f.ConvSiLU.ChebCoeffs); err != nil {
			return nil, fmt.Errorf("Mamba2 conv PolySiLU part %d: %w", part, err)
		}
	}
	xAct, bAct, cAct := act[0], act[1], act[2]
	zGate, err := EvalChebyshevNormalized(ctx, zNorm, m.f.GateSiLU.ChebCoeffs)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 gate PolySiLU: %w", err)
	}

	var dtX, dACt *rlwe.Ciphertext
	var dAStatic []float64
	if decay.Mode == "poly_selective" {
		uNorm, err := project(m.wDt, m.dtOffset)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 W_dt: %w", err)
		}
		headMap := make(map[int][]int, m.nHeads)
		for h := 0; h < m.nHeads; h++ {
			for base := 0; base < slots; base += m.pInner {
				for p := 0; p < m.headDim; p++ {
					headMap[h] = append(headMap[h], base+m.innerSlot(h, p))
				}
			}
		}
		dtCt, dA, err := EvalChebyshevVectorPairNormalized(ctx, uNorm, decay.DtChebCoeffs, decay.DAChebCoeffs, headMap)
		if err != nil {
			return nil, fmt.Errorf("Mamba2 PolyMamba2Decay: %w", err)
		}
		if dACt, err = ctx.Ready(dA, 2); err != nil {
			return nil, err
		}
		if dtX, err = ctx.MulRelinRescale(dtCt, xAct); err != nil {
			return nil, fmt.Errorf("Mamba2 dt*x: %w", err)
		}
	} else {
		if len(decay.StaticDt) != m.nHeads || len(decay.StaticDA) != m.nHeads {
			return nil, fmt.Errorf("static decay requires %d heads", m.nHeads)
		}
		dtP := make([]float64, m.pInner)
		dAP := make([]float64, m.pInner)
		for h := 0; h < m.nHeads; h++ {
			for p := 0; p < m.headDim; p++ {
				dtP[m.innerSlot(h, p)] = decay.StaticDt[h]
				dAP[m.innerSlot(h, p)] = decay.StaticDA[h]
			}
		}
		dAStatic = TileVector(dAP, m.pInner, slots)
		if dtX, err = ctx.MulPlainRescale(xAct, TileVector(dtP, m.pInner, slots), ctx.Params.DefaultScale()); err != nil {
			return nil, fmt.Errorf("Mamba2 dt*x: %w", err)
		}
	}
	// The per-n loop below must not refresh: refresh its shared inputs to the depth it spends.
	if dtX, err = ctx.Ready(dtX, 2); err != nil {
		return nil, err
	}
	if bAct, err = ctx.Ready(bAct, 3); err != nil {
		return nil, err
	}
	if cAct, err = ctx.Ready(cAct, 2); err != nil {
		return nil, err
	}

	// Rotating B (or C) left by n brings B[g, n] to the group head, where a mask and a
	// replication spread it over the group.
	shifted := [2][]*rlwe.Ciphertext{make([]*rlwe.Ciphertext, m.dState), make([]*rlwe.Ciphertext, m.dState)}
	for i, src := range []*rlwe.Ciphertext{bAct, cAct} {
		shifted[i][0] = src
		for n := 1; n < m.dState; n++ {
			if shifted[i][n], err = ctx.RotateLeft(shifted[i][n-1], 1); err != nil {
				return nil, err
			}
		}
	}
	headMask := make([]float64, slots)
	for base := 0; base < slots; base += m.pInner {
		for g := 0; g < m.nGroups; g++ {
			headMask[base+g*m.groupPad] = 1
		}
	}
	m.ssmNew = make([]*rlwe.Ciphertext, m.dState)
	contrib := make([]*rlwe.Ciphertext, m.dState)
	err = ctx.ParallelFor(m.dState, func(n int, w *CKKSContext) error {
		var rep [2]*rlwe.Ciphertext
		for i := range rep {
			masked, err := w.MulPlainRescale(shifted[i][n], headMask, w.Params.DefaultScale())
			if err != nil {
				return err
			}
			if rep[i], err = w.ReplicateWithinBlock(masked, m.groupPad); err != nil {
				return err
			}
		}
		dBx, err := w.MulRelinRescale(dtX, rep[0])
		if err != nil {
			return fmt.Errorf("dt*x*B[%d]: %w", n, err)
		}
		var decayed *rlwe.Ciphertext
		if decay.Mode == "poly_selective" {
			decayed, err = w.MulRelinRescale(m.ssmPrev[n], dACt)
		} else {
			decayed, err = w.MulPlainRescale(w.DropTo(m.ssmPrev[n], dBx.Level()+1), dAStatic, dBx.Scale)
		}
		if err != nil {
			return fmt.Errorf("state*dA[%d]: %w", n, err)
		}
		if m.ssmNew[n], err = w.AddAligned(decayed, dBx); err != nil {
			return fmt.Errorf("state[%d]: %w", n, err)
		}
		if contrib[n], err = w.MulRelinRescale(m.ssmNew[n], rep[1]); err != nil {
			return fmt.Errorf("state*C[%d]: %w", n, err)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("Mamba2 recurrence: %w", err)
	}
	hC := contrib[0]
	for n := 1; n < m.dState; n++ {
		if hC, err = ctx.AddAligned(hC, contrib[n]); err != nil {
			return nil, fmt.Errorf("Mamba2 h.C[%d]: %w", n, err)
		}
	}
	dX, err := ctx.MulPlainRescale(xAct, TileVector(m.dPacked, m.pInner, slots), ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("Mamba2 D*x: %w", err)
	}
	yAcc, err := ctx.AddAligned(dX, hC)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 y: %w", err)
	}

	// norm_before_gate=False: normalize y * PolySiLU(z).
	gCt, err := ctx.MulRelinRescale(yAcc, zGate)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 gate: %w", err)
	}
	normedG, err := HomomorphicGroupPolyRMSNorm(ctx, gCt, m.gnWeight, m.nGroups, m.groupSize, m.groupPad, m.f.GroupNorm)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 GroupPolyRMSNorm: %w", err)
	}
	if babies, err = ctx.BabySteps(normedG, m.pInner, m.pHid); err != nil {
		return nil, err
	}
	branch, err := ctx.MatVecBSGS(babies, m.wOut, m.dModel, m.pInner, m.pInner, m.pHid, nil, xCt.Scale)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 out_proj: %w", err)
	}
	out, err := ctx.AddAligned(branch, xCt)
	if err != nil {
		return nil, fmt.Errorf("Mamba2 residual: %w", err)
	}
	return []*rlwe.Ciphertext{out}, nil
}

// attentionCircuit is causal NoPE polynomial attention over SeqLen tokens:
// PolyRMSNorm -> Q/K/V -> s = scaling * q.k -> w = p(s - m) -> out = (sum w V) * q(sum w) -> o_proj + residual.
// Head h occupies slots [h*dPad, h*dPad+headDim).
type attentionCircuit struct {
	blockBase
	dModel, nHeads, headDim, seqLen, dPad, pHid, pAttn int
	wQ, wK, wV, wO                                     []float64
}

func newAttentionCircuit(f *BlockFixture) (*attentionCircuit, error) {
	a := &attentionCircuit{dModel: f.HiddenSize, nHeads: f.NumAttentionHeads, headDim: f.HeadDim, seqLen: f.SeqLen}
	nKV := f.NumKeyValueHeads
	if a.dModel <= 0 || a.nHeads <= 0 || nKV <= 0 || a.headDim <= 0 || a.seqLen <= 0 || a.nHeads%nKV != 0 {
		return nil, fmt.Errorf("invalid Attention fixture dimensions")
	}
	if f.Norm == nil || f.Attn == nil || f.AttentionScaling <= 0 {
		return nil, fmt.Errorf("attention fixture needs norm, attn and attention_scaling")
	}
	cfg := f.Attn
	if len(cfg.ShiftM) != a.nHeads || len(cfg.InvSumMin) != a.nHeads || len(cfg.InvSumMax) != a.nHeads || len(cfg.InvChebCoeffs) != a.nHeads {
		return nil, fmt.Errorf("attention config needs %d per-head entries", a.nHeads)
	}
	ts, err := f.tensors("input", "norm_weight", "q_proj", "k_proj", "v_proj", "o_proj", "expected_output")
	if err != nil {
		return nil, err
	}
	a.blockBase = blockBase{f: f, ts: ts, phaseS: map[string]float64{}}
	kvRepeat := a.nHeads / nKV
	a.pHid = NextPow2(a.dModel)
	a.dPad = NextPow2(a.headDim)
	a.pAttn = NextPow2(a.nHeads) * a.dPad
	a.wQ = make([]float64, a.pAttn*a.dModel)
	a.wK = make([]float64, a.pAttn*a.dModel)
	a.wV = make([]float64, a.pAttn*a.dModel)
	a.wO = make([]float64, a.dModel*a.pAttn)
	nQ := a.nHeads * a.headDim
	for h := 0; h < a.nHeads; h++ {
		kvH := h / kvRepeat
		for d := 0; d < a.headDim; d++ {
			s := h*a.dPad + d
			for c := 0; c < a.dModel; c++ {
				a.wQ[s*a.dModel+c] = ts["q_proj"][(h*a.headDim+d)*a.dModel+c] * f.AttentionScaling
				a.wK[s*a.dModel+c] = ts["k_proj"][(kvH*a.headDim+d)*a.dModel+c]
				a.wV[s*a.dModel+c] = ts["v_proj"][(kvH*a.headDim+d)*a.dModel+c]
			}
			for r := 0; r < a.dModel; r++ {
				a.wO[r*a.pAttn+s] = ts["o_proj"][r*nQ+h*a.headDim+d]
			}
		}
	}
	return a, nil
}

func (a *attentionCircuit) mode() string  { return a.f.Attn.Mode }
func (a *attentionCircuit) padSlots() int { return max(a.pHid, a.pAttn) }

func (a *attentionCircuit) rotations() []int {
	rots := CollectBlockSumRotations(nil, a.pHid, false)
	rots = CollectMatVecRotations(rots, a.pHid, a.pAttn)
	rots = CollectMatVecRotations(rots, a.pAttn, a.pHid)
	return CollectBlockSumRotations(rots, a.dPad, true)
}

// eval records phase times: projections per token, score pairs (i, j <= i), and the per-token
// normalization and o_proj, so a decode-step cost at another context length can be derived.
func (a *attentionCircuit) eval(ctx *CKKSContext, xs []*rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	cfg := a.f.Attn
	slots := ctx.Slots
	if len(xs) != a.seqLen {
		return nil, fmt.Errorf("attention expects %d tokens, got %d", a.seqLen, len(xs))
	}
	// Score s - m_h is mapped from [-B, 0] to [-1, 1] at each head's first slot, then spread over the head.
	B := cfg.LogitRangeB
	scoreScale := make([]float64, slots)
	scoreOffset := make([]float64, slots)
	invScale := make([]float64, slots)
	invOffset := make([]float64, slots)
	headSlots := make(map[int][]int, a.nHeads)
	for base := 0; base < slots; base += a.pAttn {
		for h := 0; h < a.nHeads; h++ {
			zSpan := cfg.InvSumMax[h] - cfg.InvSumMin[h]
			if zSpan <= 0 {
				return nil, fmt.Errorf("invalid inv_sum interval for head %d", h)
			}
			scoreScale[base+h*a.dPad] = 2.0 / B
			for d := 0; d < a.dPad; d++ {
				i := base + h*a.dPad + d
				scoreOffset[i] = (B - 2.0*cfg.ShiftM[h]) / B
				invScale[i] = 2.0 / zSpan
				invOffset[i] = -(cfg.InvSumMax[h] + cfg.InvSumMin[h]) / zSpan
				if d < a.headDim {
					headSlots[h] = append(headSlots[h], i)
				}
			}
		}
	}

	type mark struct {
		at    time.Time
		boots RefreshStats
		ops   OpCounts
	}
	now := func() mark { return mark{time.Now(), ctx.RefreshStats(), ctx.OpCounts()} }
	phase := func(name string, from mark) {
		a.phaseS[name+"_s"] = time.Since(from.at).Seconds()
		a.phaseS[name+"_bootstraps"] = float64(ctx.RefreshStats().Bootstraps - from.boots.Bootstraps)
		d := ctx.OpCounts().Sub(from.ops)
		for k, v := range map[string]int64{"rotations": d.Rotations, "ct_muls": d.CtMuls, "pt_muls": d.PtMuls,
			"const_muls": d.ConstMuls, "rescales": d.Rescales, "encodes": d.Encodes} {
			a.phaseS[name+"_"+k] = float64(v)
		}
	}
	from := now()
	xFresh := make([]*rlwe.Ciphertext, a.seqLen)
	qCts := make([]*rlwe.Ciphertext, a.seqLen)
	kCts := make([]*rlwe.Ciphertext, a.seqLen)
	vCts := make([]*rlwe.Ciphertext, a.seqLen)
	// A pair spends q.k, the score scale, the exp polynomial and w*V.
	pairDepth := ChebDepth(len(cfg.ExpChebCoeffs)-1) + 3
	for i := 0; i < a.seqLen; i++ {
		var err error
		if xFresh[i], err = ctx.Fresh(xs[i]); err != nil {
			return nil, err
		}
		normed, err := HomomorphicPolyRMSNorm(ctx, xFresh[i], a.ts["norm_weight"], a.dModel, a.pHid, a.f.Norm)
		if err != nil {
			return nil, fmt.Errorf("Attn token %d PolyRMSNorm: %w", i, err)
		}
		babies, err := ctx.BabySteps(normed, a.pHid, a.pAttn)
		if err != nil {
			return nil, err
		}
		for _, p := range []struct {
			w    []float64
			dst  []*rlwe.Ciphertext
			need int
		}{{a.wQ, qCts, pairDepth}, {a.wK, kCts, pairDepth}, {a.wV, vCts, 1}} {
			ct, err := ctx.MatVecBSGS(babies, p.w, a.pAttn, a.dModel, a.pHid, a.pAttn, nil, ctx.Params.DefaultScale())
			if err != nil {
				return nil, fmt.Errorf("Attn token %d projection: %w", i, err)
			}
			if p.dst[i], err = ctx.Ready(ct, p.need); err != nil {
				return nil, err
			}
		}
	}
	phase("project", from)

	from = now()
	type pair struct{ i, j int }
	var pairs []pair
	for i := 0; i < a.seqLen; i++ {
		for j := 0; j <= i; j++ {
			pairs = append(pairs, pair{i, j})
		}
	}
	weights := make([]*rlwe.Ciphertext, len(pairs))
	weighted := make([]*rlwe.Ciphertext, len(pairs))
	err := ctx.ParallelFor(len(pairs), func(k int, w *CKKSContext) error {
		i, j := pairs[k].i, pairs[k].j
		prod, err := w.MulRelinRescale(qCts[i], kCts[j])
		if err != nil {
			return fmt.Errorf("Q[%d]*K[%d]: %w", i, j, err)
		}
		headSum, err := w.SumWithinBlocks(prod, a.dPad)
		if err != nil {
			return err
		}
		masked, err := w.MulPlainRescale(headSum, scoreScale, w.Params.DefaultScale())
		if err != nil {
			return err
		}
		t, err := w.ReplicateWithinBlock(masked, a.dPad)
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
	phase("pairs", from)
	a.phaseS["pairs"] = float64(len(pairs))
	a.phaseS["tokens"] = float64(a.seqLen)

	from = now()
	outCts := make([]*rlwe.Ciphertext, a.seqLen)
	k := 0
	for i := 0; i < a.seqLen; i++ {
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
		babies, err := ctx.BabySteps(ctxOut, a.pAttn, a.pHid)
		if err != nil {
			return nil, err
		}
		branch, err := ctx.MatVecBSGS(babies, a.wO, a.dModel, a.pAttn, a.pAttn, a.pHid, nil, xFresh[i].Scale)
		if err != nil {
			return nil, fmt.Errorf("Attn o_proj(%d): %w", i, err)
		}
		if outCts[i], err = ctx.AddAligned(branch, xFresh[i]); err != nil {
			return nil, fmt.Errorf("Attn residual(%d): %w", i, err)
		}
	}
	phase("finalize", from)
	return outCts, nil
}
