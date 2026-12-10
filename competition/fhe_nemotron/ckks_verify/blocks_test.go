package main

import (
	"math"
	"math/rand"
	"testing"
)

// fitChebyshev1D interpolates fn on [lo, hi] at the deg+1 Chebyshev-Gauss nodes
// (schema.py's fit_chebyshev_1d with oversample=1).
func fitChebyshev1D(fn func(float64) float64, lo, hi float64, deg int) []float64 {
	n := deg + 1
	vals := make([]float64, n)
	mid := 0.5 * (hi + lo)
	half := 0.5 * (hi - lo)
	for j := 0; j < n; j++ {
		theta := math.Pi * (float64(j) + 0.5) / float64(n)
		x := mid + half*math.Cos(theta)
		vals[j] = fn(x)
	}
	coeffs := make([]float64, n)
	for k := 0; k < n; k++ {
		var sum float64
		for j := 0; j < n; j++ {
			theta := math.Pi * (float64(j) + 0.5) / float64(n)
			sum += vals[j] * math.Cos(float64(k)*theta)
		}
		scale := 2.0 / float64(n)
		if k == 0 {
			scale = 1.0 / float64(n)
		}
		coeffs[k] = scale * sum
	}
	return coeffs
}

func makeRandVec(rng *rand.Rand, n int, scale float64) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = rng.NormFloat64() * scale
	}
	return v
}

func matVecPlain(W []float64, dOut, dIn int, x []float64) []float64 {
	y := make([]float64, dOut)
	for r := 0; r < dOut; r++ {
		var acc float64
		row := W[r*dIn : (r+1)*dIn]
		for c := 0; c < dIn; c++ {
			acc += row[c] * x[c]
		}
		y[r] = acc
	}
	return y
}

func rmsNormPlain(x, gain []float64, cfg *NormConfig) []float64 {
	var sq float64
	for _, v := range x {
		sq += v * v
	}
	v := sq/float64(len(x)) + cfg.Eps
	inv := EvalChebyshevPlain(v, cfg.VMin, cfg.VMax, cfg.ChebCoeffs)
	out := make([]float64, len(x))
	for i := range x {
		out[i] = gain[i] * x[i] * inv
	}
	return out
}

func TestSecurityProfiles128Bit(t *testing.T) {
	profiles := []struct {
		name      ProfileName
		wantLogN  int
		wantSlots int
	}{
		{ProfileFast14, 14, 8192},
		{ProfileFast15, 15, 16384},
		{ProfileFull16, 16, 32768},
	}
	for _, tc := range profiles {
		params, spec, err := NewParametersForProfile(tc.name)
		if err != nil {
			t.Fatalf("profile %s failed: %v", tc.name, err)
		}
		if spec.SecurityBits != 128 {
			t.Fatalf("profile %s security_bits=%d, want 128", tc.name, spec.SecurityBits)
		}
		if params.LogN() != tc.wantLogN || params.MaxSlots() != tc.wantSlots {
			t.Fatalf("profile %s got LogN=%d MaxSlots=%d, want %d/%d", tc.name, params.LogN(), params.MaxSlots(), tc.wantLogN, tc.wantSlots)
		}
		if spec.LogQP > spec.Max128BitLogQP+0.5 {
			t.Fatalf("profile %s LogQP=%.2f exceeds 128-bit bound %.2f", tc.name, spec.LogQP, spec.Max128BitLogQP)
		}
		t.Logf("profile=%-6s LogN=%d N=%5d MaxLevel=%2d LogScale=%2d LogQP=%.2f/%.0f",
			spec.Profile, spec.LogN, spec.RingDegree, spec.MaxLevel, spec.LogDefaultScale, spec.LogQP, spec.Max128BitLogQP)
	}
	if _, _, err := NewParametersForProfile("nope"); err == nil {
		t.Fatal("unknown profile accepted")
	}
	params, spec, err := NewParametersForProfile(ProfileBoot16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewBootstrappingParameters(params, &spec, 14); err != nil {
		t.Fatal(err)
	}
	t.Logf("profile=boot16 residual MaxLevel=%d LogQP=%.2f bootstrapping LogQP=%.2f/%.0f depth=%d ephemeral_h=%d",
		spec.MaxLevel, spec.LogQP, spec.BootLogQP, spec.Max128BitLogQP, spec.BootDepth, spec.EphemeralSecretWeight)
	if spec.BootLogQP > spec.Max128BitLogQP || spec.MaxLevel != 12 {
		t.Fatalf("boot16 bootstrapping LogQP=%.2f (bound %.0f), residual levels %d", spec.BootLogQP, spec.Max128BitLogQP, spec.MaxLevel)
	}
}

func TestChebyshevPolynomialParity(t *testing.T) {
	slots := 64
	ctx, err := NewCKKSContext(ProfileFast15, slots, nil, 1)
	if err != nil {
		t.Fatal(err)
	}

	// Single polynomial tests for degrees 3, 4, 6, 7, 15 on arbitrary [lo, hi].
	for _, tc := range []struct {
		name string
		deg  int
		lo   float64
		hi   float64
		fn   func(float64) float64
	}{
		{"relu2_d3", 3, -6, 6, func(u float64) float64 {
			if u > 0 {
				return u * u
			}
			return 0
		}},
		{"silu_d4", 4, -6, 6, func(u float64) float64 { return u / (1 + math.Exp(-u)) }},
		{"silu_d6", 6, -6, 6, func(u float64) float64 { return u / (1 + math.Exp(-u)) }},
		{"rsqrt_d7", 7, 0.2, 1.6, func(v float64) float64 { return 1.0 / math.Sqrt(v) }},
		{"exp_d15", 15, -12, 0, math.Exp},
	} {
		coeffs := fitChebyshev1D(tc.fn, tc.lo, tc.hi, tc.deg)
		xs := make([]float64, slots)
		want := make([]float64, slots)
		for i := 0; i < slots; i++ {
			frac := float64(i) / float64(slots-1)
			xs[i] = tc.lo + frac*(tc.hi-tc.lo)
			want[i] = EvalChebyshevPlain(xs[i], tc.lo, tc.hi, coeffs)
		}
		ct, err := ctx.Encrypt(xs)
		if err != nil {
			t.Fatal(err)
		}
		outCt, err := EvalChebyshev(ctx, ct, tc.lo, tc.hi, coeffs)
		if err != nil {
			t.Fatalf("%s eval failed: %v", tc.name, err)
		}
		got, err := ctx.Decrypt(outCt, slots)
		if err != nil {
			t.Fatal(err)
		}
		maxAbs, rmse, _, err := ComputeErrorMetrics(got, want)
		if err != nil {
			t.Fatal(err)
		}
		peak := 1.0
		for _, w := range want {
			peak = math.Max(peak, math.Abs(w))
		}
		t.Logf("%s: max_abs=%.3e rmse=%.3e peak=%.3g level_after=%d", tc.name, maxAbs, rmse, peak, outCt.Level())
		// fast15 encodes at scale 2^31, so the error grows with the output magnitude.
		if maxAbs >= 1e-5*peak {
			t.Fatalf("%s max_abs=%.3e >= 1e-5 * peak %.3g", tc.name, maxAbs, peak)
		}
	}

	// Per-head PolynomialVectorPair test (shared PowerBasis for Q_h & P_h, deg=7).
	nHeads := 4
	perHead := slots / nHeads
	uMin := []float64{-2.0, -1.5, -3.0, -1.0}
	uMax := []float64{1.0, 2.0, 0.5, 1.5}
	aVals := []float64{-1.2, -0.8, -2.0, -0.5}

	dtPolys := make([][]float64, nHeads)
	dAPolys := make([][]float64, nHeads)
	mapping := make(map[int][]int, nHeads)
	tIn := make([]float64, slots)
	wantDt := make([]float64, slots)
	wantDA := make([]float64, slots)

	for h := 0; h < nHeads; h++ {
		ah := aVals[h]
		dtFn := func(u float64) float64 {
			sp := math.Log1p(math.Exp(u))
			return math.Max(0.001, math.Min(0.1, sp))
		}
		dAFn := func(u float64) float64 { return math.Exp(ah * dtFn(u)) }
		dtPolys[h] = fitChebyshev1D(dtFn, uMin[h], uMax[h], 7)
		dAPolys[h] = fitChebyshev1D(dAFn, uMin[h], uMax[h], 7)
		for j := 0; j < perHead; j++ {
			s := h*perHead + j
			mapping[h] = append(mapping[h], s)
			u := uMin[h] + (float64(j)+0.5)/float64(perHead)*(uMax[h]-uMin[h])
			tIn[s] = (2.0*u - (uMax[h] + uMin[h])) / (uMax[h] - uMin[h])
			wantDt[s] = EvalChebyshevPlain(u, uMin[h], uMax[h], dtPolys[h])
			wantDA[s] = EvalChebyshevPlain(u, uMin[h], uMax[h], dAPolys[h])
		}
	}
	tCt, err := ctx.Encrypt(tIn)
	if err != nil {
		t.Fatal(err)
	}
	dtCt, dACt, err := EvalChebyshevVectorPairNormalized(ctx, tCt, dtPolys, dAPolys, mapping)
	if err != nil {
		t.Fatalf("pair eval failed: %v", err)
	}
	gotDt, _ := ctx.Decrypt(dtCt, slots)
	gotDA, _ := ctx.Decrypt(dACt, slots)
	errDt, _, _, _ := ComputeErrorMetrics(gotDt, wantDt)
	errDA, _, _, _ := ComputeErrorMetrics(gotDA, wantDA)
	t.Logf("PolyVectorPair(deg=7): dt_max_abs=%.3e dA_max_abs=%.3e", errDt, errDA)
	if errDt >= 1e-5 || errDA >= 1e-5 {
		t.Fatalf("PolyVectorPair error too large: dt=%.3e dA=%.3e", errDt, errDA)
	}
}

func TestMatVecBSGSAllShapes(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cases := []struct {
		name  string
		dIn   int
		dOut  int
		slots int
	}{
		{"square_32", 32, 32, 32},
		{"expand_24_to_96", 24, 96, 128},
		{"contract_96_to_24", 96, 24, 128},
		{"tiled_16_to_32_in_64", 16, 32, 64},
	}
	for _, tc := range cases {
		inPad := NextPow2(tc.dIn)
		outPad := NextPow2(tc.dOut)
		rots := CollectMatVecRotations(nil, inPad, outPad)
		ctx, err := NewCKKSContext(ProfileFast14, tc.slots, rots, 3)
		if err != nil {
			t.Fatal(err)
		}
		x := makeRandVec(rng, tc.dIn, 0.5)
		W := makeRandVec(rng, tc.dOut*tc.dIn, 0.25)
		bias := makeRandVec(rng, tc.dOut, 0.1)
		want := matVecPlain(W, tc.dOut, tc.dIn, x)
		for i := range want {
			want[i] += bias[i]
		}
		ct, err := ctx.Encrypt(TileVector(x, inPad, tc.slots))
		if err != nil {
			t.Fatal(err)
		}
		babies, err := ctx.BabySteps(ct, inPad, outPad)
		if err != nil {
			t.Fatal(err)
		}
		outCt, err := ctx.MatVecBSGS(babies, W, tc.dOut, tc.dIn, inPad, outPad, bias, ctx.Params.DefaultScale())
		if err != nil {
			t.Fatalf("%s MatVecBSGS failed: %v", tc.name, err)
		}
		gotFull, err := ctx.Decrypt(outCt, tc.slots)
		if err != nil {
			t.Fatal(err)
		}
		// Check EVERY periodic tile copy matches want AND padding slots are ~0!
		wantTiled := TileVector(want, outPad, tc.slots)
		maxAbs, rmse, _, err := ComputeErrorMetrics(gotFull, wantTiled)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: max_abs=%.3e rmse=%.3e", tc.name, maxAbs, rmse)
		// fast14 encodes at scale 2^28 (about 4e-9) and a diagonal sum adds dIn such errors.
		if maxAbs >= 5e-5 {
			t.Fatalf("%s max_abs=%.3e >= 5e-5", tc.name, maxAbs)
		}
	}
}

// buildSyntheticMLPFixture uses x as the input, or a random one when x is nil.
func buildSyntheticMLPFixture(seed int64, x []float64, dModel, dInter, normDeg, reluDeg int) *BlockFixture {
	rng := rand.New(rand.NewSource(seed))
	if x == nil {
		x = makeRandVec(rng, dModel, 0.7)
	}
	normW := make([]float64, dModel)
	for i := range normW {
		normW[i] = 0.8 + 0.4*rng.Float64()
	}
	upProj := makeRandVec(rng, dInter*dModel, 0.35/math.Sqrt(float64(dModel)))
	downProj := makeRandVec(rng, dModel*dInter, 0.35/math.Sqrt(float64(dInter)))

	var sq float64
	for _, v := range x {
		sq += v * v
	}
	vTrue := sq/float64(dModel) + 1e-5
	vMin, vMax := 0.4*vTrue, 2.2*vTrue
	normCfg := &NormConfig{
		Deg:        normDeg,
		VMin:       vMin,
		VMax:       vMax,
		Eps:        1e-5,
		ChebCoeffs: fitChebyshev1D(func(v float64) float64 { return 1.0 / math.Sqrt(v) }, vMin, vMax, normDeg),
	}
	reluCfg := &ActPolyConfig{
		Deg:   reluDeg,
		Bound: 6.0,
		ChebCoeffs: fitChebyshev1D(func(u float64) float64 {
			if u > 0 {
				return u * u
			}
			return 0
		}, -6.0, 6.0, reluDeg),
	}

	// Exact polynomial reference forward
	normed := rmsNormPlain(x, normW, normCfg)
	up := matVecPlain(upProj, dInter, dModel, normed)
	act := make([]float64, dInter)
	for i, u := range up {
		act[i] = EvalChebyshevPlain(u, -reluCfg.Bound, reluCfg.Bound, reluCfg.ChebCoeffs)
	}
	down := matVecPlain(downProj, dModel, dInter, act)
	out := make([]float64, dModel)
	for i := range out {
		out[i] = down[i] + x[i]
	}

	return &BlockFixture{
		SchemaVersion:    1,
		BlockName:        "synthetic_layer_1_mlp",
		BlockType:        "mlp",
		LayerIndex:       1,
		Preset:           "medium",
		HiddenSize:       dModel,
		IntermediateSize: dInter,
		Norm:             normCfg,
		ReLU2:            reluCfg,
		FixtureSHA256:    "synthetic-mlp-test",
		Tensors: map[string]TensorRef{
			"input":           {Shape: []int{dModel}, Length: dModel, Inline: x},
			"norm_weight":     {Shape: []int{dModel}, Length: dModel, Inline: normW},
			"up_proj":         {Shape: []int{dInter, dModel}, Length: dInter * dModel, Inline: upProj},
			"down_proj":       {Shape: []int{dModel, dInter}, Length: dModel * dInter, Inline: downProj},
			"expected_output": {Shape: []int{dModel}, Length: dModel, Inline: out},
		},
	}
}

func buildSyntheticMambaFixture(seed int64, mode string) *BlockFixture {
	rng := rand.New(rand.NewSource(seed))
	dModel := 24 // non-power-of-two exercises padding!
	nHeads := 4
	headDim := 4
	nGroups := 2
	dState := 4
	convK := 4
	dInner := nHeads * headDim
	headsPerGroup := nHeads / nGroups
	groupSize := headsPerGroup * headDim
	convDim := dInner + 2*nGroups*dState

	x := makeRandVec(rng, dModel, 0.6)
	normW := make([]float64, dModel)
	for i := range normW {
		normW[i] = 0.8 + 0.4*rng.Float64()
	}
	inProj := makeRandVec(rng, (dInner+convDim+nHeads)*dModel, 0.3/math.Sqrt(float64(dModel)))
	convW := makeRandVec(rng, convDim*convK, 0.35)
	convB := makeRandVec(rng, convDim, 0.05)
	dtBias := makeRandVec(rng, nHeads, 0.4)
	aLog := makeRandVec(rng, nHeads, 0.3)
	dSkip := makeRandVec(rng, nHeads, 0.5)
	gnW := make([]float64, dInner)
	for i := range gnW {
		gnW[i] = 0.8 + 0.4*rng.Float64()
	}
	outProj := makeRandVec(rng, dModel*dInner, 0.3/math.Sqrt(float64(dInner)))
	convState := makeRandVec(rng, (convK-1)*convDim, 0.3)
	ssmState := makeRandVec(rng, nHeads*headDim*dState, 0.25)

	var sq float64
	for _, v := range x {
		sq += v * v
	}
	vTrue := sq/float64(dModel) + 1e-5
	normCfg := &NormConfig{
		Deg:        7,
		VMin:       0.4 * vTrue,
		VMax:       2.2 * vTrue,
		Eps:        1e-5,
		ChebCoeffs: fitChebyshev1D(func(v float64) float64 { return 1.0 / math.Sqrt(v) }, 0.4*vTrue, 2.2*vTrue, 7),
	}
	siluFn := func(u float64) float64 { return u / (1.0 + math.Exp(-u)) }
	convSiLU := &ActPolyConfig{Deg: 4, Bound: 6.0, ChebCoeffs: fitChebyshev1D(siluFn, -6.0, 6.0, 4)}
	gateSiLU := &ActPolyConfig{Deg: 4, Bound: 6.0, ChebCoeffs: fitChebyshev1D(siluFn, -6.0, 6.0, 4)}

	// Forward reference step
	normed := rmsNormPlain(x, normW, normCfg)
	proj := matVecPlain(inProj, dInner+convDim+nHeads, dModel, normed)
	zRaw := proj[:dInner]
	xbcCur := proj[dInner : dInner+convDim]
	dtRaw := proj[dInner+convDim:]

	// conv1d
	convOut := make([]float64, convDim)
	for ch := 0; ch < convDim; ch++ {
		acc := convB[ch]
		for k := 0; k < convK-1; k++ {
			acc += convW[ch*convK+k] * convState[k*convDim+ch]
		}
		acc += convW[ch*convK+(convK-1)] * xbcCur[ch]
		convOut[ch] = acc
	}
	convAct := make([]float64, convDim)
	for i, v := range convOut {
		convAct[i] = EvalChebyshevPlain(v, -convSiLU.Bound, convSiLU.Bound, convSiLU.ChebCoeffs)
	}
	zGate := make([]float64, dInner)
	for i, v := range zRaw {
		zGate[i] = EvalChebyshevPlain(v, -gateSiLU.Bound, gateSiLU.Bound, gateSiLU.ChebCoeffs)
	}
	xAct := convAct[:dInner]
	bAct := convAct[dInner : dInner+nGroups*dState]
	cAct := convAct[dInner+nGroups*dState:]

	// Decay
	decayCfg := &MambaDecayConfig{Mode: mode, Deg: 7}
	dtVals := make([]float64, nHeads)
	dAVals := make([]float64, nHeads)
	if mode == "poly_selective" {
		decayCfg.UMin = make([]float64, nHeads)
		decayCfg.UMax = make([]float64, nHeads)
		decayCfg.DtChebCoeffs = make([][]float64, nHeads)
		decayCfg.DAChebCoeffs = make([][]float64, nHeads)
		for h := 0; h < nHeads; h++ {
			u := dtRaw[h] + dtBias[h]
			lo, hi := u-1.5, u+1.5
			decayCfg.UMin[h], decayCfg.UMax[h] = lo, hi
			ah := -math.Exp(aLog[h])
			dtFn := func(t float64) float64 {
				return math.Max(0.001, math.Min(0.1, math.Log1p(math.Exp(t))))
			}
			dAFn := func(t float64) float64 { return math.Exp(ah * dtFn(t)) }
			decayCfg.DtChebCoeffs[h] = fitChebyshev1D(dtFn, lo, hi, 7)
			decayCfg.DAChebCoeffs[h] = fitChebyshev1D(dAFn, lo, hi, 7)
			dtVals[h] = EvalChebyshevPlain(u, lo, hi, decayCfg.DtChebCoeffs[h])
			dAVals[h] = EvalChebyshevPlain(u, lo, hi, decayCfg.DAChebCoeffs[h])
		}
	} else {
		decayCfg.StaticDt = make([]float64, nHeads)
		decayCfg.StaticDA = make([]float64, nHeads)
		for h := 0; h < nHeads; h++ {
			ah := -math.Exp(aLog[h])
			dt := math.Max(0.001, math.Min(0.1, math.Log1p(math.Exp(dtBias[h]))))
			decayCfg.StaticDt[h] = dt
			decayCfg.StaticDA[h] = math.Exp(ah * dt)
			dtVals[h] = dt
			dAVals[h] = decayCfg.StaticDA[h]
		}
	}

	// SSM recurrence
	newState := make([]float64, nHeads*headDim*dState)
	y := make([]float64, dInner)
	for h := 0; h < nHeads; h++ {
		g := h / headsPerGroup
		for p := 0; p < headDim; p++ {
			ch := h*headDim + p
			yAcc := dSkip[h] * xAct[ch]
			for n := 0; n < dState; n++ {
				idx := ch*dState + n
				st := ssmState[idx]*dAVals[h] + dtVals[h]*bAct[g*dState+n]*xAct[ch]
				newState[idx] = st
				yAcc += st * cAct[g*dState+n]
			}
			y[ch] = yAcc
		}
	}

	// Gate BEFORE groupwise PolyRMSNorm
	gated := make([]float64, dInner)
	for i := range gated {
		gated[i] = y[i] * zGate[i]
	}
	gnCfg := &GroupNormConfig{
		Deg:        7,
		Eps:        1e-5,
		VMin:       make([]float64, nGroups),
		VMax:       make([]float64, nGroups),
		ChebCoeffs: make([][]float64, nGroups),
	}
	normedG := make([]float64, dInner)
	for g := 0; g < nGroups; g++ {
		var gSq float64
		for j := 0; j < groupSize; j++ {
			val := gated[g*groupSize+j]
			gSq += val * val
		}
		vg := gSq/float64(groupSize) + gnCfg.Eps
		lo, hi := 0.4*vg, 2.2*vg
		gnCfg.VMin[g], gnCfg.VMax[g] = lo, hi
		gnCfg.ChebCoeffs[g] = fitChebyshev1D(func(v float64) float64 { return 1.0 / math.Sqrt(v) }, lo, hi, 7)
		inv := EvalChebyshevPlain(vg, lo, hi, gnCfg.ChebCoeffs[g])
		for j := 0; j < groupSize; j++ {
			idx := g*groupSize + j
			normedG[idx] = gnW[idx] * gated[idx] * inv
		}
	}

	branch := matVecPlain(outProj, dModel, dInner, normedG)
	out := make([]float64, dModel)
	for i := range out {
		out[i] = branch[i] + x[i]
	}

	return &BlockFixture{
		SchemaVersion: 1,
		BlockName:     "synthetic_layer_0_mamba_" + mode,
		BlockType:     "mamba",
		LayerIndex:    0,
		Preset:        "medium",
		HiddenSize:    dModel,
		MambaNumHeads: nHeads,
		MambaHeadDim:  headDim,
		NGroups:       nGroups,
		SSMStateSize:  dState,
		ConvKernel:    convK,
		Norm:          normCfg,
		ConvSiLU:      convSiLU,
		GateSiLU:      gateSiLU,
		MambaDecay:    decayCfg,
		GroupNorm:     gnCfg,
		FixtureSHA256: "synthetic-mamba-" + mode,
		Tensors: map[string]TensorRef{
			"input":              {Shape: []int{dModel}, Length: dModel, Inline: x},
			"norm_weight":        {Shape: []int{dModel}, Length: dModel, Inline: normW},
			"in_proj":            {Shape: []int{dInner + convDim + nHeads, dModel}, Length: (dInner + convDim + nHeads) * dModel, Inline: inProj},
			"conv_weight":        {Shape: []int{convDim, convK}, Length: convDim * convK, Inline: convW},
			"conv_bias":          {Shape: []int{convDim}, Length: convDim, Inline: convB},
			"dt_bias":            {Shape: []int{nHeads}, Length: nHeads, Inline: dtBias},
			"D":                  {Shape: []int{nHeads}, Length: nHeads, Inline: dSkip},
			"group_norm_weight":  {Shape: []int{dInner}, Length: dInner, Inline: gnW},
			"out_proj":           {Shape: []int{dModel, dInner}, Length: dModel * dInner, Inline: outProj},
			"conv_state":         {Shape: []int{convK - 1, convDim}, Length: (convK - 1) * convDim, Inline: convState},
			"ssm_state":          {Shape: []int{nHeads, headDim, dState}, Length: nHeads * headDim * dState, Inline: ssmState},
			"expected_output":    {Shape: []int{dModel}, Length: dModel, Inline: out},
			"expected_ssm_state": {Shape: []int{nHeads, headDim, dState}, Length: nHeads * headDim * dState, Inline: newState},
		},
	}
}

func buildSyntheticAttentionFixture(seed int64, mode string) *BlockFixture {
	rng := rand.New(rand.NewSource(seed))
	dModel := 24
	nHeads := 4
	nKVHeads := 2
	headDim := 8
	seqLen := 6
	kvRepeat := nHeads / nKVHeads

	xIn := makeRandVec(rng, seqLen*dModel, 0.6)
	normW := make([]float64, dModel)
	for i := range normW {
		normW[i] = 0.8 + 0.4*rng.Float64()
	}
	qProj := makeRandVec(rng, (nHeads*headDim)*dModel, 0.35/math.Sqrt(float64(dModel)))
	kProj := makeRandVec(rng, (nKVHeads*headDim)*dModel, 0.35/math.Sqrt(float64(dModel)))
	vProj := makeRandVec(rng, (nKVHeads*headDim)*dModel, 0.35/math.Sqrt(float64(dModel)))
	oProj := makeRandVec(rng, dModel*(nHeads*headDim), 0.35/math.Sqrt(float64(nHeads*headDim)))

	vMinObs, vMaxObs := math.Inf(1), 0.0
	for i := 0; i < seqLen; i++ {
		var sq float64
		for c := 0; c < dModel; c++ {
			val := xIn[i*dModel+c]
			sq += val * val
		}
		v := sq/float64(dModel) + 1e-5
		if v < vMinObs {
			vMinObs = v
		}
		if v > vMaxObs {
			vMaxObs = v
		}
	}
	normCfg := &NormConfig{
		Deg:        7,
		VMin:       0.7 * vMinObs,
		VMax:       1.4 * vMaxObs,
		Eps:        1e-5,
		ChebCoeffs: fitChebyshev1D(func(v float64) float64 { return 1.0 / math.Sqrt(v) }, 0.7*vMinObs, 1.4*vMaxObs, 7),
	}

	Q := make([][]float64, seqLen)
	K := make([][]float64, seqLen)
	V := make([][]float64, seqLen)
	for i := 0; i < seqLen; i++ {
		normed := rmsNormPlain(xIn[i*dModel:(i+1)*dModel], normW, normCfg)
		Q[i] = matVecPlain(qProj, nHeads*headDim, dModel, normed)
		K[i] = matVecPlain(kProj, nKVHeads*headDim, dModel, normed)
		V[i] = matVecPlain(vProj, nKVHeads*headDim, dModel, normed)
	}

	// Calibrate per-head shift_m and inv_sum bounds on causal scores
	invSqrtD := 1.0 / math.Sqrt(float64(headDim))
	scores := make([][][]float64, nHeads)
	shiftM := make([]float64, nHeads)
	for h := 0; h < nHeads; h++ {
		kvH := h / kvRepeat
		scores[h] = make([][]float64, seqLen)
		maxS := math.Inf(-1)
		for i := 0; i < seqLen; i++ {
			scores[h][i] = make([]float64, i+1)
			for j := 0; j <= i; j++ {
				var dot float64
				for d := 0; d < headDim; d++ {
					dot += Q[i][h*headDim+d] * K[j][kvH*headDim+d]
				}
				s := dot * invSqrtD
				scores[h][i][j] = s
				if s > maxS {
					maxS = s
				}
			}
		}
		shiftM[h] = maxS + 0.1
	}

	// Both modes evaluate their kernel on s - m in [-B, 0], as FHEAttention does.
	B := 12.0
	expDeg := 7
	scoreCoeffs := fitChebyshev1D(math.Exp, -B, 0, expDeg)
	if mode == "power_relu2" {
		expDeg = 2
		scoreCoeffs = fitChebyshev1D(func(u float64) float64 {
			r := math.Max(0, u+B) / B
			return r * r
		}, -B, 0, expDeg)
	}

	eVals := make([][][]float64, nHeads)
	zMin := make([]float64, nHeads)
	zMax := make([]float64, nHeads)
	invCoeffs := make([][]float64, nHeads)
	for h := 0; h < nHeads; h++ {
		eVals[h] = make([][]float64, seqLen)
		loZ, hiZ := math.Inf(1), 0.0
		for i := 0; i < seqLen; i++ {
			eVals[h][i] = make([]float64, i+1)
			var z float64
			for j := 0; j <= i; j++ {
				e := EvalChebyshevPlain(scores[h][i][j]-shiftM[h], -B, 0, scoreCoeffs)
				eVals[h][i][j] = e
				z += e
			}
			if z < loZ {
				loZ = z
			}
			if z > hiZ {
				hiZ = z
			}
		}
		zMin[h] = math.Max(1e-3, 0.8*loZ)
		zMax[h] = 1.25 * hiZ
		invCoeffs[h] = fitChebyshev1D(func(z float64) float64 { return 1.0 / z }, zMin[h], zMax[h], 7)
	}

	outFlat := make([]float64, seqLen*dModel)
	for i := 0; i < seqLen; i++ {
		ctxVec := make([]float64, nHeads*headDim)
		for h := 0; h < nHeads; h++ {
			kvH := h / kvRepeat
			var z float64
			for j := 0; j <= i; j++ {
				z += eVals[h][i][j]
			}
			invZ := EvalChebyshevPlain(z, zMin[h], zMax[h], invCoeffs[h])
			for d := 0; d < headDim; d++ {
				var acc float64
				for j := 0; j <= i; j++ {
					acc += eVals[h][i][j] * V[j][kvH*headDim+d]
				}
				ctxVec[h*headDim+d] = acc * invZ
			}
		}
		branch := matVecPlain(oProj, dModel, nHeads*headDim, ctxVec)
		for c := 0; c < dModel; c++ {
			outFlat[i*dModel+c] = branch[c] + xIn[i*dModel+c]
		}
	}

	return &BlockFixture{
		SchemaVersion:     1,
		BlockName:         "synthetic_layer_12_attn_" + mode,
		BlockType:         "attention",
		LayerIndex:        12,
		Preset:            "medium",
		HiddenSize:        dModel,
		NumAttentionHeads: nHeads,
		NumKeyValueHeads:  nKVHeads,
		HeadDim:           headDim,
		SeqLen:            seqLen,
		AttentionScaling:  invSqrtD,
		Norm:              normCfg,
		Attn: &AttnPolyConfig{
			Mode:          mode,
			ShiftM:        shiftM,
			LogitRangeB:   B,
			ExpDeg:        expDeg,
			ExpChebCoeffs: scoreCoeffs,
			InvDeg:        7,
			InvSumMin:     zMin,
			InvSumMax:     zMax,
			InvChebCoeffs: invCoeffs,
		},
		FixtureSHA256: "synthetic-attn-" + mode,
		Tensors: map[string]TensorRef{
			"input":           {Shape: []int{seqLen, dModel}, Length: seqLen * dModel, Inline: xIn},
			"norm_weight":     {Shape: []int{dModel}, Length: dModel, Inline: normW},
			"q_proj":          {Shape: []int{nHeads * headDim, dModel}, Length: nHeads * headDim * dModel, Inline: qProj},
			"k_proj":          {Shape: []int{nKVHeads * headDim, dModel}, Length: nKVHeads * headDim * dModel, Inline: kProj},
			"v_proj":          {Shape: []int{nKVHeads * headDim, dModel}, Length: nKVHeads * headDim * dModel, Inline: vProj},
			"o_proj":          {Shape: []int{dModel, nHeads * headDim}, Length: dModel * nHeads * headDim, Inline: oProj},
			"expected_output": {Shape: []int{seqLen, dModel}, Length: seqLen * dModel, Inline: outFlat},
		},
	}
}

func TestMLPBlock128Bit(t *testing.T) {
	f := buildSyntheticMLPFixture(101, nil, 48, 96, 7, 4)
	for _, prof := range []ProfileName{ProfileFast14, ProfileFast15, ProfileFull16} {
		rec, err := VerifyFixture(f, prof, 1e-4, 2)
		if err != nil {
			t.Fatalf("MLP %s failed: %v", prof, err)
		}
		t.Logf("MLP [%s] sec=%dbit N=%d levels=%d max_abs=%.3e rmse=%.3e wall=%.2fs",
			prof, rec.SecuritySpec.SecurityBits, rec.RingDegree, rec.LevelsConsumed, rec.MaxAbsError, rec.RMSE, rec.WallTimeS)
		if !rec.Passed {
			t.Fatalf("MLP [%s] max_abs=%.3e >= %.3e", prof, rec.MaxAbsError, rec.Tolerance)
		}
	}
}

func TestMamba2Block128Bit(t *testing.T) {
	for _, mode := range []string{"poly_selective", "static"} {
		f := buildSyntheticMambaFixture(202, mode)
		for _, prof := range []ProfileName{ProfileFast15, ProfileFull16} {
			rec, err := VerifyFixture(f, prof, 1e-4, 2)
			if err != nil {
				t.Fatalf("Mamba2(%s) %s failed: %v", mode, prof, err)
			}
			t.Logf("Mamba2(%s) [%s] sec=%dbit N=%d levels=%d max_abs=%.3e state_max_abs=%.3e rmse=%.3e wall=%.2fs",
				mode, prof, rec.SecuritySpec.SecurityBits, rec.RingDegree, rec.LevelsConsumed, rec.MaxAbsError, rec.StateMaxAbsError, rec.RMSE, rec.WallTimeS)
			if !rec.Passed {
				t.Fatalf("Mamba2(%s) [%s] max_abs=%.3e state_max_abs=%.3e >= %.3e", mode, prof, rec.MaxAbsError, rec.StateMaxAbsError, rec.Tolerance)
			}
		}
	}
}

func TestAttentionBlock128Bit(t *testing.T) {
	for _, mode := range []string{"bounded_poly_exp", "power_relu2"} {
		f := buildSyntheticAttentionFixture(303, mode)
		for _, prof := range []ProfileName{ProfileFast15, ProfileFull16} {
			rec, err := VerifyFixture(f, prof, 1e-4, 2)
			if err != nil {
				t.Fatalf("Attention(%s) %s failed: %v", mode, prof, err)
			}
			t.Logf("Attention(%s) [%s] sec=%dbit N=%d levels=%d max_abs=%.3e rmse=%.3e wall=%.2fs",
				mode, prof, rec.SecuritySpec.SecurityBits, rec.RingDegree, rec.LevelsConsumed, rec.MaxAbsError, rec.RMSE, rec.WallTimeS)
			if !rec.Passed {
				t.Fatalf("Attention(%s) [%s] max_abs=%.3e >= %.3e", mode, prof, rec.MaxAbsError, rec.Tolerance)
			}
		}
	}
}

// TestStackBootstrapped chains a Mamba and an MLP block on one encrypted token with real
// bootstrapping (boot16) and checks both layers against the float64 polynomial reference.
func TestStackBootstrapped(t *testing.T) {
	if testing.Short() {
		t.Skip("bootstrapping keys at N=2^16 take minutes")
	}
	mamba := buildSyntheticMambaFixture(404, "poly_selective")
	mambaOut, err := mamba.Tensor("expected_output")
	if err != nil {
		t.Fatal(err)
	}
	mlp := buildSyntheticMLPFixture(405, mambaOut, mamba.HiddenSize, 96, 7, 4)
	rec, err := VerifyStack([]*BlockFixture{mamba, mlp}, ProfileBoot16, 1e-3, 4)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range rec.Layers {
		t.Logf("stack %s bootstraps=%d eval=%.1fs max_abs=%.3e state_max_abs=%.3e out_level=%d",
			l.BlockName, l.Bootstraps, l.EvalTimeS, l.MaxAbsError, l.StateMaxAbsError, l.OutputLevel)
	}
	t.Logf("stack total bootstraps=%d (%.1fs) max_log_range=%d keygen=%.1fs", rec.Bootstraps, rec.BootstrapTimeS, rec.MaxLogRange, rec.KeygenTimeS)
	if rec.Bootstraps == 0 {
		t.Fatal("a two-layer stack deeper than 12 levels ran without bootstrapping")
	}
	if !rec.Passed {
		t.Fatalf("stack final max_abs=%.3e >= %.1e", rec.Layers[len(rec.Layers)-1].MaxAbsError, rec.Tolerance)
	}
}

// TestRefreshRanges bootstraps messages of very different magnitudes (one needing a lowered
// encoding scale) and checks the refreshed values relative to their range.
func TestRefreshRanges(t *testing.T) {
	if testing.Short() {
		t.Skip("bootstrapping keys at N=2^16 take minutes")
	}
	slots := 64
	ctx, err := NewCKKSContext(ProfileBoot16, slots, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(7))
	for _, peak := range []float64{0.01, 3, 900, 5e4} {
		vals := makeRandVec(rng, slots, peak/3)
		vals[0] = peak
		ct, err := ctx.Encrypt(vals)
		if err != nil {
			t.Fatal(err)
		}
		low := ctx.DropTo(ct, 2)
		fresh, err := ctx.Ready(low, 6)
		if err != nil {
			t.Fatalf("peak %g: %v", peak, err)
		}
		got, err := ctx.Decrypt(fresh, slots)
		if err != nil {
			t.Fatal(err)
		}
		maxAbs, _, _, _ := ComputeErrorMetrics(got, vals)
		t.Logf("peak=%g level %d -> %d max_abs=%.3e relative_to_peak=%.3e", peak, low.Level(), fresh.Level(), maxAbs, maxAbs/peak)
		if fresh.Level() < 7 || maxAbs > 1e-5*math.Max(1, peak) {
			t.Fatalf("peak %g: level %d, max_abs %.3e", peak, fresh.Level(), maxAbs)
		}
	}
}
