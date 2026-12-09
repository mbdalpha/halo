package main

import (
	"fmt"
	"math"
	"math/bits"
	"sort"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// NextPow2 returns the smallest power of two >= n (minimum 1).
func NextPow2(n int) int {
	if n <= 1 {
		return 1
	}
	return 1 << bits.Len(uint(n-1))
}

// Log2Int returns log2(n) for an exact power of two n >= 1.
func Log2Int(n int) int {
	return bits.TrailingZeros(uint(n))
}

// ChooseBabyStep selects an optimal power-of-two BSGS baby step near sqrt(d).
func ChooseBabyStep(d int) int {
	if d <= 2 {
		return d
	}
	s := int(math.Round(math.Sqrt(float64(d))))
	b := NextPow2(s)
	for b > d {
		b >>= 1
	}
	for d%b != 0 && b > 1 {
		b >>= 1
	}
	return b
}

// CKKSContext encapsulates Lattigo parameters, evaluator, encoder, encryptor, decryptor,
// optional bootstrapping evaluator, and exact multiplicative-depth telemetry.
type CKKSContext struct {
	Params     ckks.Parameters
	Spec       SecuritySpec
	Evk        rlwe.EvaluationKeySet
	Encoder    *ckks.Encoder
	Encryptor  *rlwe.Encryptor
	Decryptor  *rlwe.Decryptor
	Eval       *ckks.Evaluator
	Boot       *bootstrapping.Evaluator
	SecretKey  *rlwe.SecretKey
	PublicKey  *rlwe.PublicKey
	Slots      int
	LogSlots   int
	Refreshes  int
	MinLevel   int // lowest ciphertext level observed (for exact levels_consumed telemetry)
	TotalSteps int // total multiplicative levels consumed across refreshes
}

// NewCKKSContext generates keys for the requested 128-bit profile, slot count, and
// exact set of rotation offsets (plus optional bootstrapping keys for boot15/boot16).
func NewCKKSContext(profile ProfileName, slots int, rotOffsets []int) (*CKKSContext, error) {
	params, spec, err := NewParametersForProfile(profile)
	if err != nil {
		return nil, err
	}
	if slots < 1 || slots&(slots-1) != 0 || slots > params.MaxSlots() {
		return nil, fmt.Errorf("invalid slots %d for profile %s (max %d)", slots, profile, params.MaxSlots())
	}

	keygen := rlwe.NewKeyGenerator(params)
	sk, pk := keygen.GenKeyPairNew()
	rlk := keygen.GenRelinearizationKeyNew(sk)

	// Deduplicate Galois elements across all requested rotation offsets modulo slots.
	galSet := make(map[uint64]struct{}, len(rotOffsets))
	for _, off := range rotOffsets {
		r := ((off % slots) + slots) % slots
		if r == 0 {
			continue
		}
		galSet[params.GaloisElement(r)] = struct{}{}
	}
	galEls := make([]uint64, 0, len(galSet))
	for g := range galSet {
		galEls = append(galEls, g)
	}
	sort.Slice(galEls, func(i, j int) bool { return galEls[i] < galEls[j] })

	galKeys := keygen.GenGaloisKeysNew(galEls, sk)
	evk := rlwe.NewMemEvaluationKeySet(rlk, galKeys...)

	ctx := &CKKSContext{
		Params:    params,
		Spec:      spec,
		Evk:       evk,
		Encoder:   ckks.NewEncoder(params),
		Encryptor: rlwe.NewEncryptor(params, pk),
		Decryptor: rlwe.NewDecryptor(params, sk),
		Eval:      ckks.NewEvaluator(params, evk),
		SecretKey: sk,
		PublicKey: pk,
		Slots:     slots,
		LogSlots:  Log2Int(slots),
		MinLevel:  params.MaxLevel(),
	}

	if spec.Bootstrapping {
		bootParams, err := NewBootstrapParameters(params, ctx.LogSlots)
		if err != nil {
			return nil, fmt.Errorf("bootstrap params: %w", err)
		}
		ctx.Spec.BootstrapLogQP = math.Round(bootParams.BootstrappingParameters.LogQP()*100) / 100
		bootKeys, _, err := bootParams.GenEvaluationKeys(sk)
		if err != nil {
			return nil, fmt.Errorf("bootstrap keygen: %w", err)
		}
		bootEval, err := bootstrapping.NewEvaluator(bootParams, bootKeys)
		if err != nil {
			return nil, fmt.Errorf("bootstrap evaluator: %w", err)
		}
		ctx.Boot = bootEval
	}
	return ctx, nil
}

// ShallowCopy returns a concurrency-safe shallow copy sharing read-only keys/params.
func (c *CKKSContext) ShallowCopy() *CKKSContext {
	return &CKKSContext{
		Params:    c.Params,
		Spec:      c.Spec,
		Evk:       c.Evk,
		Encoder:   ckks.NewEncoder(c.Params),
		Encryptor: rlwe.NewEncryptor(c.Params, c.PublicKey),
		Decryptor: rlwe.NewDecryptor(c.Params, c.SecretKey),
		Eval:      ckks.NewEvaluator(c.Params, c.Evk),
		Boot:      c.Boot,
		SecretKey: c.SecretKey,
		PublicKey: c.PublicKey,
		Slots:     c.Slots,
		LogSlots:  c.LogSlots,
		MinLevel:  c.Params.MaxLevel(),
	}
}

// RecordLevel updates telemetry for the deepest multiplicative level reached.
func (c *CKKSContext) RecordLevel(ct *rlwe.Ciphertext) {
	if ct.Level() < c.MinLevel {
		c.MinLevel = ct.Level()
	}
}

// LevelsConsumed returns the peak multiplicative depth consumed (including refreshed spans).
func (c *CKKSContext) LevelsConsumed() int {
	return c.TotalSteps + (c.Params.MaxLevel() - c.MinLevel)
}

// RefreshIfNeeded invokes real Lattigo CKKS bootstrapping when ct.Level() < minLevel
// (if bootstrapping is enabled), or returns a clear error if leveled budget is exceeded.
func (c *CKKSContext) RefreshIfNeeded(ct *rlwe.Ciphertext, minLevel int) (*rlwe.Ciphertext, error) {
	if ct.Level() >= minLevel {
		return ct, nil
	}
	if c.Boot == nil {
		return nil, fmt.Errorf("ciphertext level %d < required %d (profile %s has bootstrapping=false; use full16 or boot15)", ct.Level(), minLevel, c.Spec.Profile)
	}
	c.TotalSteps += c.Params.MaxLevel() - ct.Level()
	in := ct.CopyNew()
	target := c.Params.DefaultScale()
	if !in.Scale.Equal(target) && in.Level() > 0 {
		c.Eval.DropLevel(in, in.Level()-1)
		if err := c.Eval.SetScale(in, target); err != nil {
			return nil, fmt.Errorf("set scale before bootstrap: %w", err)
		}
	}
	if in.Level() > 0 {
		c.Eval.DropLevel(in, in.Level())
	}
	refreshed, err := c.Boot.Bootstrap(in)
	if err != nil {
		return nil, fmt.Errorf("CKKS bootstrap failed: %w", err)
	}
	c.Refreshes++
	c.MinLevel = refreshed.Level()
	if refreshed.Level() < minLevel {
		return nil, fmt.Errorf("post-bootstrap level %d still < required %d", refreshed.Level(), minLevel)
	}
	return refreshed, nil
}

// Encrypt encodes and encrypts a float64 slice of length <= c.Slots into a fresh ciphertext.
func (c *CKKSContext) Encrypt(vals []float64) (*rlwe.Ciphertext, error) {
	buf := make([]float64, c.Slots)
	copy(buf, vals)
	pt := ckks.NewPlaintext(c.Params, c.Params.MaxLevel())
	pt.LogDimensions.Cols = c.LogSlots
	pt.Scale = c.Params.DefaultScale()
	if err := c.Encoder.Encode(buf, pt); err != nil {
		return nil, fmt.Errorf("encode plaintext: %w", err)
	}
	return c.Encryptor.EncryptNew(pt)
}

// Decrypt decodes a ciphertext into a float64 slice of length n <= c.Slots.
func (c *CKKSContext) Decrypt(ct *rlwe.Ciphertext, n int) ([]float64, error) {
	out := make([]float64, ct.Slots())
	if err := c.Encoder.Decode(c.Decryptor.DecryptNew(ct), out); err != nil {
		return nil, fmt.Errorf("decode ciphertext: %w", err)
	}
	if n > len(out) {
		n = len(out)
	}
	return out[:n], nil
}

// TileVector repeats src[0:d] (zero-padded to tileSize) periodically across totalSlots.
func TileVector(src []float64, tileSize, totalSlots int) []float64 {
	out := make([]float64, totalSlots)
	for base := 0; base < totalSlots; base += tileSize {
		for i := 0; i < len(src) && i < tileSize; i++ {
			out[base+i] = src[i]
		}
	}
	return out
}

// MulPlainRescale multiplies ct by a plaintext vector encoded at exact compensated scale
// so that out.Scale == targetScale after Rescale (zero scale drift!).
func (c *CKKSContext) MulPlainRescale(ct *rlwe.Ciphertext, vec []float64, targetScale rlwe.Scale) (*rlwe.Ciphertext, error) {
	var err error
	ct, err = c.RefreshIfNeeded(ct, 1)
	if err != nil {
		return nil, err
	}
	pt := ckks.NewPlaintext(c.Params, ct.Level())
	pt.LogDimensions = ct.LogDimensions
	pt.Scale = computeCompensatedPlainScale(c.Params, ct.Scale, ct.Level(), targetScale)
	if err := c.Encoder.Encode(vec, pt); err != nil {
		return nil, fmt.Errorf("encode plain vector: %w", err)
	}
	out, err := c.Eval.MulNew(ct, pt)
	if err != nil {
		return nil, fmt.Errorf("mul plain: %w", err)
	}
	if err := c.Eval.Rescale(out, out); err != nil {
		return nil, fmt.Errorf("rescale plain: %w", err)
	}
	out.Scale = targetScale
	c.RecordLevel(out)
	return out, nil
}

// MulScalarRescale multiplies ct by a plaintext scalar with exact scale compensation.
func (c *CKKSContext) MulScalarRescale(ct *rlwe.Ciphertext, scalar float64, targetScale rlwe.Scale) (*rlwe.Ciphertext, error) {
	vec := make([]float64, ct.Slots())
	for i := range vec {
		vec[i] = scalar
	}
	return c.MulPlainRescale(ct, vec, targetScale)
}

// MulRelinRescale multiplies two ciphertexts, aligns levels if needed, relinearizes, and rescales.
func (c *CKKSContext) MulRelinRescale(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	var err error
	a, err = c.RefreshIfNeeded(a, 1)
	if err != nil {
		return nil, err
	}
	b, err = c.RefreshIfNeeded(b, 1)
	if err != nil {
		return nil, err
	}
	aUse, bUse := a, b
	if a.Level() > b.Level() {
		aUse = a.CopyNew()
		c.Eval.DropLevel(aUse, aUse.Level()-b.Level())
	} else if b.Level() > a.Level() {
		bUse = b.CopyNew()
		c.Eval.DropLevel(bUse, bUse.Level()-a.Level())
	}
	out, err := c.Eval.MulRelinNew(aUse, bUse)
	if err != nil {
		return nil, fmt.Errorf("mul relin: %w", err)
	}
	if err := c.Eval.Rescale(out, out); err != nil {
		return nil, fmt.Errorf("rescale ct*ct: %w", err)
	}
	c.RecordLevel(out)
	return out, nil
}

// AddAligned adds two ciphertexts at min(a.Level(), b.Level()), matching scales cleanly.
func (c *CKKSContext) AddAligned(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	aUse, bUse := a.CopyNew(), b.CopyNew()
	if aUse.Level() > bUse.Level() {
		c.Eval.DropLevel(aUse, aUse.Level()-bUse.Level())
	} else if bUse.Level() > aUse.Level() {
		c.Eval.DropLevel(bUse, bUse.Level()-aUse.Level())
	}
	// If scales differ slightly from prime-rescaling drift, bring the higher-precision one into alignment.
	if !aUse.Scale.InDelta(bUse.Scale, float64(rlwe.ScalePrecision-12)) {
		if aUse.Level() >= 1 {
			if err := c.Eval.SetScale(aUse, bUse.Scale); err != nil {
				return nil, fmt.Errorf("align scale in AddAligned: %w", err)
			}
			c.Eval.DropLevel(bUse, bUse.Level()-aUse.Level())
		}
	}
	out, err := c.Eval.AddNew(aUse, bUse)
	if err != nil {
		return nil, fmt.Errorf("add aligned: %w", err)
	}
	c.RecordLevel(out)
	return out, nil
}

// RotateLeft returns Rot_k(ct) where Rot_k(x)[r] = x[(r + k) mod slots].
func (c *CKKSContext) RotateLeft(ct *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
	r := ((k % ct.Slots()) + ct.Slots()) % ct.Slots()
	if r == 0 {
		return ct.CopyNew(), nil
	}
	return c.Eval.RotateNew(ct, r)
}

// InnerSumPeriodic sums every contiguous tile of tileSize slots (assuming periodic
// tiling across c.Slots) so EVERY slot holds the exact tile sum in log2(tileSize) rotations.
func (c *CKKSContext) InnerSumPeriodic(ct *rlwe.Ciphertext, tileSize int) (*rlwe.Ciphertext, error) {
	acc := ct.CopyNew()
	for s := 1; s < tileSize; s <<= 1 {
		rot, err := c.RotateLeft(acc, s)
		if err != nil {
			return nil, fmt.Errorf("inner sum rot %d: %w", s, err)
		}
		if err := c.Eval.Add(acc, rot, acc); err != nil {
			return nil, err
		}
	}
	return acc, nil
}

// ReplicateWithinBlock takes a ciphertext that is nonzero ONLY at slots g*blockSize
// and replicates slot g*blockSize across [g*blockSize .. (g+1)*blockSize - 1]
// in log2(blockSize) right-rotations (0 multiplicative levels).
func (c *CKKSContext) ReplicateWithinBlock(ct *rlwe.Ciphertext, blockSize int) (*rlwe.Ciphertext, error) {
	acc := ct.CopyNew()
	for s := 1; s < blockSize; s <<= 1 {
		rot, err := c.RotateLeft(acc, -s)
		if err != nil {
			return nil, fmt.Errorf("replicate rot -%d: %w", s, err)
		}
		if err := c.Eval.Add(acc, rot, acc); err != nil {
			return nil, err
		}
	}
	return acc, nil
}

// BlockSumToHead sums each contiguous block of size blockSize into its head slot g*blockSize
// (other slots contain partial sums and should be masked out).
func (c *CKKSContext) BlockSumToHead(ct *rlwe.Ciphertext, blockSize int) (*rlwe.Ciphertext, error) {
	acc := ct.CopyNew()
	for s := 1; s < blockSize; s <<= 1 {
		rot, err := c.RotateLeft(acc, s)
		if err != nil {
			return nil, fmt.Errorf("block sum rot %d: %w", s, err)
		}
		if err := c.Eval.Add(acc, rot, acc); err != nil {
			return nil, err
		}
	}
	return acc, nil
}

// HoistedBabySteps stores baby-step rotations {0, 1, ..., baby-1} of an input ciphertext
// so multiple projections sharing the same input (e.g., Q/K/V or Mamba in_proj) pay
// baby-step rotations only ONCE.
type HoistedBabySteps struct {
	Input *rlwe.Ciphertext
	Baby  int
	Rots  []*rlwe.Ciphertext
}

// PrepareBabySteps computes baby-step left rotations 0..baby-1 of ct via hoisted rotations.
func (c *CKKSContext) PrepareBabySteps(ct *rlwe.Ciphertext, baby int) (*HoistedBabySteps, error) {
	rots := make([]*rlwe.Ciphertext, baby)
	rots[0] = ct
	if baby > 1 {
		offsets := make([]int, baby-1)
		for b := 1; b < baby; b++ {
			offsets[b-1] = b
		}
		hoisted, err := c.Eval.RotateHoistedNew(ct, offsets)
		if err != nil {
			return nil, fmt.Errorf("hoisted baby rotations: %w", err)
		}
		for b := 1; b < baby; b++ {
			rots[b] = hoisted[b]
		}
	}
	return &HoistedBabySteps{Input: ct, Baby: baby, Rots: rots}, nil
}

// CollectMatVecRotations appends all rotation offsets required by MatVecBSGS for
// (inPad, outPad, totalSlots) into dst.
func CollectMatVecRotations(dst []int, inPad, outPad int) []int {
	numDiags := inPad
	if outPad < numDiags {
		numDiags = outPad
	}
	baby := ChooseBabyStep(numDiags)
	for b := 1; b < baby; b++ {
		dst = append(dst, b)
	}
	for g := baby; g < numDiags; g += baby {
		dst = append(dst, g)
	}
	if inPad > outPad {
		for s := inPad / 2; s >= outPad; s >>= 1 {
			dst = append(dst, s)
		}
	}
	return dst
}

// CollectBlockSumRotations appends rotation offsets for periodic InnerSum / BlockSum / Replicate.
func CollectBlockSumRotations(dst []int, blockSize int, includeReplicate bool) []int {
	for s := 1; s < blockSize; s <<= 1 {
		dst = append(dst, s)
		if includeReplicate {
			dst = append(dst, -s)
		}
	}
	return dst
}

// MatVecBSGS evaluates y = W*x (+ bias if non-nil) homomorphically in 1 multiplicative level
// under the periodic-tiling invariant:
//   - Input x is padded to inPad and tiled periodically across c.Slots (inPad | c.Slots)
//   - Weight matrix W has row-major shape [dOut x dIn] with dIn <= inPad, dOut <= outPad
//   - Output y is padded to outPad and AUTOMATICALLY tiled periodically across c.Slots!
//   - Uses only min(inPad, outPad) diagonals via Halevi-Shoup BSGS (+ log2(inPad/outPad)
//     folding rotations if inPad > outPad), with exact scale compensation to targetScale.
//   - Optional hoistedBabies allows sharing baby-step rotations across Q/K/V or in_proj!
func (c *CKKSContext) MatVecBSGS(
	ct *rlwe.Ciphertext,
	W []float64,
	dOut, dIn, inPad, outPad int,
	bias []float64,
	targetScale rlwe.Scale,
	hoistedBabies *HoistedBabySteps,
) (*rlwe.Ciphertext, error) {
	if len(W) != dOut*dIn {
		return nil, fmt.Errorf("weight length %d != dOut(%d)*dIn(%d)", len(W), dOut, dIn)
	}
	var err error
	ct, err = c.RefreshIfNeeded(ct, 1)
	if err != nil {
		return nil, fmt.Errorf("refresh before MatVecBSGS: %w", err)
	}

	slots := c.Slots
	numDiags := inPad
	if outPad < numDiags {
		numDiags = outPad
	}
	baby := ChooseBabyStep(numDiags)
	giants := numDiags / baby

	var babies []*rlwe.Ciphertext
	if hoistedBabies != nil && hoistedBabies.Input == ct && hoistedBabies.Baby >= baby {
		babies = hoistedBabies.Rots[:baby]
	} else {
		hb, err := c.PrepareBabySteps(ct, baby)
		if err != nil {
			return nil, err
		}
		babies = hb.Rots
	}

	level := ct.Level()
	ptScale := computeCompensatedPlainScale(c.Params, ct.Scale, level, targetScale)
	pt := ckks.NewPlaintext(c.Params, level)
	pt.LogDimensions = ct.LogDimensions
	pt.Scale = ptScale

	diagBuf := make([]float64, slots)
	var total *rlwe.Ciphertext

	for g := 0; g < giants; g++ {
		giantShift := g * baby
		var groupAcc *rlwe.Ciphertext

		for b := 0; b < baby; b++ {
			hasNonZero := false
			for slot := 0; slot < slots; slot++ {
				// Rot_{+giantShift}(groupAcc)[r] = groupAcc[(r + giantShift) mod slots],
				// so groupAcc[slot] lands at target slot r = (slot - giantShift) mod slots,
				// while babies[b][slot] holds x[(slot + b) mod slots] = x[(r + k) mod slots].
				r := (slot - giantShift) & (slots - 1)
				row := r & (outPad - 1)
				col := (slot + b) & (inPad - 1)
				var val float64
				if row < dOut && col < dIn {
					val = W[row*dIn+col]
				}
				diagBuf[slot] = val
				if val != 0 {
					hasNonZero = true
				}
			}
			if !hasNonZero {
				continue
			}
			if err := c.Encoder.Encode(diagBuf, pt); err != nil {
				return nil, fmt.Errorf("encode BSGS diag g=%d b=%d: %w", g, b, err)
			}
			if groupAcc == nil {
				groupAcc, err = c.Eval.MulNew(babies[b], pt)
				if err != nil {
					return nil, fmt.Errorf("BSGS mul g=%d b=%d: %w", g, b, err)
				}
			} else {
				if err := c.Eval.MulThenAdd(babies[b], pt, groupAcc); err != nil {
					return nil, fmt.Errorf("BSGS muladd g=%d b=%d: %w", g, b, err)
				}
			}
		}

		if groupAcc == nil {
			continue
		}
		if giantShift > 0 {
			groupAcc, err = c.RotateLeft(groupAcc, giantShift)
			if err != nil {
				return nil, fmt.Errorf("BSGS giant rot %d: %w", giantShift, err)
			}
		}
		if total == nil {
			total = groupAcc
		} else {
			if err := c.Eval.Add(total, groupAcc, total); err != nil {
				return nil, err
			}
		}
	}

	if total == nil {
		total = ckks.NewCiphertext(c.Params, 1, level-1)
		*total.MetaData = *ct.MetaData
		total.Scale = targetScale
	} else {
		if err := c.Eval.Rescale(total, total); err != nil {
			return nil, fmt.Errorf("BSGS rescale: %w", err)
		}
		total.Scale = targetScale
	}

	// Fold R = inPad / outPad partial tiles when contracting dimension (inPad > outPad).
	if inPad > outPad {
		for s := inPad / 2; s >= outPad; s >>= 1 {
			rot, err := c.RotateLeft(total, s)
			if err != nil {
				return nil, fmt.Errorf("BSGS fold rot %d: %w", s, err)
			}
			if err := c.Eval.Add(total, rot, total); err != nil {
				return nil, err
			}
		}
	}

	if len(bias) > 0 {
		tiledBias := TileVector(bias, outPad, slots)
		if err := c.Eval.Add(total, tiledBias, total); err != nil {
			return nil, fmt.Errorf("BSGS add bias: %w", err)
		}
	}

	c.RecordLevel(total)
	return total, nil
}
