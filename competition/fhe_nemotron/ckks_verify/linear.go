package main

import (
	"fmt"
	"math"
	"math/bits"
	"sort"
	"sync"
	"time"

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

// ChooseBabyStep picks a power-of-two baby step near sqrt(d) that divides d.
func ChooseBabyStep(d int) int {
	if d <= 2 {
		return d
	}
	b := NextPow2(int(math.Round(math.Sqrt(float64(d)))))
	for b > d || d%b != 0 {
		b >>= 1
	}
	return b
}

type levelTracker struct {
	mu  sync.Mutex
	min int
}

func (t *levelTracker) record(level int) {
	t.mu.Lock()
	if level < t.min {
		t.min = level
	}
	t.mu.Unlock()
}

// maxRefreshLogScale bounds log2 of the bootstrapping input scale at level 0: it must stay below
// Q[0]/2^LogMessageRatio = 2^52 and be an exact power of two.
const maxRefreshLogScale = 51

type refreshEntry struct {
	once sync.Once
	ct   *rlwe.Ciphertext
	err  error
}

// refresher bootstraps ciphertexts that ran out of levels. Each input ciphertext is refreshed at
// most once (callers share the result), and Bootstrap calls are serialized on one evaluator.
type refresher struct {
	boot      *bootstrapping.Evaluator
	keyBytes  int
	mu        sync.Mutex
	cacheMu   sync.Mutex
	cache     map[*rlwe.Ciphertext]*refreshEntry
	count     int
	seconds   float64
	logRanges []int
}

// RefreshStats is a snapshot of the refresher counters.
type RefreshStats struct {
	Bootstraps     int     `json:"bootstraps"`
	BootstrapTimeS float64 `json:"bootstrap_time_s"`
	MaxLogRange    int     `json:"max_refresh_log_range"`
}

// CKKSContext holds one key set and an encoder/evaluator pair. ShallowCopy gives a
// worker its own encoder and evaluator over the same keys, so workers can run in parallel.
type CKKSContext struct {
	Params     ckks.Parameters
	Spec       SecuritySpec
	Encoder    *ckks.Encoder
	Encryptor  *rlwe.Encryptor
	Decryptor  *rlwe.Decryptor
	Eval       *ckks.Evaluator
	evk        rlwe.EvaluationKeySet
	pk         *rlwe.PublicKey
	sk         *rlwe.SecretKey
	Slots      int
	LogSlots   int
	Workers    int
	GaloisKeys int
	levels     *levelTracker
	refr       *refresher
	ops        *opStats
	pool       []*CKKSContext
}

// NewCKKSContext generates a fresh secret key, a relinearization key and one Galois key
// per distinct rotation offset (mod slots), plus bootstrapping keys on a bootstrapping profile.
func NewCKKSContext(profile ProfileName, slots int, rotOffsets []int, workers int) (*CKKSContext, error) {
	params, spec, err := NewParametersForProfile(profile)
	if err != nil {
		return nil, err
	}
	if slots < 1 || slots&(slots-1) != 0 || slots > params.MaxSlots() {
		return nil, fmt.Errorf("invalid slots %d for profile %s (max %d)", slots, profile, params.MaxSlots())
	}
	if workers < 1 {
		workers = 1
	}

	galSet := make(map[uint64]struct{}, len(rotOffsets))
	for _, off := range rotOffsets {
		if r := ((off % slots) + slots) % slots; r != 0 {
			galSet[params.GaloisElement(r)] = struct{}{}
		}
	}
	galEls := make([]uint64, 0, len(galSet))
	for g := range galSet {
		galEls = append(galEls, g)
	}
	sort.Slice(galEls, func(i, j int) bool { return galEls[i] < galEls[j] })

	keygen := rlwe.NewKeyGenerator(params)
	sk, pk := keygen.GenKeyPairNew()
	rlk := keygen.GenRelinearizationKeyNew(sk)
	evk := rlwe.NewMemEvaluationKeySet(rlk, keygen.GenGaloisKeysNew(galEls, sk)...)

	logSlots := bits.TrailingZeros(uint(slots))
	var refr *refresher
	if spec.Bootstrapping {
		btp, err := NewBootstrappingParameters(params, &spec, logSlots)
		if err != nil {
			return nil, err
		}
		keys, _, err := btp.GenEvaluationKeys(sk)
		if err != nil {
			return nil, fmt.Errorf("bootstrapping keys: %w", err)
		}
		boot, err := bootstrapping.NewEvaluator(btp, keys)
		if err != nil {
			return nil, fmt.Errorf("bootstrapping evaluator: %w", err)
		}
		refr = &refresher{boot: boot, keyBytes: keys.BinarySize(), cache: map[*rlwe.Ciphertext]*refreshEntry{}}
	}

	return &CKKSContext{
		Params:     params,
		Spec:       spec,
		Encoder:    ckks.NewEncoder(params),
		Encryptor:  rlwe.NewEncryptor(params, pk),
		Decryptor:  rlwe.NewDecryptor(params, sk),
		Eval:       ckks.NewEvaluator(params, evk),
		evk:        evk,
		pk:         pk,
		sk:         sk,
		Slots:      slots,
		LogSlots:   logSlots,
		Workers:    workers,
		GaloisKeys: len(galEls),
		levels:     &levelTracker{min: params.MaxLevel()},
		refr:       refr,
		ops:        &opStats{},
	}, nil
}

// ShallowCopy returns a context sharing keys and telemetry with its own encoder and evaluator buffers.
func (c *CKKSContext) ShallowCopy() *CKKSContext {
	w := *c
	w.pool = nil
	w.Encoder = ckks.NewEncoder(c.Params)
	w.Eval = ckks.NewEvaluator(c.Params, c.evk)
	w.Encryptor = rlwe.NewEncryptor(c.Params, c.pk)
	w.Decryptor = rlwe.NewDecryptor(c.Params, c.sk)
	return &w
}

// ParallelFor runs fn(i) for i in [0, n) on up to c.Workers worker contexts and returns the first error.
// It must not be called from inside fn.
func (c *CKKSContext) ParallelFor(n int, fn func(i int, w *CKKSContext) error) error {
	workers := c.Workers
	if workers > n {
		workers = n
	}
	if workers <= 1 {
		for i := 0; i < n; i++ {
			if err := fn(i, c); err != nil {
				return err
			}
		}
		return nil
	}
	for len(c.pool) < workers {
		c.pool = append(c.pool, c.ShallowCopy())
	}
	next := make(chan int)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for k := 0; k < workers; k++ {
		wg.Add(1)
		go func(w *CKKSContext) {
			defer wg.Done()
			for i := range next {
				errs[i] = fn(i, w)
			}
		}(c.pool[k])
	}
	for i := 0; i < n; i++ {
		next <- i
	}
	close(next)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// RecordLevel updates the lowest ciphertext level reached.
func (c *CKKSContext) RecordLevel(ct *rlwe.Ciphertext) {
	c.levels.record(ct.Level())
}

// LevelsConsumed returns the multiplicative depth used so far.
func (c *CKKSContext) LevelsConsumed() int {
	return c.Params.MaxLevel() - c.levels.min
}

// reserve is the level a bootstrapping context keeps under every ciphertext: a refresh spends it
// to set an exact power-of-two scale before Bootstrap.
func (c *CKKSContext) reserve() int {
	if c.refr == nil {
		return 0
	}
	return 1
}

// Ready returns ct, or its refresh, with at least `need` levels to spend. A leveled profile
// fails instead of refreshing.
func (c *CKKSContext) Ready(ct *rlwe.Ciphertext, need int) (*rlwe.Ciphertext, error) {
	if ct.Level() >= need+c.reserve() {
		return ct, nil
	}
	if c.refr == nil {
		return nil, fmt.Errorf("ciphertext at level %d but the next operation needs %d levels; profile %s has %d levels and no bootstrapping", ct.Level(), need, c.Spec.Profile, c.Params.MaxLevel())
	}
	if need+c.reserve() > c.Params.MaxLevel() {
		return nil, fmt.Errorf("operation needs %d levels, more than a refresh gives (%d)", need, c.Params.MaxLevel()-c.reserve())
	}
	r := c.refr
	r.cacheMu.Lock()
	e := r.cache[ct]
	if e == nil {
		e = &refreshEntry{}
		r.cache[ct] = e
	}
	r.cacheMu.Unlock()
	e.once.Do(func() { e.ct, e.err = c.bootstrap(ct) })
	return e.ct, e.err
}

// Fresh returns ct with every level a refresh gives (a no-op on a fresh encryption).
func (c *CKKSContext) Fresh(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	return c.Ready(ct, c.Params.MaxLevel()-c.reserve())
}

// bootstrap refreshes ct. Bootstrap needs |m| <= 1 at an exact power-of-two scale, so the message is
// divided by 2^k (2^k >= 1.25 max|m|) by relabelling the scale, and multiplied back exactly afterwards.
// Above 2^(51-40) the encoding scale itself is lowered by 2^e so the relabelled scale stays <= 2^51.
// k is read with the secret key; a deployment uses a calibrated bound instead, and the receipts record every k.
func (c *CKKSContext) bootstrap(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	if ct.Level() < 1 {
		return nil, fmt.Errorf("refresh needs a level-1 ciphertext to set an exact scale, got level 0")
	}
	in := ct.CopyNew()
	c.Eval.DropLevel(in, in.Level()-1)
	vals, err := c.Decrypt(in, in.Slots())
	if err != nil {
		return nil, err
	}
	maxAbs := 0.0
	for _, v := range vals {
		maxAbs = math.Max(maxAbs, math.Abs(v))
	}
	k := max(0, int(math.Ceil(math.Log2(1.25*maxAbs))))
	logScale := c.Params.LogDefaultScale()
	e := max(0, logScale+k-maxRefreshLogScale)
	if logScale-e < 20 {
		return nil, fmt.Errorf("refresh input max|m|=%.4g is too large to bootstrap", maxAbs)
	}
	c.ops.constMuls.Add(1)
	c.ops.rescales.Add(1)
	if err := c.Eval.SetScale(in, rlwe.NewScale(math.Exp2(float64(logScale-e)))); err != nil {
		return nil, fmt.Errorf("refresh scale: %w", err)
	}
	in.Scale = rlwe.NewScale(math.Exp2(float64(logScale - e + k)))

	r := c.refr
	r.mu.Lock()
	start := time.Now()
	out, err := r.boot.Bootstrap(in)
	r.count++
	r.seconds += time.Since(start).Seconds()
	r.logRanges = append(r.logRanges, k)
	r.mu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("bootstrap: %w", err)
	}
	if k > 0 {
		if err := c.Eval.Mul(out, int64(1)<<k, out); err != nil {
			return nil, fmt.Errorf("refresh rescale-up: %w", err)
		}
	}
	return out, nil
}

// OpCounts returns the primitive counters so far (bootstraps are in RefreshStats).
func (c *CKKSContext) OpCounts() OpCounts { return c.ops.snapshot() }

// RefreshStats returns the bootstrap counters so far (zero on a leveled profile).
func (c *CKKSContext) RefreshStats() RefreshStats {
	if c.refr == nil {
		return RefreshStats{}
	}
	c.refr.mu.Lock()
	defer c.refr.mu.Unlock()
	s := RefreshStats{Bootstraps: c.refr.count, BootstrapTimeS: c.refr.seconds}
	for _, k := range c.refr.logRanges {
		s.MaxLogRange = max(s.MaxLogRange, k)
	}
	return s
}

// ForgetRefreshes drops the refresh cache so refreshed ciphertexts can be collected.
func (c *CKKSContext) ForgetRefreshes() {
	if c.refr != nil {
		c.refr.cacheMu.Lock()
		c.refr.cache = map[*rlwe.Ciphertext]*refreshEntry{}
		c.refr.cacheMu.Unlock()
	}
}

// BootstrapKeyBytes is the serialized size of the bootstrapping keys (0 when leveled).
func (c *CKKSContext) BootstrapKeyBytes() int {
	if c.refr == nil {
		return 0
	}
	return c.refr.keyBytes
}

// DropTo lowers a copy of ct to level (a no-op copy when ct is already at or below it).
func (c *CKKSContext) DropTo(ct *rlwe.Ciphertext, level int) *rlwe.Ciphertext {
	out := ct.CopyNew()
	if d := out.Level() - level; d > 0 {
		c.Eval.DropLevel(out, d)
	}
	return out
}

// Encrypt encodes vals (zero-padded to c.Slots) at the top level and encrypts under the public key.
func (c *CKKSContext) Encrypt(vals []float64) (*rlwe.Ciphertext, error) {
	buf := make([]float64, c.Slots)
	copy(buf, vals)
	pt := ckks.NewPlaintext(c.Params, c.Params.MaxLevel())
	pt.LogDimensions.Cols = c.LogSlots
	if err := c.Encoder.Encode(buf, pt); err != nil {
		return nil, fmt.Errorf("encode plaintext: %w", err)
	}
	return c.Encryptor.EncryptNew(pt)
}

// Decrypt decrypts and decodes the first n slots of ct.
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

// TileVector repeats src (zero-padded to tileSize) across totalSlots.
func TileVector(src []float64, tileSize, totalSlots int) []float64 {
	out := make([]float64, totalSlots)
	for base := 0; base < totalSlots; base += tileSize {
		copy(out[base:base+tileSize], src[:min(len(src), tileSize)])
	}
	return out
}

// MulPlainRescale multiplies ct by vec, encoded at the scale that makes the rescaled result exactly targetScale.
func (c *CKKSContext) MulPlainRescale(ct *rlwe.Ciphertext, vec []float64, targetScale rlwe.Scale) (*rlwe.Ciphertext, error) {
	ct, err := c.Ready(ct, 1)
	if err != nil {
		return nil, err
	}
	pt := ckks.NewPlaintext(c.Params, ct.Level())
	pt.LogDimensions = ct.LogDimensions
	pt.Scale = computeCompensatedPlainScale(c.Params, ct.Scale, ct.Level(), targetScale)
	if err := c.Encoder.Encode(vec, pt); err != nil {
		return nil, fmt.Errorf("encode plain vector: %w", err)
	}
	c.ops.encodes.Add(1)
	c.ops.ptMuls.Add(1)
	c.ops.rescales.Add(1)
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

// MulScalarRescale multiplies ct by a scalar with exact scale compensation.
func (c *CKKSContext) MulScalarRescale(ct *rlwe.Ciphertext, scalar float64, targetScale rlwe.Scale) (*rlwe.Ciphertext, error) {
	vec := make([]float64, ct.Slots())
	for i := range vec {
		vec[i] = scalar
	}
	return c.MulPlainRescale(ct, vec, targetScale)
}

// MulRelinRescale multiplies two ciphertexts at their common level, relinearizes and rescales.
func (c *CKKSContext) MulRelinRescale(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	a, err := c.Ready(a, 1)
	if err != nil {
		return nil, err
	}
	if b, err = c.Ready(b, 1); err != nil {
		return nil, err
	}
	aUse, bUse := a, b
	if a.Level() > b.Level() {
		aUse = c.DropTo(a, b.Level())
	} else if b.Level() > a.Level() {
		bUse = c.DropTo(b, a.Level())
	}
	c.ops.ctMuls.Add(1)
	c.ops.rescales.Add(1)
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

// AddAligned adds two ciphertexts at their common level, first bringing a to b's scale when they differ.
func (c *CKKSContext) AddAligned(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	var aUse *rlwe.Ciphertext
	if a.Scale.InDelta(b.Scale, float64(rlwe.ScalePrecision-12)) {
		aUse = a.CopyNew()
	} else {
		ready, err := c.Ready(a, 1)
		if err != nil {
			return nil, err
		}
		aUse = c.DropTo(ready, b.Level()+1)
		if err := c.Eval.SetScale(aUse, b.Scale); err != nil {
			return nil, fmt.Errorf("align scale in AddAligned: %w", err)
		}
	}
	bUse := c.DropTo(b, aUse.Level())
	if aUse.Level() > bUse.Level() {
		c.Eval.DropLevel(aUse, aUse.Level()-bUse.Level())
	}
	out, err := c.Eval.AddNew(aUse, bUse)
	if err != nil {
		return nil, fmt.Errorf("add aligned: %w", err)
	}
	c.RecordLevel(out)
	return out, nil
}

// RotateLeft returns ct rotated so that slot r holds the old slot (r + k) mod slots.
func (c *CKKSContext) RotateLeft(ct *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
	r := ((k % ct.Slots()) + ct.Slots()) % ct.Slots()
	if r == 0 {
		return ct.CopyNew(), nil
	}
	c.ops.rotations.Add(1)
	return c.Eval.RotateNew(ct, r)
}

// SumWithinBlocks adds the next blockSize-1 slots into every slot in log2(blockSize) rotations.
// Slot g*blockSize then holds the sum of block g; with periodic tiling every slot holds its tile sum.
func (c *CKKSContext) SumWithinBlocks(ct *rlwe.Ciphertext, blockSize int) (*rlwe.Ciphertext, error) {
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

// ReplicateWithinBlock copies slot g*blockSize over its whole block, given a ciphertext
// that is zero elsewhere, in log2(blockSize) rotations.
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

// CollectBlockSumRotations appends the offsets SumWithinBlocks (and ReplicateWithinBlock) use.
func CollectBlockSumRotations(dst []int, blockSize int, includeReplicate bool) []int {
	for s := 1; s < blockSize; s <<= 1 {
		dst = append(dst, s)
		if includeReplicate {
			dst = append(dst, -s)
		}
	}
	return dst
}

func matVecDiags(inPad, outPad int) (numDiags, baby, giants int) {
	numDiags = min(inPad, outPad)
	baby = ChooseBabyStep(numDiags)
	return numDiags, baby, numDiags / baby
}

// CollectMatVecRotations appends the offsets MatVecBSGS needs: 1 for the baby steps,
// the baby step for the Horner giant steps, and the folds when inPad > outPad.
func CollectMatVecRotations(dst []int, inPad, outPad int) []int {
	_, baby, giants := matVecDiags(inPad, outPad)
	dst = append(dst, 1)
	if giants > 1 {
		dst = append(dst, baby)
	}
	for s := inPad / 2; s >= outPad; s >>= 1 {
		dst = append(dst, s)
	}
	return dst
}

// BabySteps returns rotations 0..baby-1 of ct (refreshed if it has no level to spend), each one
// rotation by 1 of the previous, so the whole BSGS needs Galois keys for 1 and the baby step only.
func (c *CKKSContext) BabySteps(ct *rlwe.Ciphertext, inPad, outPad int) ([]*rlwe.Ciphertext, error) {
	ct, err := c.Ready(ct, 1)
	if err != nil {
		return nil, err
	}
	_, baby, _ := matVecDiags(inPad, outPad)
	rots := make([]*rlwe.Ciphertext, baby)
	rots[0] = ct
	for b := 1; b < baby; b++ {
		r, err := c.RotateLeft(rots[b-1], 1)
		if err != nil {
			return nil, fmt.Errorf("baby step %d: %w", b, err)
		}
		rots[b] = r
	}
	return rots, nil
}

// MatVecBSGS computes y = W x (+ bias) in one level (Halevi-Shoup diagonals, baby-step giant-step).
// x is padded to inPad and tiled across c.Slots; W is row-major [dOut x dIn]; y comes out padded
// to outPad and tiled across c.Slots. babies are BabySteps(x, inPad, outPad), shareable across
// projections of the same input. The result has scale targetScale exactly.
func (c *CKKSContext) MatVecBSGS(
	babies []*rlwe.Ciphertext,
	W []float64,
	dOut, dIn, inPad, outPad int,
	bias []float64,
	targetScale rlwe.Scale,
) (*rlwe.Ciphertext, error) {
	if len(W) != dOut*dIn {
		return nil, fmt.Errorf("weight length %d != dOut(%d)*dIn(%d)", len(W), dOut, dIn)
	}
	if dIn > inPad || dOut > outPad || c.Slots%inPad != 0 || c.Slots%outPad != 0 {
		return nil, fmt.Errorf("matvec shape [%d x %d] does not fit pads in=%d out=%d slots=%d", dOut, dIn, inPad, outPad, c.Slots)
	}
	_, baby, giants := matVecDiags(inPad, outPad)
	if len(babies) != baby {
		return nil, fmt.Errorf("matvec needs %d baby steps of its input, got %d", baby, len(babies))
	}
	ct := babies[0]
	if ct.Level() < 1+c.reserve() {
		return nil, fmt.Errorf("matvec input at level %d; BabySteps should have refreshed it", ct.Level())
	}

	slots := c.Slots
	level := ct.Level()
	ptScale := computeCompensatedPlainScale(c.Params, ct.Scale, level, targetScale)
	groups := make([]*rlwe.Ciphertext, giants)

	err := c.ParallelFor(giants, func(g int, w *CKKSContext) error {
		giantShift := g * baby
		pt := ckks.NewPlaintext(w.Params, level)
		pt.LogDimensions = ct.LogDimensions
		pt.Scale = ptScale
		diag := make([]float64, slots)
		var acc *rlwe.Ciphertext
		for b := 0; b < baby; b++ {
			nonZero := false
			for slot := 0; slot < slots; slot++ {
				// After the giant rotation, slot `slot` lands at r = slot - giantShift, where it must
				// hold W[r][r + giantShift + b] times babies[b][slot] = x[slot + b].
				row := ((slot - giantShift) & (slots - 1)) & (outPad - 1)
				col := (slot + b) & (inPad - 1)
				v := 0.0
				if row < dOut && col < dIn {
					v = W[row*dIn+col]
				}
				diag[slot] = v
				nonZero = nonZero || v != 0
			}
			if !nonZero {
				continue
			}
			if err := w.Encoder.Encode(diag, pt); err != nil {
				return fmt.Errorf("encode diag g=%d b=%d: %w", g, b, err)
			}
			if acc == nil {
				var err error
				if acc, err = w.Eval.MulNew(babies[b], pt); err != nil {
					return fmt.Errorf("diag mul g=%d b=%d: %w", g, b, err)
				}
			} else if err := w.Eval.MulThenAdd(babies[b], pt, acc); err != nil {
				return fmt.Errorf("diag muladd g=%d b=%d: %w", g, b, err)
			}
		}
		if acc != nil {
			if err := w.Eval.Rescale(acc, acc); err != nil {
				return fmt.Errorf("rescale giant %d: %w", g, err)
			}
			acc.Scale = targetScale
		}
		groups[g] = acc
		return nil
	})
	if err != nil {
		return nil, err
	}

	// Horner over giant steps: total = sum_g Rot_{g*baby}(groups[g]) with one Galois key.
	var total *rlwe.Ciphertext
	for g := giants - 1; g >= 0; g-- {
		if total != nil {
			if total, err = c.RotateLeft(total, baby); err != nil {
				return nil, fmt.Errorf("giant rot: %w", err)
			}
		}
		if groups[g] == nil {
			continue
		}
		if total == nil {
			total = groups[g]
		} else if err := c.Eval.Add(total, groups[g], total); err != nil {
			return nil, err
		}
	}
	if total == nil {
		total = ckks.NewCiphertext(c.Params, 1, level-1)
		*total.MetaData = *ct.MetaData
		total.Scale = targetScale
	}

	for s := inPad / 2; s >= outPad; s >>= 1 {
		rot, err := c.RotateLeft(total, s)
		if err != nil {
			return nil, fmt.Errorf("fold rot %d: %w", s, err)
		}
		if err := c.Eval.Add(total, rot, total); err != nil {
			return nil, err
		}
	}
	if len(bias) > 0 {
		if err := c.Eval.Add(total, TileVector(bias, outPad, slots), total); err != nil {
			return nil, fmt.Errorf("add bias: %w", err)
		}
	}
	c.RecordLevel(total)
	return total, nil
}
