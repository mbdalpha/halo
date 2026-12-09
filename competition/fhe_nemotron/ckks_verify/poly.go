package main

import (
	"fmt"
	"math"
	"math/big"

	ckkspoly "github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	commonpoly "github.com/tuneinsight/lattigo/v6/circuits/common/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// ChebPolySpec defines a 1D Chebyshev polynomial sum_{k=0}^{d} c_k T_k(t)
// where t = (2*x - (hi + lo)) / (hi - lo) maps [lo, hi] -> [-1, 1].
type ChebPolySpec struct {
	Deg    int       `json:"deg"`
	Lo     float64   `json:"lo"`
	Hi     float64   `json:"hi"`
	Coeffs []float64 `json:"cheb_coeffs"`
}

// EvalChebyshevPlain evaluates a Chebyshev polynomial in float64 via exact Clenshaw recurrence.
func EvalChebyshevPlain(x, lo, hi float64, coeffs []float64) float64 {
	if len(coeffs) == 0 {
		return 0
	}
	if len(coeffs) == 1 {
		return coeffs[0]
	}
	span := hi - lo
	t := (2.0*x - (hi + lo)) / span
	if len(coeffs) == 2 {
		return coeffs[0] + coeffs[1]*t
	}
	// Clenshaw recurrence for sum_{k=0}^d c_k T_k(t)
	var b1, b2 float64
	for k := len(coeffs) - 1; k >= 1; k-- {
		b0 := 2.0*t*b1 - b2 + coeffs[k]
		b2 = b1
		b1 = b0
	}
	return t*b1 - b2 + coeffs[0]
}

// ChebDepth returns the multiplicative depth of evaluating a degree-d Chebyshev polynomial
// on an ALREADY normalized input t in [-1, 1] via Lattigo Paterson-Stockmeyer.
func ChebDepth(deg int) int {
	if deg <= 0 {
		return 0
	}
	if deg == 1 {
		return 1
	}
	return int(math.Ceil(math.Log2(float64(deg + 1))))
}

// slotCoeffGetter implements commonpoly.CoefficientGetter[*bignum.Complex] sized
// dynamically to ct.Slots() so PolynomialVector works for both sparse and full slot counts.
type slotCoeffGetter struct {
	values []*bignum.Complex
}

func (g *slotCoeffGetter) GetVectorCoefficient(pol commonpoly.PolynomialVector, k int) []*bignum.Complex {
	for j := range g.values {
		g.values[j] = nil
	}
	for i, p := range pol.Value {
		if k < len(p.Coeffs) {
			c := p.Coeffs[k]
			for _, slot := range pol.Mapping[i] {
				if slot >= 0 && slot < len(g.values) {
					g.values[slot] = c
				}
			}
		}
	}
	return g.values
}

func (g *slotCoeffGetter) GetSingleCoefficient(pol commonpoly.Polynomial, k int) *bignum.Complex {
	return pol.Coeffs[k]
}

func newSlotPolyEvaluator(params ckks.Parameters, eval *ckks.Evaluator, slots int) *ckkspoly.Evaluator {
	pe := ckkspoly.NewEvaluator(params, eval)
	pe.Evaluator.CoefficientGetter = &slotCoeffGetter{
		values: make([]*bignum.Complex, slots),
	}
	return pe
}

// NormalizeToChebDomain maps ct from [lo, hi] -> [-1, 1]: t = (2/(hi-lo))*ct - (hi+lo)/(hi-lo).
// If lo == -1 && hi == 1, returns ct.CopyNew() at 0 extra levels.
func NormalizeToChebDomain(ctx *CKKSContext, ct *rlwe.Ciphertext, lo, hi float64) (*rlwe.Ciphertext, error) {
	if math.Abs(lo+1.0) < 1e-12 && math.Abs(hi-1.0) < 1e-12 {
		return ct.CopyNew(), nil
	}
	span := hi - lo
	if span <= 0 {
		return nil, fmt.Errorf("invalid Chebyshev interval [%.6g, %.6g]", lo, hi)
	}
	scale := 2.0 / span
	offset := -(hi + lo) / span
	out, err := ctx.MulScalarRescale(ct, scale, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("normalize cheb scale: %w", err)
	}
	if math.Abs(offset) > 0 {
		if err := ctx.Eval.Add(out, offset, out); err != nil {
			return nil, fmt.Errorf("normalize cheb offset: %w", err)
		}
	}
	return out, nil
}

// EvalChebyshevNormalized evaluates sum_{k=0}^d c_k T_k(t) on a ciphertext t ALREADY
// normalized to [-1, 1], using Lattigo's Paterson-Stockmeyer polynomial evaluator.
func EvalChebyshevNormalized(ctx *CKKSContext, t *rlwe.Ciphertext, coeffs []float64) (*rlwe.Ciphertext, error) {
	if len(coeffs) == 0 {
		return nil, fmt.Errorf("empty Chebyshev coefficients")
	}
	deg := len(coeffs) - 1
	needed := ChebDepth(deg)
	var err error
	t, err = ctx.RefreshIfNeeded(t, needed)
	if err != nil {
		return nil, fmt.Errorf("refresh before cheb(deg=%d): %w", deg, err)
	}

	if deg == 0 {
		// Constant polynomial: zero out slots and add c_0.
		out := ckks.NewCiphertext(ctx.Params, 1, t.Level())
		*out.MetaData = *t.MetaData
		out.Scale = ctx.Params.DefaultScale()
		if err := ctx.Eval.Add(out, coeffs[0], out); err != nil {
			return nil, err
		}
		return out, nil
	}
	if deg == 1 {
		out, err := ctx.MulScalarRescale(t, coeffs[1], ctx.Params.DefaultScale())
		if err != nil {
			return nil, err
		}
		if err := ctx.Eval.Add(out, coeffs[0], out); err != nil {
			return nil, err
		}
		ctx.RecordLevel(out)
		return out, nil
	}

	poly := bignum.NewPolynomial(bignum.Chebyshev, coeffs, [2]float64{-1, 1})
	pe := ckkspoly.NewEvaluator(ctx.Params, ctx.Eval)
	out, err := pe.Evaluate(t, poly, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("evaluate cheb(deg=%d) at level %d: %w", deg, t.Level(), err)
	}
	ctx.RecordLevel(out)
	return out, nil
}

// EvalChebyshev evaluates a 1D Chebyshev polynomial on [lo, hi] directly on ct.
func EvalChebyshev(ctx *CKKSContext, ct *rlwe.Ciphertext, lo, hi float64, coeffs []float64) (*rlwe.Ciphertext, error) {
	extra := 0
	if math.Abs(lo+1.0) >= 1e-12 || math.Abs(hi-1.0) >= 1e-12 {
		extra = 1
	}
	needed := ChebDepth(len(coeffs)-1) + extra
	var err error
	ct, err = ctx.RefreshIfNeeded(ct, needed)
	if err != nil {
		return nil, fmt.Errorf("refresh before cheb [%g,%g] deg=%d: %w", lo, hi, len(coeffs)-1, err)
	}
	t, err := NormalizeToChebDomain(ctx, ct, lo, hi)
	if err != nil {
		return nil, err
	}
	return EvalChebyshevNormalized(ctx, t, coeffs)
}

// EvalChebyshevVectorNormalized evaluates a per-slot vector of same-degree Chebyshev
// polynomials on a ciphertext t ALREADY normalized slotwise to [-1, 1].
// mapping maps polyIndex -> []slotIndices.
func EvalChebyshevVectorNormalized(ctx *CKKSContext, t *rlwe.Ciphertext, polys [][]float64, mapping map[int][]int) (*rlwe.Ciphertext, error) {
	if len(polys) == 0 {
		return nil, fmt.Errorf("empty polynomial vector")
	}
	deg := len(polys[0]) - 1
	needed := ChebDepth(deg)
	var err error
	t, err = ctx.RefreshIfNeeded(t, needed)
	if err != nil {
		return nil, fmt.Errorf("refresh before cheb vector(deg=%d): %w", deg, err)
	}

	slots := t.Slots()
	if deg == 0 {
		c0 := make([]float64, slots)
		for idx, sl := range mapping {
			for _, s := range sl {
				if s >= 0 && s < slots {
					c0[s] = polys[idx][0]
				}
			}
		}
		out := ckks.NewCiphertext(ctx.Params, 1, t.Level())
		*out.MetaData = *t.MetaData
		out.Scale = ctx.Params.DefaultScale()
		if err := ctx.Eval.Add(out, c0, out); err != nil {
			return nil, err
		}
		return out, nil
	}
	if deg == 1 {
		c0 := make([]float64, slots)
		c1 := make([]float64, slots)
		for idx, sl := range mapping {
			for _, s := range sl {
				if s >= 0 && s < slots {
					c0[s] = polys[idx][0]
					c1[s] = polys[idx][1]
				}
			}
		}
		out, err := ctx.MulPlainRescale(t, c1, ctx.Params.DefaultScale())
		if err != nil {
			return nil, err
		}
		if err := ctx.Eval.Add(out, c0, out); err != nil {
			return nil, err
		}
		ctx.RecordLevel(out)
		return out, nil
	}

	bigPolys := make([]bignum.Polynomial, len(polys))
	for i, c := range polys {
		if len(c)-1 != deg {
			return nil, fmt.Errorf("poly vector degree mismatch at index %d: got %d, want %d", i, len(c)-1, deg)
		}
		bigPolys[i] = bignum.NewPolynomial(bignum.Chebyshev, c, [2]float64{-1, 1})
	}
	polyVec, err := ckkspoly.NewPolynomialVector(bigPolys, mapping)
	if err != nil {
		return nil, fmt.Errorf("build polynomial vector: %w", err)
	}
	pe := newSlotPolyEvaluator(ctx.Params, ctx.Eval, slots)
	out, err := pe.Evaluate(t, polyVec, ctx.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("evaluate cheb vector(deg=%d) at level %d: %w", deg, t.Level(), err)
	}
	ctx.RecordLevel(out)
	return out, nil
}

// EvalChebyshevVectorPairNormalized evaluates TWO same-degree Chebyshev polynomial vectors
// (e.g., Q_h(u) for dt and P_h(u) for dA in PolyMamba2Decay) sharing a SINGLE Chebyshev
// PowerBasis so T_2..T_d are computed only once!
func EvalChebyshevVectorPairNormalized(
	ctx *CKKSContext,
	t *rlwe.Ciphertext,
	polysA, polysB [][]float64,
	mapping map[int][]int,
) (*rlwe.Ciphertext, *rlwe.Ciphertext, error) {
	if len(polysA) == 0 || len(polysA) != len(polysB) {
		return nil, nil, fmt.Errorf("invalid polynomial vector pair lengths %d vs %d", len(polysA), len(polysB))
	}
	deg := len(polysA[0]) - 1
	if deg <= 1 {
		outA, err := EvalChebyshevVectorNormalized(ctx, t, polysA, mapping)
		if err != nil {
			return nil, nil, err
		}
		outB, err := EvalChebyshevVectorNormalized(ctx, t, polysB, mapping)
		return outA, outB, err
	}
	needed := ChebDepth(deg)
	var err error
	t, err = ctx.RefreshIfNeeded(t, needed)
	if err != nil {
		return nil, nil, fmt.Errorf("refresh before cheb pair(deg=%d): %w", deg, err)
	}

	buildVec := func(polys [][]float64) (ckkspoly.PolynomialVector, error) {
		bp := make([]bignum.Polynomial, len(polys))
		for i, c := range polys {
			if len(c)-1 != deg {
				return ckkspoly.PolynomialVector{}, fmt.Errorf("degree mismatch at %d: %d != %d", i, len(c)-1, deg)
			}
			bp[i] = bignum.NewPolynomial(bignum.Chebyshev, c, [2]float64{-1, 1})
		}
		return ckkspoly.NewPolynomialVector(bp, mapping)
	}
	vecA, err := buildVec(polysA)
	if err != nil {
		return nil, nil, err
	}
	vecB, err := buildVec(polysB)
	if err != nil {
		return nil, nil, err
	}

	slots := t.Slots()
	pe := newSlotPolyEvaluator(ctx.Params, ctx.Eval, slots)
	pb := commonpoly.NewPowerBasis(t, bignum.Chebyshev)

	outA, err := pe.EvaluateFromPowerBasis(pb, vecA, ctx.Params.DefaultScale())
	if err != nil {
		return nil, nil, fmt.Errorf("evaluate cheb pair A(deg=%d): %w", deg, err)
	}
	outB, err := pe.EvaluateFromPowerBasis(pb, vecB, ctx.Params.DefaultScale())
	if err != nil {
		return nil, nil, fmt.Errorf("evaluate cheb pair B(deg=%d): %w", deg, err)
	}
	ctx.RecordLevel(outA)
	ctx.RecordLevel(outB)
	return outA, outB, nil
}

// ScaleBigFloat computes target * Q_level / ctScale as an exact rlwe.Scale for
// zero-drift plaintext encoding.
func computeCompensatedPlainScale(params ckks.Parameters, ctScale rlwe.Scale, level int, targetScale rlwe.Scale) rlwe.Scale {
	qVal := new(big.Float).SetPrec(rlwe.ScalePrecision).SetUint64(params.Q()[level])
	num := new(big.Float).SetPrec(rlwe.ScalePrecision).Mul(&targetScale.Value, qVal)
	ptScale := new(big.Float).SetPrec(rlwe.ScalePrecision).Quo(num, &ctScale.Value)
	return rlwe.Scale{Value: *ptScale}
}
