package main

import (
	"sync/atomic"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// opStats counts the CKKS primitives a circuit runs, so its cost can be re-priced with another
// backend's per-primitive timings. Shared by a context and its worker copies.
type opStats struct {
	rotations, ctMuls, ptMuls, constMuls, rescales, encodes, polyEvals atomic.Int64
}

// OpCounts is a snapshot of opStats. CtMuls are ciphertext products with relinearization;
// PtMuls multiply by an encoded plaintext vector; ConstMuls by a scalar; Rescales count every
// rescale (each CtMul and PtMul group is followed by one); Encodes count plaintext encodings.
type OpCounts struct {
	Rotations int64 `json:"rotations"`
	CtMuls    int64 `json:"ct_muls"`
	PtMuls    int64 `json:"pt_muls"`
	ConstMuls int64 `json:"const_muls"`
	Rescales  int64 `json:"rescales"`
	Encodes   int64 `json:"encodes"`
	PolyEvals int64 `json:"poly_evals"`
}

func (s *opStats) snapshot() OpCounts {
	return OpCounts{
		Rotations: s.rotations.Load(), CtMuls: s.ctMuls.Load(), PtMuls: s.ptMuls.Load(),
		ConstMuls: s.constMuls.Load(), Rescales: s.rescales.Load(), Encodes: s.encodes.Load(),
		PolyEvals: s.polyEvals.Load(),
	}
}

// Sub returns c - o.
func (c OpCounts) Sub(o OpCounts) OpCounts {
	return OpCounts{
		Rotations: c.Rotations - o.Rotations, CtMuls: c.CtMuls - o.CtMuls, PtMuls: c.PtMuls - o.PtMuls,
		ConstMuls: c.ConstMuls - o.ConstMuls, Rescales: c.Rescales - o.Rescales, Encodes: c.Encodes - o.Encodes,
		PolyEvals: c.PolyEvals - o.PolyEvals,
	}
}

// countingEvaluator is the evaluator Lattigo's polynomial evaluator runs on: it counts the
// products and rescales inside a Chebyshev evaluation.
type countingEvaluator struct {
	*ckks.Evaluator
	st *opStats
}

func (e countingEvaluator) count(op1 rlwe.Operand) {
	switch op1.(type) {
	case *rlwe.Ciphertext:
		e.st.ctMuls.Add(1)
	case *rlwe.Plaintext:
		e.st.ptMuls.Add(1)
	default:
		e.st.constMuls.Add(1)
	}
}

func (e countingEvaluator) Mul(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	e.count(op1)
	return e.Evaluator.Mul(op0, op1, opOut)
}

func (e countingEvaluator) MulNew(op0 *rlwe.Ciphertext, op1 rlwe.Operand) (*rlwe.Ciphertext, error) {
	e.count(op1)
	return e.Evaluator.MulNew(op0, op1)
}

func (e countingEvaluator) MulRelin(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	e.count(op1)
	return e.Evaluator.MulRelin(op0, op1, opOut)
}

func (e countingEvaluator) MulRelinNew(op0 *rlwe.Ciphertext, op1 rlwe.Operand) (*rlwe.Ciphertext, error) {
	e.count(op1)
	return e.Evaluator.MulRelinNew(op0, op1)
}

func (e countingEvaluator) MulThenAdd(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	e.count(op1)
	return e.Evaluator.MulThenAdd(op0, op1, opOut)
}

func (e countingEvaluator) Rescale(op0, op1 *rlwe.Ciphertext) error {
	e.st.rescales.Add(1)
	return e.Evaluator.Rescale(op0, op1)
}
