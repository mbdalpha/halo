# P3-Selective: polynomial selective Mamba-2 decay on 028bf61e (2026-12-11)

P3-Selective replaces P3's static Mamba-2 decay with a per-head polynomial in the input-dependent step, and keeps
everything else as in P3: all 42 layers polynomial, no exact op, no clamp. On the seed-0 items of the gap ablation it
recovers 74% of the WikiText perplexity gap to stock ops, but only 45% of the GSM8K/ARC-C gap.

**Verdict: Step 1 FAILS the gate, so Step 2 (3-seed eval) did not run.** The gate needed at least 50% on mean(GSM8K,
ARC-C) and on ppl, with no non-finite values. Two more caveats weaken the result:

- The pre-registered design (degree 7) is numerically unstable and never produced a circuit. The scored circuit is
  the fallback, degree 15 with a stability rescale.
- Even that circuit has one non-finite window in the calibration diag's first 32 WikiText windows. The 64 judged
  windows happen to miss it.

## Step 1 results

`p3_all`, `exact_mamba_decay` and `stock` are the arms of `ablation_p3_exact_ops_raw/`. That run used the same model,
items and graders, and is the run P3_GAP_ABLATION.md reports. P3-Selective was scored in its own H100 container with
the same eval_fhe code and settings. Its item slices equal `eval/trained_s0_p3.json`'s (checked by
`summarize_p3_selective.py`). Deltas are paired per item, with a two-sided exact sign test.

| Arm | GSM8K (200) | vs p3_all (+/-, p) | ARC-C (250) | vs p3_all (+/-, p) | WikiText ppl (64 win) | non-finite |
| :-- | --: | :-- | --: | :-- | --: | --: |
| `p3_all` (static decay) | 87.5 | | 82.4 | | 14.119 | 0 |
| **P3-Selective** (`p3sel_d15st`) | **88.5** | +1.0 (+12/-10, 0.83) | **84.8** | +2.4 (+17/-11, 0.34) | **13.797** | 0 |
| `exact_mamba_decay` (upper bound) | 90.5 | +3.0 (+13/-7, 0.26) | 84.8 | +2.4 (+14/-8, 0.29) | 13.808 | 0 |
| `stock` | 91.5 | +4.0 (+13/-5, 0.096) | 86.0 | +3.6 (+14/-5, 0.064) | 13.684 | 0 |

Share of the `p3_all → stock` gap recovered:

| Arm | GSM8K | ARC-C | mean(GSM8K, ARC-C) (gate ≥ 50%) | WikiText ppl (gate ≥ 50%) |
| :-- | --: | --: | --: | --: |
| **P3-Selective** | 25% | 67% | **45% (fail)** | **74% (pass)** |
| `exact_mamba_decay` | 75% | 67% | 71% | 72% |

Against exact decay, P3-Selective's ARC-C is equal (6 gained, 6 lost). Its GSM8K is 2.0 points lower (1 gained, 5
lost, p = 0.22). Its ppl is slightly better than exact decay's. A likely reason: P3-Selective's other ops were
recalibrated downstream of the new decay, while the ablation arm kept P3's static-decay calibration.

Item agreement with stock: GSM8K 188/200 match stock (P3 182, exact decay 190), with 12 of stock's 13 gains recovered.
ARC-C 237/250 match (P3 231, exact decay 247), with 13 of 14 gains recovered.

The gate misses on GSM8K. One seed of 200 items carries about ±2 points of noise, and the composite gap is 3.8
points, so 45% against 50% is one GSM8K item. This is a near miss, not a clear pass, and the gate was fixed before
the run.

## Unclamped verification

Before this change the judged prefill clamped `dA` before the scan's log. It did so in `PolyMamba2Decay.forward` for
every poly_selective circuit, and for every encrypted position whenever a plaintext prefix is set. Decode never
clamped. So prefill and decode ran different arithmetic.

- **The clamp was not a no-op.** On the judged run, 7.0% of encrypted prefill decay values (14.6M of 210M) and 7.3%
  of decode values sit outside `[1e-4, 0.99999]`. The old clamp would have rewritten them.
- It also capped long-memory heads. Some heads of 028bf61e have `dA = 1 - 3e-9`, which `0.99999` would have cut to a
  roughly 10^5-token memory.
- **Now:** the scan takes a `ScanDecay`: `log|dA|`, plus masks of negative and of exactly-zero `dA`. Each product is
  `exp(sum log|dA|)` times the parity of its negatives, and 0 if the run holds a zero. Prefill is therefore the same
  recurrence decode runs, for any real `dA`. Training keeps its clamp.
- **Tests:** `test_prefill_is_the_recurrence_when_the_decay_polynomial_leaves_0_1` covers heads that are negative,
  exactly 0, above 1, and within 1e-5 of 1.
  - Prefill matches the token-by-token recurrence to < 1e-4.
  - With the old clamp patched back in, it fails at 1.45e-3.
  - Without the zero mask, it returns NaN.
- **Judged run, no hidden clamp:** 0 non-finite decay values on either path (`decay_telemetry` in
  `p3_selective/p3_selective_step1.json`).
  - Prefill: 3.3% negative, 104k exactly zero, 450 above 1.
  - Decode: 3.1% negative, 96k zero, 299 above 1.
  - `u` left its calibrated domain at 15 prefill and 64,410 decode positions. Most were in layer 2's decode, where
    generated text pushes `u` past the calibration rows.
  - The worst excursions were `dA = 3.50` (decode, layer 30, |t| = 1.27) and `dA = -2065` (prefill, layer 26,
    |t| = 1.55). Both are evaluated as is.

## What failed, and why the scored circuit is degree 15

The pre-registered design was degree 7 (the medium preset), Chebyshev interpolation, and a per-head `u` domain equal
to the observed range widened 25% at each end. It cannot calibrate. One head shows the problem: layer 31, head 81
sees `u` in [-21.2, 2.3]. That spans the whole step of `exp(A softplus(u))` from 1 to 0, which a degree-7
interpolant misses by up to 0.28. So `P_h(u) > 1` (up to 1.098) on 43% of that layer's positions. The recurrence then
amplifies its state by up to e^67.7 within one row, and fp32 overflows at the gated norm. Layer 2 already grows
e^14.7. A clamped prefill would have hidden this, and decode would still have diverged.

Three fallbacks were calibrated in the same container, in an order fixed before any of them was scored:

| Variant (P3 recipe +) | calibrates | worst growth | diag ppl (32 win) | non-finite positions | chat KL to stock (non-finite) |
| :-- | :-- | --: | --: | --: | --: |
| `p3sel`: deg 7 (pre-registered) | no: layer 31 overflow | e^67.7 | | | |
| `p3sel_st`: deg 7, `|P_h| ≤ 1` on the domain | yes | 1.0 | 18.06 | 1019 | 0.0527 (1773) |
| `p3sel_d15`: deg 15 | yes | e^3.1 | 18.08 | 1019 | 0.0090 (952) |
| **`p3sel_d15st`**: deg 15, `|P_h| ≤ 1` | yes | 1.0 | 17.90 | 1019 | **0.0076 (0)** |
| `p3` control: P3 recalibrated | yes | | 13.797 | 0 | 0.0534 (1773) |

The `decay_stable:1` rescale divides each head's `dA` polynomial by its peak `|value|` on the domain when that
exceeds 1. The result is another polynomial of the same degree, not a clamp.

- **The rule failed for every fallback.** The fixed rule was the first variant with no non-finite position in the
  diag. Every fallback scores one window, exactly 1,019 positions (1024 minus the 5-token prefix), as non-finite.
- **That window is not the decay.** The decay is in range for both degree-15 variants. Instead, 2.2e-6 of gated
  group-norm variances fall outside their soft-norm domain, where P3 has 0. One out-of-domain norm value is enough,
  and the Mamba scan spreads the NaN through the row.
- **Why `p3sel_d15st` was scored.** It is stable by construction, and it has the lowest held-out chat KL (7× below
  P3's) with 0 non-finite chat positions. That choice used calibration-side evidence only.
- **The judged slices.** The 64 judged windows are eval_fhe's seeded picks, not the diag's first 32. All 64 are
  finite. The bad window is a real fragility that the gate's slices did not hit.
- **The control.** The P3 control reproduces the on-file P3 sweep to the last digit (ppl 13.797270449356338, KL
  0.05342131108045578). The calibration pipeline is unchanged for static decay, and each selective variant differs
  from P3 only in the decay and the downstream refits it causes.

## CKKS cost (schema accounting, `ckks_budget.py`)

| Circuit | levels | refreshes / token | Mamba layer levels (decay, SSM) |
| :-- | --: | --: | --: |
| P3 (static decay) | 1191 | 109 | 29 (0, 2) |
| P3-Selective `p3sel_d15st` (deg 15) | 1296 (+105) | 118 (+9) | 34 (4, 3) |
| `p3sel_st` (deg 7, not scored) | 1275 (+84) | 116 (+7) | 33 (3, 3) |

Bootstraps are not measured. The brief's +21 bootstraps (one more `dA` bootstrap per Mamba layer per token, from the
`relaxed` poly_selective receipt in `../ckks/P1C_H100.md`), about +0.36 s/token on 8× H100 at 129.7 bits, is a model.
No encrypted run of P3-Selective exists. HEonGPU and Cheddar have no kernel yet for a degree-15 decay or for this
circuit's per-head domains.

## What this does not show

- **One seed.** The gate's miss on GSM8K is one item. Two more seeds would show whether 45% sits inside the noise,
  but the fixed gate says not to spend them.
- **A circuit robust to every window.** The degree-15 circuit is finite on the 64 judged windows but not on all of
  the diag's 32. Fixing that means wider gated-norm domains (`group_margin`) or a decay calibrated on wider `u`. Either
  would be another design, and tuning it against WikiText test windows would select on the test set.
- **Decode out-of-domain `u`.** Decode positions leave the domain (layer 2, 0.7% of decode positions) because the
  calibration rows are prefill text. Calibrating on generated tokens would cover them.

## Cost and reproduction

Modal spend: $1.43 of the $5.00 cap, one container at a time (`../gate/modal_ledger.jsonl`, `ws2-p3sel/*`). No app is
left running.

| Runs | GPU | Cost |
| :-- | :-- | --: |
| CPU tests (9 runs) | CPU | $0.09 |
| `step1` (128-row calibration, out of memory, P3 control included) | H100! | $0.07 |
| `calib`, `calib-stability`, `calib-stability2` | H200 | $0.84 |
| `step1-eval` | H100! | $0.43 |

P3's 128-row calibration needs more than 80 GB, as P3's own did, so calibration runs on an H200 and scoring on an
`H100!`.

	modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name ws2-p3sel/calib-stability2 \
	  --cmd "env STABILITY=1 bash competition/fhe_nemotron/results/final/scripts/p3_selective.sh calib"
	modal run competition/fhe_nemotron/modal_runner.py --gpu 'H100!' --name ws2-p3sel/step1-eval \
	  --cmd "bash competition/fhe_nemotron/results/final/scripts/p3_selective.sh eval \
	  /mnt/fhe/runs/ws2-p3sel/calib-stability2/fhe_circuit_config_p3sel_d15st.json"
	python competition/fhe_nemotron/results/final/scripts/summarize_p3_selective.py \
	  p3_selective/eval p3_selective/calib/report.json p3_selective/calib/ckks_budget.jsonl

Files in `p3_selective/`:

- `p3-selective-fhe-circuit-config.json`: the scored circuit, sha256 `38307c67…`, 3.7 MB. Not uploaded to HF.
- `p3_selective_step1.json`: paired summary, gate, decay telemetry and calibration variants.
- `eval/`: per-item responses, report, manifest and log.
- `calib/report.json`: diag of all four variants with per-head decay fits and growth.
- `calib/report_first_with_p3_control.json`: the run with the P3 control.
