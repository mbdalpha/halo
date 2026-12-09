# Day-1 gate v2: judged-mode stability (2026-12-09)

Judged mode throughout: alpha=1, no clamp, 5-token plaintext prefix (the chat template's opening tokens), static
Mamba decay. Slices from `gate_eval.py`: WikiText-103 test 32 x 1024 tokens, ARC-Challenge test first 200, GSM8K test
first 64 (circuit, decoded without cache) or 256 (stock ops). One seed. Every number below is in the JSON files here.

## What broke, and what fixed it

The paused pilot trained with straight-through clamps and an exact rsqrt outside each norm's domain, so the 0.03% of
tokens past a degree-7 Chebyshev rsqrt only exploded at eval. Measured on the base weights (`../diag-v5..v7`, all
designs calibrated downstream of themselves with `seq_calibrate.py`):

- Static and Newton norms overflow during calibration. Without per-token normalization an outlier token compounds
  through the ReLU^2 MLPs.
- A Chebyshev rsqrt on a wide domain has uniform error in `v`, so it amplifies rare high-variance tokens: 6/16
  windows non-finite.
- A soft norm fits `sqrt(v) p(v) ~ 1` by least squares with a bounded envelope over the whole domain (degree 15,
  then one Newton step). Outliers inside the domain are squashed, not amplified. Chat KL 0.41 on base weights.
- Polynomial attention (`pow_exp`, static or soft 1/Z) kills 9-10/16 windows even alone, and the full circuit
  overflows during calibration.

The remaining dead windows came from one place. `probe_dead_windows.py` traced all 5 in the first trained pilot to
the layer-35 Mamba gated group norm, 1.03-1.9x past its domain on rare tokens (romanized Japanese names), which then
sent the layer-36 norm 1e11x past its own. A separate group-norm margin (16x the calibrated variance max, block norms
4x) closes it.

The working recipe:

1. Downstream calibration.
2. Soft norms.
3. Training exactly as judged, with no clamps.
4. A plaintext anchor on half the micro-batches, at lr 1.5e-5.
5. Polynomials kept finite on prefix positions (an earlier version's `0 * inf` NaN gradients).
6. Post-training recalibration with the wider group margin.

## Results

P1 is the partial circuit: all 43 block/final norms, all 21 Mamba gated norms and all 21 Mamba decays polynomial;
ReLU^2, Mamba SiLU and attention softmax exact. P2 makes ReLU^2 and SiLU polynomial too (degree-5 least squares), with
attention still exact. All rows were measured in the same H100 run except P2d (H200), whose own base row is 13.05 / 84.0
/ 76.95.

| Arm | WikiText ppl (non-finite pos.) | ARC-C | GSM8K |
| :-- | --: | --: | --: |
| Base, stock ops | 13.05 (0) | 84.5 | 77.3 (256) |
| Base weights under P1 circuit (Base-FHE) | 16.84 (0) | 57.5 | 26.6 (64) |
| P1c, stock ops (plaintext check) | 12.84 (0) | 83.5 | 76.2 (256) |
| **P1c under P1 circuit (judged)** | **13.47 (0)** | **78.5** | **82.8 (64)** |
| P1b, stock ops | 12.94 (0) | 81.0 | 78.1 (256) |
| P1b under P1 circuit (judged) | 13.32 (0) | 76.5 | 79.7 (64) |
| P2d, stock ops | 12.99 (0) | 84.5 | 80.5 (256) |
| P2d under P2 circuit (judged) | 268.6 (0) | 25.5 | 0.0 (64) |
| Paused pilot, judged (for reference) | 131072 (all) | 26.0 | 0.0 (64) |

P1b: lr 3e-5 with every 4th micro-batch anchored; its plaintext ARC fell 3.5 pp, and its stock-ops KL ended at 0.050.
P1c: lr 1.5e-5 with every 2nd micro-batch anchored; stock-ops KL 0.022, circuit KL 0.068 (means over the last 20
steps). Both trained with the 4x group margin and skipped the rows it blew up on: 130/3600 (P1b) and 68/2400 (P1c).
P2d trained 400 steps in judged mode from step 1 and never produced a non-finite row; its circuit KL fell from 5.85
(step 10) to 2.96 (mean of the last 20 steps), still far from usable.

`gate-verdict.jsonl` scores P1c at 5 of 6 checks. The failure is "ARC >= Base-FHE + 30 pp": the P1 circuit does not
collapse the base model (57.5), so the bar is 87.5, above the base model's own 84.5. GSM8K clears Base-FHE by 56 pp.
Sampling error is about 5 pp on GSM8K-64 and 3 pp on ARC-200.

## CKKS depth (schema accounting, 11 usable levels per refresh)

Each soft norm costs 8 levels: Chebyshev degree 15 (4), one Newton step (3), and the final multiply (1). The old
degree-7 norm cost 4.

| Circuit | Levels of polynomial ops | Refreshes per token |
| :-- | --: | --: |
| P1 (ReLU^2, SiLU and attention held exact) | 689 | 63 |
| P2 (attention held exact) | 803 | 73 |
| Full circuit, same degrees | 789-827 | 72-76 |

At the measured 93-102 ms per HEonGPU bootstrap on H100, P1's 63 refreshes come to about 6 s per token in bootstraps
alone at batch 1.
