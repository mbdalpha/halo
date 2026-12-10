# P2 stretch probe: polynomial activations on the P1c weights (2026-12-09)

Judged mode throughout: alpha=1, no clamp, 5-token plaintext prefix, static Mamba decay. Same `gate_eval.py` slices as
gate v2: WikiText-103 test 32 x 1024, ARC-Challenge test first 200, GSM8K test first 64 under a circuit (no KV cache)
or 256 with stock ops. One seed, one H100 run for the three circuit arms.

## Result

No training was needed. P2d (gate v2) failed because degree-5 activations cannot represent ReLU^2 and SiLU over their
input ranges, not because 400 steps were too few. Holding P1c's weights fixed and recalibrating the circuit with
degree-127 activations on a wider ReLU^2 domain keeps judged quality at P1's level:

| Arm (P1c weights) | Polynomial ops | WikiText ppl (non-finite pos.) | ARC-C | GSM8K-64 | CKKS levels | Refreshes/token |
| :-- | :-- | --: | --: | --: | --: | --: |
| Stock ops (plaintext check) | none | 12.84 (0) | 83.5 | 76.2 (256) | - | - |
| P1 | norms, gated norms, decays | 13.48 (0) | 79.0 | 82.8 (gate v2) | 689 | 63 |
| **P1.5** | P1 + ReLU^2 (deg 127) | **13.49 (0)** | **78.0** | **84.4** | 808 | 74 |
| **P2** | P1.5 + Mamba SiLU (deg 127) | **13.49 (0)** | **77.5** | **87.5** | 955 | 87 |
| Base, stock ops (gate v2) | none | 13.05 (0) | 84.5 | 77.3 (256) | - | - |

The plaintext row is the P1c checkpoint itself, unchanged here, so the gate-v2 drift holds: at most 1.1 pp below base
on any task. Sampling error is about 5 pp on GSM8K-64 and 3 pp on ARC-200; P2's GSM8K lead over P1 is within it.

Each arm runs every op family not listed as exact at alpha=1 with no clamp; attention stays exact in all three.
Circuits: `p2-fhe-circuit-config.json` and `p15-fhe-circuit-config.json`, recalibrated downstream of themselves on the
P1c checkpoint (`seq_calibrate.py`, spec
`norm:soft,norm_deg:15,norm_newton:1,norm_margin:3,group_margin:15,act:lsq,relu2_deg:127,relu2_margin:3[,silu_deg:127]`).

## What the sweeps showed (`diag9-*.json`, `diag10-*.json`, chat KL to the checkpoint's stock ops)

- ReLU^2 is the hard activation. Degree 7: ppl 112650. Degree 15: ppl 27.2, 2 dead windows. Its inputs reach |x| ~ 110
  in late layers while most sit near 0, so a low-degree least-squares fit is wrong in the bulk.
- Degree >= 31 at the default 0.25 margin overflows during calibration: an input just past the domain sends
  `T_d(t)`, `|t| > 1`, to about 1e8 at degree 63. Margin 1 still leaves 2 dead WikiText windows (out-of-range fraction
  3e-10). Margin 3 (domain 4x the calibrated max) at degree 127 has none, and degree 255 gains nothing (ppl 13.48).
  Margin 3 at degree 63 overflowed during calibration, so degree 127 is the smallest that held.
- SiLU needs degree 63 or more (degree 31: ppl 75.4; degree 63: 13.63; degree 127: 13.49 with ReLU^2).
- The fits are well conditioned: sum |c_k| is at most 1.031x the function's value at the domain edge for every ReLU^2
  and 1.14x for every SiLU, so CKKS coefficient scaling is close to that of the activation itself. The largest is
  layer 39's ReLU^2, domain 442, sum |c_k| = 2.0e5.

## CKKS depth (schema accounting, 11 usable levels per refresh)

Degree 127 costs 7 levels per activation. ReLU^2 adds 119 levels over P1 (17 MLPs at 7 levels each), and SiLU adds
147 more (21 Mamba conv SiLUs; the gate SiLU runs in parallel). At the measured 93-102 ms per HEonGPU bootstrap on
H100, P1.5's 74 refreshes come to about 7.2 s per token in bootstraps alone and P2's 87 to about 8.5 s, against P1's
6.1 s. The activation polynomials' own ciphertext multiplications are not in these figures, and HEonGPU has not run
a degree-127 activation yet.

## Evaluation speed

Eager Clenshaw makes `deg` passes over the activations. At degree 127 one MLP-sized call took 72.4 ms, and the first
gate run was stopped after an hour still inside the P2 arm's GSM8K. `FHE_FUSED_CHEBYSHEV=1` compiles the recurrence
into one kernel: 0.76 ms, with max difference 3.2e-7 of sum |c_k| across every activation in the P2 circuit
(`scripts/bench_cheb.py`). The gate run uses it for every 1-D Chebyshev evaluation, block norms included, which moved
P1's numbers from 13.47 / 78.5 (gate v2, eager) to 13.48 / 79.0.

## Not done

Warm-start training with an activation homotopy was planned but not run: the zero-shot circuits already match P1 on
every judged metric, so there was no gap for it to close, and training could only add plaintext drift. Full training
of P1.5 or P2 would recalibrate after training, as P1 does.

Modal spend for this probe: $6.39 (`../../modal_ledger.jsonl`: diag-v9-p2zero, diag-v10-relu2, the aborted
gate-p2-zeroshot, gate-p2-fused, tests-v11-p2).
