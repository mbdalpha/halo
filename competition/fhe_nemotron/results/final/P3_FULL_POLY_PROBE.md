# P3: all 42 layers polynomial, attention included (2026-12-10)

The four attention softmaxes of `mbdalpha/nemotron-3-nano-4b-fhe@028bf61e` now run as polynomials with no retraining,
and the judged circuit scores the same as P2, which held them exact. Every op of all 42 layers is a polynomial,
calibrated out of sample, evaluated at alpha 1 with no clamp, with 0 non-finite positions. The weights are unchanged,
so stock-ops drift is zero by construction.

| Arm (same weights, `gate_eval.py`, H100) | WikiText-103 ppl (non-finite) | ARC-C (200) | GSM8K (64) | CKKS levels / refreshes |
| :-- | --: | --: | --: | --: |
| Stock ops | 13.456 (0) | 84.0 | 82.8 | n/a |
| P2: attention exact | 13.800 (0) | 77.5 | 75.0 (48/64) | 955 / 87 |
| **P3: staged attention, 2 Newton steps** | **13.797 (0)** | **77.5** | **76.6 (49/64)** | **1191 / 109** |
| P3b: staged attention, 3 Newton steps | 13.802 (0) | 77.5 | not run | 1231 / 112 |

Verdict: **GO** for P3 as the full-polynomial circuit in plaintext judged mode. It is not yet run under encryption;
see "Not shown".

## What failed, and why

The hypothesis was that softmax fails because a Chebyshev `exp` dips negative and drives `Z <= 0`, so a kernel that is
non-negative by construction would fix it. Squaring does make every weight non-negative, but the sweep falsified
the idea that negativity was the problem (`scripts/diag.sh`, all other ops on P2's recipe, judged, 32 windows):

| Design (u = score less the row's first-key score) | ppl | non-finite | chat KL | attention TV to softmax, worst head |
| :-- | --: | --: | --: | --: |
| A `(u + b)^2`, b per head | 35.1 | 0 | 0.51 | 0.75 |
| B `relu(u + b)^2`, g degree 31 | 32.3 | 2,038 | 0.22 | 0.45 |
| C `exp(u/2)^2`, g degree 15 | calibration overflow (layer 32 row sums) | | | |
| C `exp(u/2)^2`, g degree 31 | 48.8 | 0 | every chat row non-finite | 0.50 |
| C `exp(u/32)^32`, g degree 7 | 48.8 | 0 | every chat row non-finite | 0.50 |
| same, static shift instead of first key | 13,940 | 23,437 | 1.15 | 0.50 |

(TV is the total-variation distance between the circuit's attention row and the exact softmax on calibration rows.)

- A and B normalize fine, but their kernel shapes are far from softmax. The exact kernel alone is 0.23 to 0.54 TV
  from the softmax, so no fit can recover it.
- C's kernel is exact: g fits to 1.6e-6, and the exact kernel's TV is 0. Its division by Z fails. Each row's maximum
  sits up to about 35 logits above its first key (99th percentile 18), so `Z = sum exp(u)` spans about 11 decades (5e-3 to 3e9). No polynomial
  `1/Z` covers that, the soft inverse goes negative, and rows blow up. The earlier `pow_exp` attempts were also
  non-negative and failed the same way.
- Squaring once is also fragile outside the calibrated range. On a [-85, 15] domain, a key 10% below the calibrated
  minimum gets weight 4.5e4 under `exp(u/2)^2` at degree 31, and 5e-42 under `exp(u/32)^32` at degree 7.

## The fix: divide between the squarings

Start from `t = g(u) / (a + b n)`, with `g ~ exp(u/32)` (degree 7) and a plaintext count scale. Then, five times:
`t = t^2`, then `t = t / sum(t)`, with `1/z` a per-stage, per-head Chebyshev series plus Newton steps. The result is
proportional to `exp(u)`, so it is the softmax. Each divisor is the sum of squares of a near-distribution, so it stays
in `[1/n, 1]` however far the logits spread. A stage's scalar error rescales the whole row and the next stage
cancels it, so only the last stage's error remains.

Two details decided whether it works:

- **Each stage's domain must cover 1.** Calibration rows are still flat in the early stages, where observed sums top
  out near 0.2. A WikiText row with one dominant key reaches 1. With observed-range domains, every WikiText position
  went non-finite (`staged15` in the summary), even with only attention polynomial. Newton diverged on that row, and
  the Mamba chunked scan spread the NaN to every position through `0 * NaN` in its masked products
  (`scripts/debug_nonfinite.py`, $0.06).
- **The 1/z series must be degree 31, fitted for relative error.** It is a least-squares fit of `z p(z) ~ 1` on the
  samples plus a log-uniform grid. At degree 15, `z p(z)` leaves (0, 2) inside a 3.6-decade domain, so Newton
  diverges. At degree 31, calibration measures `z p(z)` in [0.12, 1.86] over every stage domain of every head.

Measured on calibration rows, the circuit's attention is within TV 1.8e-3 of the softmax in the worst head with 2
Newton steps per stage, and within 1.4e-5 with 3. With only attention polynomial and everything else exact, ppl is
13.458 against stock 13.456 and chat KL is 0.00056.

## CKKS cost (schema accounting, 11 usable levels per refresh)

Per attention layer the softmax replacement costs 59 levels: g (3), the count scale (1), and five stages of 11
(square 1, degree-31 `1/z` 5, two Newton steps 4, multiply 1). Subtracting the first key's score costs nothing: key
0 is in the 5-token plaintext prefix, so its score is a plaintext-weight inner product computed beside `q k^T`.
P3 totals 1191 levels and 109 refreshes per token, against P2's 955 and 87. That is 22 more refreshes, +25%. The
3-Newton variant costs 1231 and 112 for no measured gain.

## Not shown

- **No encrypted run.** WS5's HEonGPU verifier has no staged attention kernel. The 42-layer H100 receipt
  (`../ckks/FULL_42LAYER_H100.md`) refits its decode attention on each decode row, while P2's plaintext judging
  kept attention exact. P3 closes that gap in plaintext: the judged circuit is the one an encrypted run would
  execute. Its timing, and its error at CKKS precision on stage sums down to about 5e-4, are unmeasured.
- **One seed, small slices.** GSM8K-64 carries about ±5 pp of sampling error, and ARC-200 about ±3 pp. On
  GSM8K, P3 and P2 differ by one item. The P2 numbers in the brief (86.2 / 79.3 / 14.34) come from `eval_fhe.py`,
  a different harness. Compare within this table.
- **Chat KL harness.** It counts 1,773 of 4,788 chat positions as non-finite for every arm, P2 included, so its
  KL compares arms but is not absolute. WikiText ppl is the judged number.
- **No distillation.** Step 2 was skipped because zero-shot P3 already equals P2.
- **Arm names.** `gate_eval.py` names the arms `base_fhe_*` because the weights load from `--model` (028bf61e),
  not `--student`.

## Reproduce

All runs use one container at a time via `modal_runner.py`, and the circuits land on the `fhe-ws2-gate` volume.

```
modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name p3-diag2 \
  --cmd "bash competition/fhe_nemotron/results/final/p3/scripts/diag.sh"
modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name p3-diag-staged31 \
  --cmd "bash competition/fhe_nemotron/results/final/p3/scripts/diag_staged.sh"
modal run competition/fhe_nemotron/modal_runner.py --gpu H100 --name p3-gate --cmd "env \
  P3=/mnt/fhe/runs/p3-diag-staged31/fhe_circuit_config_st2.json \
  P2=/mnt/fhe/runs/p3-diag-staged31/fhe_circuit_config_p2.json \
  P3B=/mnt/fhe/runs/p3-diag-staged31/fhe_circuit_config_st3.json \
  bash competition/fhe_nemotron/results/final/p3/scripts/gate.sh"
```

`p3/p3-fhe-circuit-config.json` is the gated P3 circuit (`st2`, 1.5 MB). `p3/p3_probe_summary.json` (41 KB) holds every
sweep variant, per-layer attention TV, CKKS budgets, the gate arms and the Modal runs (`scripts/summarize.py`).
The `staged15` sweep ran `diag_staged.sh` at its commit 47a2f949, with degree-15 stage inverses and observed-range
domains.

## Runs and spend

Modal spend was $3.02 of the $6 cap, one container at a time: CPU tests $0.10 (5 runs), the first sweep $0.23
(every attention variant out of memory before the head-chunking fix), sweep `p3-diag2` $0.49, staged with degree 15
$0.29, debug $0.06, staged with degree 31 $0.31, gate $1.54. Another agent's IFEval screen held the GPU from 12:47 to
13:27 UTC, and this probe waited for it.
