# Full post-training on the WS3 corpus (2026-12-10)

The P1 recipe from gate v2, run at full length on WS3's corpus (`mbdalpha/nemotron-4b-fhe-distill` @ `b55c8ee8`), then
recalibrated downstream of itself, swept for cheaper circuits, and scored with `eval_fhe.py` seed 0. Weights and
circuits: private `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48` (P1 is the root
`fhe_circuit_config.json`; `circuits/` holds P1, P1.5, P2 and the two no-Newton points).

## Seed-0 benchmarks

`eval_fhe.py` seed 0, the same items as the base model's run (`../eval/base_seed0_both_medium.json`, row hashes
match): GSM8K 200, ARC-Challenge 250, IFEval 100, fresh_eval_v1 300 (250 graded), WikiText-103 64 x 1024 tokens.
Circuit rows: alpha 1, no clamp, attention exact. Reports and per-item responses in `eval/`.

| Model / mode | GSM8K | ARC-C | IFEval | fresh_eval_v1 | WikiText ppl | CKKS levels | Refreshes/token |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Base, stock ops | 91.5 | 87.2 | 88.0 | 29.6 | 13.33 | - | - |
| Trained, stock ops (Halo check #4) | 91.5 | 86.0 | **83.0** | 28.4 | 13.68 | - | - |
| Trained, P1 | 88.0 | 82.0 | 76.0 | 25.6 | 14.10 | 689 | 63 |
| Trained, P2 | 86.5 | 82.0 | 75.0 | 25.6 | 14.12 | 955 | 87 |
| Trained, P2 without Newton steps | 87.5 | 81.2 | 75.0 | 21.6 | 14.42 | 763 | 70 |
| Gate-v2 pilot P1c (300 steps), stock ops | 92.0 | 84.0 | 82.0 | 40.0 | 13.18 | - | - |
| Gate-v2 pilot P1c, its P1 circuit | 86.5 | 80.0 | 67.0 | 33.6 | 13.90 | 689 | 63 |

Against the 300-step pilot (`eval/eval_p1c_p1.json`, same items, paired sign tests) the full run under P1 is ahead on
IFEval (14 items gained, 5 lost, p = 0.064), level on GSM8K and ARC-C, and behind on fresh_eval_v1 (28/48, p = 0.029).
The fresh_eval_v1 gap is all in its 100 `exact_numeric` items, where the pilot scores 42% with stock ops against the
base model's 17% and the full run's 12%: the pilot works the arithmetic step by step, the base model and the full run
often answer with a bare `\boxed{}`. The pilot's mix held GSM8K train solutions; the corpus did not move this style.
The pilot also misses check #4 on IFEval (82.0), and 2 of its items went non-finite under its circuit (the full run
under P1: none).

Halo check #4 (stock ops within 3 points of base): GSM8K, ARC-C and fresh_eval_v1 pass, WikiText ppl is 2.7% higher,
and **IFEval misses it at -5.0** (7 items lost, 2 gained against base; two-sided sign test p = 0.18 at 100 items).
Under P1 the losses against base are significant on ARC-C (18 lost, 5 gained, p = 0.011), IFEval (13/1, p = 0.002)
and fresh_eval_v1 (15/5, p = 0.041), not on GSM8K (15/8, p = 0.21).

No WikiText window went non-finite under any circuit, and no generated item under P1. Under both P2 circuits one IFEval
answer (`ifeval:233`) overflowed mid-sentence and scores as failed: 1 of 550 generated items.

## Recalibration sweep (`recal/report.json`)

Each variant calibrated downstream of itself on 128 rows of the corpus's calib split (68,888 tokens, drawn one
domain at a time), scored on gate v2's 32 WikiText-103 test windows and KL to the checkpoint's own stock ops on 12
held-out chat rows. The rule was fixed before the sweep: a cheaper variant is lossless when it stays finite, its ppl
is within 1% and its KL within 10% of its reference.

| Variant | WikiText ppl | Chat KL | CKKS levels | Refreshes/token | Verdict |
| :-- | --: | --: | --: | --: | :-- |
| Stock ops | 13.456 | - | - | - | |
| P1: soft norms deg 15 + 1 Newton step | 13.774 | 0.051 | 689 | 63 | reference |
| P1, no Newton step | 14.019 | 0.070 | 497 | 46 | +1.8% ppl: lossy |
| P1, degree-7 norms | 14.554 | 0.077 | 625 | 57 | lossy |
| P1, degree-7 norms, no Newton step | 15.666 | 0.136 | 433 | 40 | lossy |
| P1.5: + ReLU^2 deg 31 | 148717 | 10.8 | 774 | 71 | fails |
| P1.5: + ReLU^2 deg 63 | 14.030 | 0.077 | 791 | 72 | +1.7% ppl: lossy |
| **P1.5: + ReLU^2 deg 127** | 13.801 | 0.053 | 808 | 74 | lossless vs P1 (+0.2%) |
| P2: + SiLU deg 31 | 95.68 | 2.02 | 913 | 83 | fails |
| P2: + SiLU deg 63 | 14.232 | 0.069 | 934 | 85 | +3.1% ppl: lossy |
| **P2: + SiLU deg 127** | 13.800 | 0.053 | 955 | 87 | lossless vs P1.5 |
| P2, no Newton step | 14.046 | 0.072 | 763 | 70 | +1.8% ppl: lossy |

So degree 127 is still the lowest lossless degree for both activations, and the norms still need their Newton step.
Full training did move one thing: ReLU^2 at degree 63 with margin 3 overflowed during calibration on P1c's weights and
now calibrates and runs (ppl +1.7%). A soft norm without its Newton step costs 5 levels instead of 8 (degree 15 is 4,
the final multiply 1), so P2 without Newton steps saves 192 levels and 17 refreshes per token at about 1 point on
GSM8K/ARC-C and 4 on fresh_eval_v1.

## Training (`train/`)

2,000 steps x 16 conversations (32,000 rows, 37.6% of the train split, 18.3M tokens), one row per conversation cut at
1024 tokens, on one H200 in 10,049 s. P1 circuit at alpha 1 from step 0 with no clamps, every 2nd micro-batch anchored
to stock ops, lr 1.5e-5 cosine with 5% warmup, `--var-weight 0.2`, circuit recalibrated on 64 calib rows at steps
500/1000/1500 (128 ran out of memory next to the optimizer state). 4 of 16,000 circuit rows went non-finite and were
skipped; no automatic recalibration fired.

| Steps | Circuit KL | Stock-ops KL | L_var | p99 norm variance / median |
| :-- | --: | --: | --: | --: |
| 0-249 | 0.160 | 0.038 | 0.0127 | 107 |
| 1000-1249 | 0.080 | 0.038 | 0.0104 | 68 |
| 1750-1999 | 0.066 | 0.027 | 0.0102 | 66 |

## Bugs found and fixed on the way

- **Padding ran polynomials it was never fitted to** (`45e928db`). The first calibration on corpus rows overflowed at
  layer 40: pad positions are excluded from calibration, their norms overflow, and the Mamba padding mask and chunked
  scan multiply that by zero (0 * inf = NaN) into every position of the row. Padding is now marked plaintext and
  runs exact ops. Probes: `reports/padding-probe/`.
- **Cached decoding dropped all Mamba context under a circuit** (`b5c8e87c`). In transformers 5.26 the circuit's cache
  helpers replaced the cache's state dicts, so `has_previous_state` never flipped and every decode step restarted the
  conv window and SSM state; the cache also counted 4 tokens after a 12-token prefill, putting the first decoded token
  in the plaintext prefix. Before the fix, cached and uncached greedy decoding under P2 shared 2% of their text; after
  it, 81% (stock ops: 85%; the rest are bf16 near-ties, `eval/cache_check.json`). Every `eval_fhe.py` circuit score
  before this commit (WS4's base run included) decoded without Mamba context; the gate's scores decoded without the
  cache and are unaffected.
- **eval_fhe flagged finished rows** (`d64da20f`): padding fed to rows that had already answered overflowed and
  counted them as non-finite (188 of 200 GSM8K items under P1, 187 with a complete boxed answer). Accuracies were
  unaffected; the first eval was stopped after its P1 arm and rerun.

## Spend

Modal, this run: $20.33 at list price from client wall time, an upper bound (`../gate/modal_ledger.jsonl`, the 29
`full-*` entries): training $14.05, recalibration sweep $0.45, evals $4.47 (the stopped first eval $1.65 included),
smokes $0.89, probes and CPU tests $0.45, upload $0.02. One GPU container at a time throughout.
