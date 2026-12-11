# P3 gap ablation: hold one op family exact at a time (2026-12-11)

On seed 0, `mbdalpha/nemotron-3-nano-4b-fhe@028bf61e` under the P3 circuit trails stock ops by 4.0 points on GSM8K,
3.6 on ARC-C and 0.435 in WikiText-103 perplexity. Holding only the Mamba-2 decay exact recovers 75%, 67% and 72% of
those gaps. No other family recovers more than 25% of any of them.

**Verdict: NO-GO for Step 1 (on-policy GKD distillation) as the next spend. GO for a `poly_selective` decay probe.**
Most of the gap is the static decay. P3 replaces Mamba-2's input-dependent step `dt = softplus(dt_raw + dt_bias)`
with one plaintext constant per head (`mamba_decay_mode: "static"`), so the scan loses its selectivity. This is lost
capacity, not approximation error. 028bf61e was already distilled under static decay and still trails, so more
distillation into the same circuit is unlikely to close the gap.

## Results

One model load on one H100 runs every arm. The P3 circuit is `p3/p3-fhe-circuit-config.json` at alpha 1 with no
clamp and `FHE_FUSED_CHEBYSHEV=1`. Scoring uses eval_fhe.py's seed-0 items, graders and settings. Deltas are paired
per item against `p3_all`, with a two-sided exact sign test on gained and lost items. Recovery is
`(arm - p3_all) / (stock - p3_all)`.

| Arm (families held exact) | GSM8K (200) | Δ (+gained/-lost, p) | ARC-C (250) | Δ (+/-, p) | WikiText ppl (64 win, 0 NaN) |
| :-- | --: | :-- | --: | :-- | --: |
| `p3_all` (none) | 87.5 | | 82.4 | | 14.119 |
| `exact_mamba_decay` | **90.5** | **+3.0** (+13/-7, 0.26) | **84.8** | **+2.4** (+14/-8, 0.29) | **13.808** |
| `exact_norm` (pre-block RMSNorms) | 86.0 | -1.5 (+4/-7, 0.55) | 82.0 | -0.4 (+0/-1, 1.0) | 14.120 |
| `exact_mamba_norm` (gated group norm) | 88.5 | +1.0 (+10/-8, 0.81) | 82.0 | -0.4 (+3/-4, 1.0) | 14.009 |
| `exact_acts` (ReLU² + Mamba SiLU) | 87.0 | -0.5 (+6/-7, 1.0) | 82.0 | -0.4 (+0/-1, 1.0) | 14.097 |
| `exact_attn` (4 softmaxes) | 87.0 | -0.5 (+3/-4, 1.0) | 82.4 | 0.0 (+0/-0) | 14.119 |
| `stock` (all) | 91.5 | +4.0 (+13/-5, 0.096) | 86.0 | +3.6 (+14/-5, 0.064) | 13.684 |

Share of the `p3_all → stock` gap that each arm recovers:

| Arm | GSM8K | ARC-C | mean(GSM8K, ARC-C) | WikiText ppl |
| :-- | --: | --: | --: | --: |
| `exact_mamba_decay` | **75%** | **67%** | **71%** | **72%** |
| `exact_mamba_norm` | 25% | -11% | 8% | 25% |
| `exact_acts` | -12% | -11% | -12% | 5% |
| `exact_attn` | -12% | 0% | -7% | 0% |
| `exact_norm` | -38% | -11% | -25% | 0% |

The perplexity recoveries sum to 102%, so on this metric the families add up. The accuracy recoveries do not. With
one seed, an arm that only reshuffles items moves accuracy by 1 to 2 points either way. That noise explains the
negative shares: an exact op cannot cost accuracy except by chance item flips. All arms have 0 non-finite items and
0 non-finite WikiText windows.

**Item-level agreement with stock** is stronger evidence than the sign tests. On one seed, even the full stock-vs-P3
gap gives only p = 0.096 and 0.064.

| Arm | GSM8K items matching stock (P3: 182/200) | stock's 13 gains recovered | ARC-C items matching stock (P3: 231/250) | stock's 14 gains recovered |
| :-- | --: | --: | --: | --: |
| `exact_mamba_decay` | **190** | **12/13** | **247** | **14/14** (and all 5 stock losses) |
| `exact_mamba_norm` | 182 | 8/13 | 226 | 0/14 |
| `exact_acts` | 185 | 5/13 | 230 | 0/14 |
| `exact_attn` | 183 | 2/13 | 231 | 0/14 |
| `exact_norm` | 179 | 3/13 | 230 | 0/14 |

With decay exact, ARC-C's pass/fail pattern is almost exactly stock's. The other families move different items than
stock does.

## Checks

- **Slices**: the GSM8K, ARC-C and WikiText provenance (indices, row SHA-256, window indices) equals
  `eval/trained_s0_p3.json`'s. `summarize_p3_exact_ops.py` refuses to run otherwise.
- **Reproduction**: `p3_all` reproduces `eval/trained_s0_p3.json` byte for byte on all 200 GSM8K and 250 ARC-C outputs,
  and to the last digit on WikiText ppl (14.119469235828651). `stock` reproduces `eval/trained_s0_p15.json`
  plaintext the same way, with ppl 13.68396855906373.
- ARC-C uses eval_fhe.py's 250-item seed-0 slice, the one `trained_s0_p3.json` scored, not 200.

## What this does not show

- **`poly_selective` decay was not run.** The arm held decay *exact*, so 72% is an upper bound for a polynomial
  selective decay. The medium preset's `poly_selective` decay is degree 7. Its encrypted H100 receipt (`relaxed`
  preset, `../ckks/P1C_H100.md`) costs one more dA bootstrap per Mamba step than static decay. Its levels on the P3
  chain are not counted here. Under `poly_selective`, the parallel scan path clamps `log dA` (`poly_ops.py`,
  `PolyMamba2Decay.forward`), so judged prefill there is not exactly the CKKS recurrence. Decode is.
- One seed. The direction and size for decay are clear (71% composite, 72% ppl, 14/14 ARC-C gains), but the
  smaller families sit inside seed noise.
- The roughly 29% left after decay overlaps with `exact_mamba_norm`, which gets 25% of ppl and +1 GSM8K, not
  significant. Whether Step 1 distillation is worth its cost should be judged on that residual, after `poly_selective`.

## Next step

Calibrate a P3 variant with `mamba_decay_mode: "poly_selective"` on 028bf61e, all else equal. Judge it on these same
seed-0 items with `eval_fhe.py --fhe-config <it>`, one arm, about 4 minutes and $0.50 on an H100. Gate: at least 50% of the
gap recovered, 0 non-finite, and the CKKS level and refresh delta counted by `results/gate/scripts/ckks_budget.py`.

## Cost and reproduction

One Modal container (`H100!`, app `fhe-ws2-runner`, stopped after the run). 1380 s client wall, $1.65 at $4.29/h
(`../gate/modal_ledger.jsonl`, `ws2-ablation/p3-exact-ops`). The model loaded in 18 s, and the arms took 124 to 255 s
each. The raw per-arm reports, per-item responses and `job.log` are in `ablation_p3_exact_ops_raw/`. The summary is
`ablation_p3_exact_ops.json`.

	modal run competition/fhe_nemotron/modal_runner.py --gpu 'H100!' --name ws2-ablation/p3-exact-ops --cmd "env \
	  FHE_FUSED_CHEBYSHEV=1 bash -c 'python competition/fhe_nemotron/results/final/scripts/p3_exact_ops.py \
	  --out \$FHE_RUN_DIR --budget-min 32'"
	python competition/fhe_nemotron/results/final/scripts/summarize_p3_exact_ops.py \
	  competition/fhe_nemotron/results/final/ablation_p3_exact_ops_raw

`eval_fhe.py --exact-ops mamba_decay` (new) scores the full suite with any family held exact, for single-arm reruns.
