# Lever 3: degree 15/31 ReLU^2 and SiLU (2026-12-10)

Question: can post-training move the circuit's 17 ReLU^2 and 21 Mamba SiLU activations from degree 127 to degree
15-31, and what does that buy under CKKS?

Answer, in three parts:

- **ReLU^2 reaches degree 31 on all 17 MLPs with no training.** The `|x| ~ 110` inputs sit in a few neurons. A
  per-neuron power-of-two rescale of `up_proj` rows and `down_proj` columns leaves the stock logits bit-identical
  and brings every neuron into one polynomial domain. Degree 15 fails at every margin.
- **SiLU reaches degree 31 on 13 of 21 Mamba layers with no training.** The other 8 have inputs up to `|x| ~ 40` in
  a few channels. Training with an activation-range penalty did not shrink those channels: the widest input went
  from 41 to 38 in 100 steps, and no site crossed the threshold. This falsifies the training route at this budget.
- **The H100 circuit saves no bootstraps.** Every activation refresh still fires at degree 15, 31 or 127, block-local
  or cross-block on the slim(14) chain. The gain is fewer ciphertext products in the series, a projected 4.4 s/token
  (31.7 to 27.3 s, 1.16x) for the circuit below.

## Judged results

`gate_eval.py`, judged mode (alpha 1, no clamp), one seed: WikiText-103 test 32 x 1024, ARC-Challenge first 200,
GSM8K first 64. The degree-127 rows on 028bf61e come from the P3 probe (`P3_FULL_POLY_PROBE.md`, same harness, H100);
this probe ran on an H200.

| Arm | Weights | ppl (non-finite) | ARC-C | GSM8K-64 | Schema levels / refreshes |
| :-- | :-- | --: | --: | --: | --: |
| Stock ops | equalized = 028bf61e (bit-identical) | 13.456 (0) | 84.0 | 82.8 | n/a |
| P2: degree 127, attention exact | 028bf61e | 13.800 (0) | 77.5 | 75.0 | 955 / 87 |
| P2: degree 127, recalibrated | equalized | 13.774 (0) | 77.5 | not run | 955 / 87 |
| **P2-lowdeg** | equalized | **13.780 (0)** | **78.5** | **78.1** | 891 / 81 (895 / 82) |
| P3: degree 127, all 42 layers polynomial | 028bf61e | 13.797 (0) | 77.5 | 76.6 | 1191 / 109 |
| **P3-lowdeg** | equalized | **13.777 (0)** | **78.5** | **78.1** | 1127 / 103 (1131 / 103) |

P2-lowdeg is ReLU^2 at degree 31 (margin 1) on every MLP, and SiLU at degree 31 except on the 8 Mamba layers whose
largest SiLU input exceeds 20 (layers 0, 2, 4, 6, 7, 9, 16, 38), which keep degree 127. P3-lowdeg adds P3's staged
attention (2 Newton steps). Both are judged with zero non-finite positions. Stock-ops drift is zero by construction:
the stock-ops row is bit-identical between the equalized weights and 028bf61e (`equalization.json`,
max |logit difference| 0.0). The bracketed budgets count layers 7 and 9 at degree 127. Their gate SiLU is wide and
their conv SiLU is not, and the H100 verifier evaluates both in one Chebyshev basis; the schema counts only the conv
SiLU.

Against the brief's bar: ppl 13.78 < 14.5. GSM8K-64 is 78.1 (50/64), within the ±5 pp sampling error of 80 and
above P2 (48/64) and P3 (49/64) at degree 127. Plaintext drift is 0.

## What the activations look like (`act_probe_028bf61e.json`)

`scripts/act_probe.py` hooks every activation's judged-mode input under P2 on 128 corpus calib rows (68,888 tokens).
It fits each site by least squares at degree 15/31/63/127 and margin 0.25/1/3, and scores the relative output error
on held-out samples.

- **ReLU^2.** The crest factor (max over rms) is 6-22 per site, and layer 39 reaches |x| = 119. The outliers sit in
  few neurons: the 99th percentile of the per-neuron max is 1.6-25. With each neuron scaled by the smallest power of
  two above its own max, the crest factor drops to 3.9-5.8 at every site. The degree-31 fit error (margin 0.25) then
  falls to 1.2-2.6%, below P2's own degree-127 fit at margin 3 (1.5-14.6%, layer 39 the worst).
- **SiLU.** On the wide sites, conv SiLU in layers 0/2/4/6 reaches |x| 36-43 in 1-9 channels, while the 99th
  percentile channel max is 4.5-5.7. The degree-31 fit error there is 4-6%, against about 0.01% at degree 127. On
  every site with |x| < 20 the degree-31 error is below 1%.

## Zero-shot sweeps (`seq_calibrate.py diag`, judged ppl over 32 windows, KL to the same weights' stock ops)

| Circuit (attention exact) | 028bf61e | equalized |
| :-- | --: | --: |
| P2 (degree 127) | 13.800 | 13.774 |
| ReLU^2 31, margin 0.25 / 0.5 / 1 | 18.6 (1,019 non-finite) / - / 14.15 | 3,083 (19,361) / 24.7 (2,038) / **13.785** |
| ReLU^2 15, margin 0.25 / 0.5 / 1 | 93,047 (3,057) / - / - | 291,371 / 266,263 / 19,925 |
| SiLU 31 everywhere, margin 0.25 / 1 | 95.7 / 2,216 | - |
| SiLU 15, margin 0.25 | 13,161 | - |
| SiLU 31, wide sites at 127 / 63 (ReLU^2 at 127) | - | **13.767** / 14.19 |
| ReLU^2 31 + SiLU 31 everywhere (ReLU^2 margin 0.25 / 1) | 96.4 | 104.0 |
| ReLU^2 31 + SiLU 31, wide at 63 | - | 14.22 |

Notes:

- Equalization needs margin 1 at degree 31. Narrower domains blow up out of sample. The likely reason (inferred) is
  that a single neuron's test-time max can exceed its calibrated one by more than a site-wide max does.
- The probe's rms error does not predict degree 15. Equalized degree-15 ReLU^2 at margin 1 has 9-22% error per
  site and gives ppl 19,925. Unequalized degree 31 at margin 1 has 5-42% and gives 14.15. A guess: the error near
  zero, where most neurons sit, is shared by all 12,544 neurons, so `down_proj` sums it coherently.

## The training pilot (the brief's lever)

`scripts/pilot.sh` trains on the corpus rows after the full run's 32,000, with the base teacher, alpha 1 from step 0,
a stock-ops anchor on half the micro-batches, and lr 1.5e-5. L_range now pulls each SiLU input below a target
(`silu_target`, via the `act_target` reference in `_PolyElementwiseAct`) instead of 0.95 x its bound. I replaced the
brief's alpha homotopy with a degree homotopy. Wide sites (|x| > 20) keep degree 127 and the rest run at degree 31.
Each recalibration at 25/50/75% would drop a site the penalty had pulled under 20 to degree 31, so the training
circuit stays as good as P2 (initial KL 0.05, against 2.0 for degree 31 everywhere).

- **`pilot31`: equalized init, range weight 300. Diverged and was stopped at step 65.** Circuit KL rose from 0.051 to
  0.18, stock-ops KL from 0.025 to 0.08-0.11, and the gradient norm from 2.3 to 6.9 (the full run stayed at 1-1.5).
  Equalization preserves the function but not the optimizer. Rows scaled by 2^-e are up to 128x smaller, so Adam's
  roughly lr-sized steps are up to 128x larger relative to them, and their gradients grow by 2^e. The fix is to train
  unequalized weights and equalize afterwards.
- **`pilot31b`: 028bf61e init, ReLU^2 at P2's degree 127, range weight 3000. Healthy, and stopped at step 110 as
  falsified.** The gradient norm stayed near 1. Stock-ops KL went from 0.025 to 0.05, about the full run's level at step 100 (0.044).
  Range loss fell 35% (2.0e-5 to 1.3e-5), but the widest SiLU input only went from 41 to 38. Per site, from the
  step-100 recalibration:

  | Site | init | step 100 |
  | :-- | --: | --: |
  | layer 9 gate | 41.3 | 33.5 |
  | layer 4 conv | 42.8 | 36.3 |
  | layer 7 gate | 39.0 | 33.3 |
  | layer 6 conv | 36.5 | 33.8 |
  | layer 2 conv | 43.0 | 40.8 |
  | layer 16 conv | 27.9 | 27.9 |
  | layer 38 conv | 20.5 | 21.1 |

  No site crossed 20, so none dropped to degree 31. Extrapolating linearly (a guess), the fastest sites would need
  about 250 more steps at peak lr, and layers 16 and 38 do not move at all. A stronger weight cannot help much,
  because Adam bounds each parameter's step at about lr. Raising lr would cost the plaintext anchor.

Degree 15 was not trained. The brief gated it on degree 31 converging cleanly, and degree 15 is 4-5 orders of
magnitude off zero-shot for both activations.

## CKKS: levels, bootstraps, time (`refresh_schedule.json`, `scripts/refresh_schedule.py`)

**Schema (levels packed 11 per refresh).** Degree 127 costs 7 levels per activation, 31 costs 5, and 15 costs 4.
P2 goes from 955 / 87 to 891 / 81 for P2-lowdeg (895 / 82 with layers 7 and 9 counted at 127), to 879 / 80 for
degree 31 everywhere, and to 841 / 77 for degree 15 everywhere (computed, not calibrated). P3 goes from 1191 / 109 to 1127 / 103.

**H100 (the WS5 verifier, real 42-layer receipts): no bootstrap saved.** The encrypted runs take 146 bootstraps per
token for P2 and 170 for P3, plus the SSM state refresh. They refresh per block. Each activation refresh fires when
its argument holds fewer levels than the series needs:

| Refresh site | Levels arriving | Needed at degree 15 / 31 / 127 | Fires |
| :-- | --: | :-- | :-- |
| ReLU^2 argument (17 per token) | 3 | 8 / 9 / 11 (series + down_proj + the next refresh's pre-scale and cubic) | always |
| Mamba SiLU argument (21 per token) | 2 | 4 / 5 / 7 | always |

The other refreshes are structural: each block's input refresh for its norm, Mamba's `z|x|BC` and gated refreshes,
attention's `q|k|v`, and P3's six stage refreshes. Lowering the activation degree leaves the levels it saves unused
at the next refresh. WS5 saw the same thing with P2n0's norms.

**Cross-block schedule.** Suppose the refreshed residual is passed on, giving up the current property that the
residual stream never passes through a bootstrap. The next block's input refresh can then go only if the ReLU^2
series, `down_proj`, and the next norm with its matvec fit in one refresh's usable levels. That needs 14 levels at
degree 15, 15 at degree 31 and 17 at degree 127, against 11 on slim(14): 14 returned, minus 3 reserved for the
next refresh's pre-scale and cubic pre-correction. So no. A chain with 15 usable levels would let each MLP drop one
of its two refreshes at degree 15 or 31, up to 17 bootstraps per token, at the price of slower bootstraps. None of
this is measured.

**Time: the gain is in the series' ciphertext products.** The verifier's Chebyshev evaluation takes the squarings
for T_2 .. T_m plus `cheb_split`'s products: 10 / 19 / 36 / 69 at degree 15 / 31 / 63 / 127. This count reproduces
both measured block differences exactly: P1c's refit activations against P2's degree 127, same weights and verifier
(MLP 59 products, 152 ms; Mamba 50 products, 172 ms). That gives 2.58 ms per product in an MLP and 3.45 ms in a
Mamba block. Projected from the final P2 42-layer block sum (31.7 s/token, 36.0 with state refresh):

| Circuit | Saved s/token | Online s/token | With state refresh | Speedup |
| :-- | --: | --: | --: | --: |
| ReLU^2 31 only | 2.2 | 29.5 | 33.9 | 1.07x |
| **P2-lowdeg** (13 Mamba layers at 31, 8 at 127) | **4.4** | **27.3** | **31.6** | **1.16x** |
| 8 wide layers at 63 instead | 5.3 | 26.3 | 30.7 | 1.20x |
| degree 31 everywhere (not reachable) | 5.8 | 25.9 | 30.2 | 1.22x |
| degree 15 everywhere (not reachable) | 6.9 | 24.8 | 29.2 | 1.28x |

The same 4.4 s applies to P3's real 42-layer run (38.65 s/token measured), projecting about 34.2.

## Recommendation

- **NO-GO on training the activations down to degree 15-31.** The range penalty under the anchored recipe does not
  shrink the 8 wide SiLU layers in a pilot budget. Degree 15 is far off for both activations.
- **GO, conditionally, on P2-lowdeg / P3-lowdeg as a CKKS Pareto point.** It matches degree-127 quality on every
  judged metric with zero plaintext drift, at a projected 1.16x online speedup and no change in bootstraps. Before
  it counts, it needs three things:
  1. A deployment choice, which is the orchestrator's call. The circuit is calibrated on the equalized weights and is
     wrong on 028bf61e's. Either upload the equalized weights as a new private revision (logits bit-identical), or
     store the per-neuron exponents (17 x 12,544 small ints) in the circuit and apply them at install and export, so
     the weights on HF stay as they are. The second needs a schema change.
  2. An H100 receipt from WS5. Layers 7 and 9 need their degree-31 conv coefficients zero-padded to degree 127, to
     share the gate's basis.
  3. A 3-seed `eval_fhe.py` check of out-of-sample robustness, given how narrow the margin is (1 works, 0.5 does not).
- **The next lever for the 8 wide SiLU layers is per-channel domains, not training.** The verifier's Chebyshev
  evaluation already takes per-slot coefficient vectors, and a per-channel argument scale folds into the depthwise
  conv weights. The probe shows the wide values sit in 1-22 channels per site.

## Not shown

- One seed and small slices: GSM8K-64 carries about ±5 pp of sampling error, ARC-200 about ±3 pp. The 028bf61e
  degree-127 rows ran on an H100, the rest on an H200.
- No encrypted run of the low-degree circuits. The speed figures are projections from block receipts measured on the
  P1c weights.
- The two pilots were stopped early (65 and 110 of 400 steps) under the fail-fast rule, and their extrapolation is
  a guess. The divergence in `pilot31` is attributed to equalization from the gradient norms and the healthy rerun,
  and was not isolated further.
- The equalized checkpoint lives only on the Modal volume (`/mnt/fhe/runs/lowdeg-act/eq/checkpoint`). HF is
  untouched.
- `a31w127p3`'s circuit (1.38 MB) stays on the volume at `/mnt/fhe/runs/lowdeg-act/gate/fhe_circuit_config_a31w127p3.json`
  (sha256 `3260690836462dd65f453b3e6a32f2207393e2758195ff73b32bd5fd6f5b5904`). The committed
  `lowdeg/a31w127-fhe-circuit-config.json` is P2-lowdeg (sha256
  `a7f42410e3eb391e17b92f74f606de5de5a9da09d64557abe7b232354e8922f9`).

## Code

- `schema.py`: when the argument needs a gradient, a Chebyshev series with 1-D coefficients runs as an autograd
  function. It evaluates the derivative series in the forward pass and saves only that. Autograd through Clenshaw
  keeps two tensors per degree, which does not fit for degree-31 activations on 1024-token rows.
- `poly_ops.py`: `_PolyElementwiseAct.act_target` is L_range's reference (0 keeps 0.95 x bound), plus `abs_max`
  telemetry. `out_of_range_by_family` also reports `absmax_<family>`.
- `seq_calibrate.py`: `relu2_target` / `silu_target` set that reference. `silu_wide_deg` / `silu_wide_above` give a
  wide SiLU a higher degree. Calibration records each activation site's rms output, |x| tail quantiles and, in the
  diag report, per-layer records.
- Tests: the series gradient against autograd through Clenshaw, and the target's loss and gradient.
  `test_poly_ops.py` and `test_seq_calibrate.py` pass on Modal CPU (32 passed).

## Reproduce

One container at a time via `modal_runner.py`. Outputs go to the `fhe-ws2-gate` volume under `runs/lowdeg-act/`.

```
modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name lowdeg-act/zeroshot \
  --cmd "bash competition/fhe_nemotron/results/final/lowdeg/scripts/zeroshot.sh"
modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name lowdeg-act/eq \
  --cmd "bash competition/fhe_nemotron/results/final/lowdeg/scripts/equalized.sh"
modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name lowdeg-act/pilot31b --cmd "env \
  INIT=/mnt/fhe/runs/full-p1/checkpoint STEPS=400 MINUTES=55 RELU2_DEG=127 RELU2_MARGIN=3 SILU_TARGET=12 \
  SILU_WIDE_DEG=127 SILU_WIDE_ABOVE=20 RANGE_WEIGHT=3000 LR=1.5e-5 \
  bash competition/fhe_nemotron/results/final/lowdeg/scripts/pilot.sh"
modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name lowdeg-act/gate \
  --cmd "env EQ=/mnt/fhe/runs/lowdeg-act/eq/checkpoint bash competition/fhe_nemotron/results/final/lowdeg/scripts/gate.sh"
python competition/fhe_nemotron/results/final/lowdeg/scripts/refresh_schedule.py --receipts competition/fhe_nemotron/results/ckks \
  --out competition/fhe_nemotron/results/final/lowdeg/refresh_schedule.json
```

`lowdeg/lowdeg_summary.json` (`scripts/summarize.py`) holds every sweep variant with its per-site degrees and
budgets, the probe per site, the equalization, both pilots' logs and per-site shrink, the gate arms, the schedule
analysis and the Modal runs.

## Runs and spend

Modal spend was $4.98 of the $15 cap, one container of mine at a time. CPU tests came to $0.03 (3 runs). The
zero-shot probe and sweep cost $0.62, equalization with its sweep $0.63, `pilot31` (stopped) $0.81, `pilot31b`
(stopped) $1.22, and the gate run with its diag $1.67.
