# Final 3-seed evaluation and base-FHE comparison (2026-12-10)

`eval_fhe.py` with `FHE_FUSED_CHEBYSHEV=1` at seeds 0, 1 and 2. It ran on the stock base model
(`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de`) and on the trained model (private
`mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61e`), each under the calibrated circuits in `../full/` and the P3 circuit
in `p3/`. Circuit rows are judged: alpha 1, no clamps. Attention is exact in every circuit except P3, where all 42
layers are polynomial, the 4 attention softmaxes included (`P3_FULL_POLY_PROBE.md`). Decoding is greedy with reasoning
off. Machine-readable results are in `eval_3seed_summary.json`. `pareto_frontier.json` holds the same points in
`writeup/build_dashboard.py`'s point shape. `scripts/summarize_3seed.py` rebuilds both files and the tables below
from `eval/`.

Each cell is the mean ± sample std (ddof 1) over the three seeds. A seed draws a different slice of GSM8K (200 items),
ARC-Challenge (250) and IFEval (100), and different WikiText-103 windows (64 x 1024 tokens). fresh_eval_v1 is the fixed
pre-registered set of 250 graded items: every seed scores the same items, so its std is 0 by construction. Composite
is the unweighted mean of the four accuracies. CKKS levels and refreshes count only the polynomial ops a circuit keeps
(`../full/recal/ckks_budget.jsonl`, `selfcal/ckks_budget.jsonl`, `p3/ckks_budget.jsonl`). `eval_fhe`'s own
`total_ckks_levels` (789/979/787) also counts the exact ops. P3 has none, so its 1191 is the same in both.

## Results

| Model / mode | Seeds | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite | WikiText ppl | CKKS levels | Refreshes/token |
| :-- | :-: | --: | --: | --: | --: | --: | --: | --: | --: |
| Base, stock ops | 0,1,2 | 90.2 ± 1.3 | 84.0 ± 3.2 | 87.0 ± 1.0 | 29.6 | 72.7 ± 1.3 | 13.52 ± 0.17 | - | - |
| Base, P1 circuit | 0,1,2 | 54.3 ± 5.5 | 50.8 ± 0.7 | 35.3 ± 5.5 | 19.2 | 39.9 ± 1.1 | inf (3/1/3 of 64 windows) | 689 | 63 |
| Base, P2 circuit | 0,1,2 | 53.5 ± 4.1 | 51.3 ± 1.4 | 36.7 ± 3.1 | 20.4 | 40.5 ± 1.2 | inf (4/1/4 of 64 windows) | 955 | 87 |
| **Trained, stock ops (Halo check #4)** | 0,1,2 | 89.8 ± 1.5 | 83.2 ± 2.6 | **82.0 ± 4.6** | 28.4 | 70.9 ± 1.7 | 13.86 ± 0.16 | - | - |
| **Trained, P1 circuit** | 0,1,2 | 85.5 ± 2.3 | 79.7 ± 2.7 | 80.3 ± 5.1 | 25.6 | 67.8 ± 1.1 | 14.31 ± 0.19 | 689 | 63 |
| Trained, P1.5 circuit | 0 | 87.5 | 82.0 | 76.0 | 25.2 | 67.7 | 14.12 | 808 | 74 |
| **Trained, P2 circuit** | 0,1,2 | 86.2 ± 0.3 | 79.3 ± 3.1 | 78.0 ± 4.4 | 25.6 | 67.3 ± 1.4 | 14.34 ± 0.19 | 955 | 87 |
| Trained, P2 without Newton steps | 0,1,2 | 85.8 ± 1.8 | 78.7 ± 2.4 | 76.7 ± 1.5 | 21.6 | 65.7 ± 0.6 | 14.63 ± 0.18 | 763 | 70 |
| **Trained, P3 circuit (all 42 layers polynomial)** | 0,1,2 | 84.8 ± 2.4 | 79.9 ± 2.8 | 78.3 ± 5.9 | 25.6 | 67.2 ± 1.5 | 14.34 ± 0.19 | 1191 | 109 |
| Base, P3 circuit | 0 | 57.0 | 50.8 | 33.0 | 17.6 | 39.6 | inf (4 of 64 windows) | 1191 | 109 |
| Base, P1 recipe calibrated on base | 0 | 51.0 | 49.2 | 31.0 | 16.0 | 36.8 | 18.56 | 689 | 63 |
| Base, P2 recipe calibrated on base | 0 | 56.5 | 48.8 | 33.0 | 15.2 | 38.4 | 17.61 | 955 | 87 |

Non-finite generated items: none under P1, base or trained. Under P2, 3 for base and 1 for trained (`ifeval:233`, seed
0). Under P2 without Newton steps, 1 for trained. Under P3, 1 for trained: the same `ifeval:233` at seed 0 that P2
loses, so the overflow comes from the ops P2 and P3 share, not from attention. None for base under P3. Each counts as
failed. Base under the trained model's circuits loses 1 to 4 of its 64 WikiText windows to overflow on every seed (4
under P3 at seed 0), so its perplexity is undefined. The trained model loses none.

## Paired deltas

Mean ± std of the per-seed differences. In parentheses: items gained/lost, pooled over the three seeds with each unique
item counted once, and a two-sided exact sign test. Counting an item once is safe because an item drawn by two
seeds decodes to the same pass/fail almost every time. With stock ops, all 1,044 repeats across base seeds 0-2
match. Under a circuit, 8 of 1,382 measured repeats flip (base under P1, seeds 0-2; trained under P2, seeds 1-2):
6 GSM8K and 2 IFEval, from batch-dependent bf16.

| Comparison | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite | WikiText ppl |
| :-- | --: | --: | --: | --: | --: | --: |
| Trained stock vs base stock | -0.3 ± 0.3 (18/20, p=0.87) | -0.8 ± 0.7 (9/14, p=0.40) | **-5.0 ± 4.0 (7/20, p=0.019)** | -1.2 (3/6, p=0.51) | -1.8 ± 0.9 | +0.34 ± 0.01 |
| Trained P1 vs base stock | -4.7 ± 1.0 (14/40, p=5e-4) | -4.3 ± 0.8 (16/39, p=0.003) | -6.7 ± 5.5 (7/22, p=0.008) | -4.0 (5/15, p=0.041) | -4.9 ± 1.3 | +0.79 ± 0.02 |
| Trained P2 vs base stock | -4.0 ± 1.0 (18/40, p=0.005) | -4.7 ± 0.6 (15/41, p=7e-4) | -9.0 ± 4.6 (7/28, p=5e-4) | -4.0 (4/14, p=0.031) | -5.4 ± 1.5 | +0.81 ± 0.02 |
| Trained P2n0 vs base stock | -4.3 ± 0.6 (13/38, p=6e-4) | -5.3 ± 0.8 (21/52, p=4e-4) | -10.3 ± 2.3 (7/34, p=3e-5) | -8.0 (3/23, p=9e-5) | -7.0 ± 0.7 | +1.11 ± 0.02 |
| Trained P1 vs trained stock | -4.3 ± 0.8 (13/37, p=9e-4) | -3.5 ± 0.9 (19/37, p=0.022) | -1.7 ± 4.7 (14/16, p=0.86) | -2.8 (5/12, p=0.14) | -3.1 ± 1.1 | +0.45 ± 0.03 |
| Trained P2 vs trained stock | -3.7 ± 1.3 (18/38, p=0.010) | -3.9 ± 1.0 (18/39, p=0.008) | -4.0 ± 3.6 (11/19, p=0.20) | -2.8 (4/11, p=0.12) | -3.6 ± 1.2 | +0.48 ± 0.04 |
| Trained P3 vs base stock | -5.3 ± 1.2 (15/43, p=3e-4) | -4.1 ± 0.6 (16/38, p=0.004) | -8.7 ± 6.1 (7/27, p=8e-4) | -4.0 (4/14, p=0.031) | -5.5 ± 1.5 | +0.81 ± 0.02 |
| Trained P3 vs trained stock | -5.0 ± 0.9 (14/40, p=5e-4) | -3.3 ± 0.8 (18/35, p=0.027) | -3.7 ± 4.6 (12/19, p=0.28) | -2.8 (4/11, p=0.12) | -3.7 ± 1.0 | +0.48 ± 0.04 |
| **Trained P3 vs trained P2** | -1.3 ± 2.1 (7/13, p=0.26) | +0.5 ± 0.2 (4/0, p=0.12) | +0.3 ± 1.5 (5/4, p=1) | 0.0 (0/0) | **-0.1 ± 0.2** | -0.00 ± 0.00 |
| **Trained P1 vs base P1** | +31.2 ± 3.4 (186/21) | +28.9 ± 2.9 (195/15) | +45.0 ± 4.4 (109/0) | +6.4 (37/21, p=0.048) | **+27.9 ± 2.2** | base inf |
| **Trained P2 vs base P2** | +32.7 ± 3.8 (185/18) | +28.0 ± 4.2 (193/19) | +41.3 ± 5.5 (109/9) | +5.2 (35/22, p=0.11) | **+26.8 ± 2.6** | base inf |
| Trained P1 vs base P1 calibrated on base (seed 0) | +37.0 (79/5) | +32.8 (84/2) | +45.0 (46/1) | +9.6 (38/14, p=0.001) | +31.1 | -4.46 |
| **Trained P3 vs base P3 (seed 0)** | +30.5 (65/4) | +31.6 (82/3) | +41.0 (44/3) | +8.0 (39/19, p=0.012) | **+27.8** | base inf |
| Trained P2 vs base P2 calibrated on base (seed 0) | +30.0 (67/7) | +33.2 (86/3) | +42.0 (43/1) | +10.4 (36/10, p=2e-4) | +28.9 | -3.49 |

Unlisted p values on GSM8K, ARC-C and IFEval in the base-circuit rows are all below 1e-9.

## Halo check #4 (trained stock ops within 3 points of base)

GSM8K (-0.3), ARC-C (-0.8) and fresh_eval_v1 (-1.2) pass on every seed. **IFEval fails: -5.0 ± 4.0** (seed 0 -5, seed
1 -1, seed 2 -9). Pooled over the seeds the trained model lost 20 IFEval items and gained 7 (p = 0.019), so the seed-0
miss (p = 0.18 on 100 items) was not noise. WikiText perplexity is 2.5% higher (13.86 against 13.52). The IFEval loss
comes from training, not from the circuit. The trained model under P1 scores 80.3 on IFEval, within 1.7 of its own
stock ops (p = 0.86).

Three recovery rounds (`IFEVAL_RECOVERY.md`) tried checkpoints, soups toward base, 464 steps of
`instruction_following` distillation and 200 steps on base's own greedy answers. None closed the gap. The best of 20
screened candidates implies a 3-seed IFEval drop of 3.3, so the submitted model stays `028bf61e`. On the 264 gradable
IFEval items outside seeds 0-2, 028bf61e matches base (82.2 against 82.2, 8 items gained and 8 lost, one screen).
Over all 510 gradable items it is 1.8 points below base (p = 0.23). Check #4 as pre-registered still fails on IFEval,
but the model's general IFEval loss is likely smaller than −5.0.

## What the base-FHE rerun shows

The earlier base-FHE number (`../eval/base_seed0_both_medium.json`, all metrics 0.0) ran before the cached-decoding fix
`b5c8e87c`, on the old `medium` circuit. Rerun with the fixed `eval_fhe.py` under the trained model's P1 and P2
circuits, the base model keeps about half its accuracy: composite 39.9 ± 1.1 under P1 and 40.5 ± 1.2 under P2,
against 72.7 with stock ops. IFEval falls from 87.0 to 35-37.

Those circuits were calibrated on the trained model's activations. As a control, `scripts/base_selfcal.sh` calibrated
the same P1 and P2 recipes on the base model: the same corpus calib split, 128 rows, and recipe strings as
`../full/scripts/recal.sh`. It then ran seed 0. Calibrated on itself, base stays finite on WikiText (ppl 18.56 / 17.61)
but scores no better: composite 36.8 / 38.4, against 39.7 / 40.9 on seed 0 under the trained model's circuits. Its
calibration-time diagnostics agree: chat KL to its own stock ops is 0.39, against 0.05 for the trained model under
P1 (`selfcal/report.json`, `../full/recal/report.json`). The base model's loss under the polynomial circuit is the
model's, not the calibration's. Training recovers 28-31 composite points at identical CKKS cost.

## Pareto (trained model)

| Circuit | CKKS levels | Refreshes/token | Composite | Seeds |
| :-- | --: | --: | --: | :-: |
| P1 (norms + Mamba decays polynomial) | 689 | 63 | 67.8 ± 1.1 | 0,1,2 |
| P2 without Newton steps | 763 | 70 | 65.7 ± 0.6 | 0,1,2 |
| P1.5 (+ ReLU^2 degree 127) | 808 | 74 | 67.7 | 0 |
| P2 (+ SiLU degree 127; all but attention) | 955 | 87 | 67.3 ± 1.4 | 0,1,2 |
| P3 (+ attention softmax; no exact op) | 1191 | 109 | 67.2 ± 1.5 | 0,1,2 |

P1 dominates: P2 replaces more ops with polynomials at 266 more levels and the same accuracy within noise. P2 without
Newton steps saves 192 levels against P2 and pays 1.6 composite points, almost all on fresh_eval_v1 (-4.0, items
fixed across seeds).

P3 makes the last exact op, attention softmax, polynomial for 236 more levels and 22 more refreshes than P2. It needs no
retraining and scores within noise of P2 on the same items: composite -0.1 ± 0.2, no task significantly different
(GSM8K -1.3, 7 items gained and 13 lost, p = 0.26). WikiText perplexity matches P2 to 0.001 on every seed. Base under
P3 loses as much as under P1 and P2 (composite 39.6 at seed 0, against 40.9 under P2), and training recovers 27.8
points.

## Provenance

- Seed 0 of the trained model's stock, P1, P2 and P2n0 rows reuses `../full/eval/` (the training volume's
  checkpoint). `eval/trained_s0_p15.json` reran stock ops at seed 0 from the Hub revision `028bf61e`. All 800 items
  match pass for pass, and every metric matches to full precision (`seed0_hub_reproduction` in the JSON). The uploaded
  weights are the scored weights. Seeds 1, 2 and P1.5 load from the Hub revision.
- Base stock ops at seed 0 reproduces `../eval/base_seed0_both_medium.json` exactly (91.5 / 87.2 / 88.0 / 29.6 /
  13.333).
- Circuit files (sha256 prefix): P1 `d642eaf9`, P1.5 `77470dc9`, P2 `4de5848f`, P2n0 `35c40fa5`, as in `../full/`.
  The base-calibrated circuits are in `selfcal/`. P3 is `3d3fbc63` (`p3/p3-fhe-circuit-config.json`).
- P3 seeds 0-2 load the weights from the Hub revision `028bf61e`, and base under P3 loads `dfaf35de`. The private Hub
  repo's revision `03f0150c` adds `circuits/p3.json` (same sha256) and a card that lists it. Its weights are unchanged
  from `028bf61e`.
- Per-item responses: `eval/*.responses.jsonl.gz`. Modal job logs: `eval/*.job.log`, `selfcal/job.log`.

## Reproduce

```bash
G=competition/fhe_nemotron
modal run $G/modal_runner.py --gpu H100 --name final-base3 --cmd "env MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  TAG=base SEEDS='0 1 2' STOCK=1 CIRCUITS='p1=$G/results/full/p1-fhe-circuit-config.json \
  p2=$G/results/full/p2-fhe-circuit-config.json' bash $G/results/final/scripts/eval_seeds.sh"
modal run $G/modal_runner.py --gpu H100 --name final-trained12 --cmd "env MODEL=mbdalpha/nemotron-3-nano-4b-fhe \
  REVISION=028bf61efe95ac2543b7d01eaa7e7c9d4381da48 TAG=trained SEEDS='1 2' STOCK=1 \
  CIRCUITS='p1=... p2=... p2n0=$G/results/full/p2n0-fhe-circuit-config.json' bash $G/results/final/scripts/eval_seeds.sh"
modal run $G/modal_runner.py --gpu H100 --name final-trained0 --cmd "env MODEL=... REVISION=... TAG=trained SEEDS=0 \
  STOCK=1 CIRCUITS='p15=$G/results/full/p15-fhe-circuit-config.json' bash $G/results/final/scripts/eval_seeds.sh"
modal run $G/modal_runner.py --gpu H200 --name final-base-selfcal2 --cmd "bash $G/results/final/scripts/base_selfcal.sh"
C=$G/results/final/p3/p3-fhe-circuit-config.json
modal run $G/modal_runner.py --gpu H100 --name final-p3-trained0 --cmd "bash -c 'python $G/results/gate/scripts/ckks_budget.py \
  $C > \$FHE_RUN_DIR/ckks_budget.jsonl && env MODEL=mbdalpha/nemotron-3-nano-4b-fhe REVISION=028bf61e... TAG=trained \
  SEEDS=0 CIRCUITS=p3=$C bash $G/results/final/scripts/eval_seeds.sh'"
modal run $G/modal_runner.py --gpu H100 --name final-p3-trained12 --cmd "env MODEL=mbdalpha/nemotron-3-nano-4b-fhe \
  REVISION=028bf61e... TAG=trained SEEDS='1 2' CIRCUITS=p3=$C bash $G/results/final/scripts/eval_seeds.sh"
modal run $G/modal_runner.py --gpu H100 --name final-p3-base0 --cmd "env MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  REVISION=dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f TAG=base SEEDS=0 CIRCUITS=p3=$C bash $G/results/final/scripts/eval_seeds.sh"
python $G/results/final/scripts/summarize_3seed.py
```

## Spend

Modal: $10.83 at list price from client wall time, an upper bound (`../gate/modal_ledger.jsonl`, the five `final-*`
entries). Base 3 seeds $4.57 (H100, 64 min), trained seeds 1-2 $3.44 (H100, 48 min), trained seed 0 $0.91 (H100),
base self-calibration $1.79 (H200; 128 calibration rows run an H100 out of memory, and that first attempt cost $0.13).
One GPU container at a time throughout.

P3 rows: $2.88 more (H100; `final-p3-trained0` $0.53, `final-p3-trained12` $1.50, `final-p3-base0` $0.85), one
container at a time.
