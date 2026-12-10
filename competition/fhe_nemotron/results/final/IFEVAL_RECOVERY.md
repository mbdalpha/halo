# IFEval recovery for Halo check #4 (2026-12-10)

The 028bf61e model passes check #4 on every benchmark except stock-ops IFEval. On IFEval it scores 82.0 against base
87.0, a drop of 5.0 ± 4.0 (20 items lost, 7 gained, p = 0.019; `SUMMARY.md`). This round tried the zero-training
candidates first: the full run's step 500, 1000 and 1500 checkpoints and linear weight soups toward the base model. It
then tried one 200-step recovery run and weight arithmetic around that run's result.

**No candidate passed. The model and the Hub were not changed.** The best candidate is the 200-step recovery run
souped 20% toward base. Its implied 3-seed IFEval is 83.3, a drop of 3.7 (14 items lost, 6 gained, p = 0.12), which
misses the 3.0 line by 0.7 points, or two items across the three seeds. It also raises P1 IFEval at seed 0 from 76.0
to 81.0. No full 3-seed `eval_fhe.py` run was made, because the screen already showed its stock IFEval fails, and no
upload was made. `mbdalpha/nemotron-3-nano-4b-fhe` stays private at `028bf61e`.

**A second round also failed** ([Round 2](#round-2-264-more-recovery-steps-did-not-move-ifeval)). It continued the
recovery run for 264 steps on every remaining unseen `instruction_following` row and screened six candidates. Stock KL
to base on the training rows kept falling, but stock IFEval did not rise. The best of the six, R2 souped 15% toward
base, implies 83.7 (−3.3). No candidate reached the confirmation bar of a 2.5-point drop, so no confirmation ran and
the Hub stays at `028bf61e`. Distillation on corpus rows has stopped moving IFEval. The next attempt needs a different
training signal.

## How candidates were screened

`recovery/scripts/recovery.py screen` loads the 028bf61e checkpoint once, on eval_fhe's load path. It then writes
each candidate's weights into the model and scores it:

- **Stock ops:** IFEval on the union of eval_fhe's seed 0, 1 and 2 slices (246 unique items), plus ARC-Challenge and
  WikiText-103 at seed 0.
- **P1:** the circuit calibrated on the candidate itself, using `../full/scripts/recal.sh`'s recipe (128 corpus
  calib rows). It is judged as eval_fhe judges it (alpha 1, no clamp). The P1 tasks are ARC-Challenge and WikiText-103
  at seed 0, plus IFEval at seed 0 when the stock union reached 82.0.

Under stock ops, greedy decoding nearly always gives an item the same pass or fail whichever seed draws it. All 1,044
repeats across base seeds 0-2 match (`SUMMARY.md`). So the union's pass map implies each seed's IFEval score, and from
those the 3-seed mean that check #4 judges. For base, the union pass rate is 86.2% and the implied mean, 87.0, equals
the measured one. For 028bf61e, 2 of the 55 IFEval items drawn by two seeds flip between seeds (`ifeval:463`,
`ifeval:385`; bf16 batch effects). An implied score is therefore an estimate good to about one item per seed, not an
exact replay of eval_fhe.

The screen ran at batch 128 on an H200, while eval_fhe uses batch 64 on an H100. A control row (t = 0) reran
028bf61e and reproduced eval_fhe's seed-0 numbers exactly: stock ARC 86.0, stock ppl 13.68, P1 ARC 82.0, P1 ppl
14.10. The P1 circuit calibrated in the screen therefore matches `../full`'s.

## Results

`recovery/screen_summary.json`, from `recovery/scripts/summarize_screen.py`. In the candidate names, "R" is the
recovery run and "028" is the 028bf61e weights. "Soup t" means `(1 - t) * weights + t * base`. "Implied" is the
IFEval score each seed's 100 items get from the union pass map. Gained/lost counts unique union items against base,
with a two-sided exact sign test.

| Candidate | IFEval union | Implied s0/s1/s2 | Implied 3-seed mean (Δ vs 87.0) | Gained/lost (p) | Stock ARC s0 | Stock ppl s0 | P1 ARC s0 | P1 ppl s0 | P1 IFEval s0 |
| :-- | --: | :-: | --: | --: | --: | --: | --: | --: | --: |
| Base (measured, `SUMMARY.md`) | 86.2 | 88/87/86 | 87.0 | - | 87.2 | 13.33 | - | - | - |
| 028bf61e (measured, `SUMMARY.md`) | 80.1-80.9 | 83/86/77 | 82.0 (-5.0) | 7/20 (0.019) | 86.0 | 13.68 | 82.0 | 14.10 | 76.0 |
| 028bf61e, screen control | - | - | - | - | 86.0 | 13.68 | 82.0 | 14.10 | - |
| Full run, step 500 | 77.6 | 80/77/80 | 79.0 (-8.0) | 3/24 (5e-5) | 85.6 | 13.76 | 81.6 | 14.49 | - |
| Full run, step 1000 | 78.9 | 80/82/78 | 80.0 (-7.0) | 4/22 (5e-4) | 86.0 | 13.77 | 81.2 | 14.23 | - |
| Full run, step 1500 | 80.1 | 81/84/78 | 81.0 (-6.0) | 5/20 (0.004) | 86.0 | 13.68 | 81.2 | 14.11 | - |
| Soup t = 0.10 | 80.9 | 81/87/76 | 81.3 (-5.7) | 6/19 (0.015) | 86.4 | 13.59 | 82.8 | 14.11 | - |
| Soup t = 0.15 | 80.9 | 80/86/79 | 81.7 (-5.3) | 5/18 (0.011) | 86.4 | 13.55 | 81.6 | 14.13 | - |
| Soup t = 0.20 | 81.3 | 82/88/78 | 82.7 (-4.3) | 6/18 (0.023) | 86.0 | 13.51 | 81.6 | 14.16 | - |
| Soup t = 0.25 | 81.3 | 82/86/79 | 82.3 (-4.7) | 4/16 (0.012) | 86.0 | 13.47 | 79.6 | 14.21 | - |
| Recovery run, 200 steps (R) | 82.1 | 81/86/81 | 82.7 (-4.3) | 5/15 (0.041) | 84.8 | 13.74 | 81.2 | 14.17 | 76.0 |
| **R, soup t = 0.20** | **82.9** | 83/86/81 | **83.3 (-3.7)** | 6/14 (0.12) | 85.6 | 13.57 | 80.8 | 14.25 | **81.0** |
| 028 + 2 (R - 028) | 81.3 | 81/84/81 | 82.0 (-5.0) | 6/18 (0.023) | 83.6 | 13.94 | 79.2 | 14.41 | - |
| 028 + 2 (R - 028), soup t = 0.20 | 81.7 | 81/84/81 | 82.0 (-5.0) | 7/18 (0.043) | 83.6 | 13.77 | 78.4 | 14.50 | - |
| 028 + 3 (R - 028) | 80.9 | 80/82/82 | 81.3 (-5.7) | 11/24 (0.041) | 82.8 | 14.29 | 78.8 | 14.83 | - |

Every candidate kept all 64 WikiText windows finite under P1. The P1 circuit costs the same levels throughout (eval_fhe
total 789, which counts the exact ops).

What the screen shows:

- **IFEval is lost early in training, and training slowly wins part of it back.** The drop is 8.0 at step 500, 7.0 at
  1000, 6.0 at 1500 and 5.0 at 2000. An earlier checkpoint is strictly worse.
- **Soups toward base barely help.** IFEval plateaus at a drop of 4.3 to 4.7 for t = 0.20 to 0.25, while P1 ARC starts
  to fall (79.6 at t = 0.25). The IFEval loss is not a small, linear move away from base. Stock WikiText ppl does move
  toward base linearly, from 13.68 to 13.47.
- **Targeted anchor distillation helps somewhat.** R gains 2 union points (−4.3) but costs 1.2 points of stock ARC at
  seed 0. Souping R 20% toward base restores most of that ARC (85.6) and adds another 0.8 IFEval points. It is the
  only candidate whose IFEval loss against base is no longer significant (p = 0.12).
- **Extrapolating R's update makes things worse.** At 2x and 3x, IFEval, stock ARC and every P1 number fall.

## The recovery run (`recovery/train/`)

`recovery/scripts/recover_train.sh` started from the 028bf61e checkpoint on the volume, with the pinned base model as
teacher. It ran 200 steps x 16 rows (3,200 conversations, 1.04M tokens) of the corpus's `instruction_following`
domain, taken from rows past the 32,000 the full run consumed in the same seed-0 order, so none were seen before.
Stock ops ran on 3 of every 4 micro-batches (a 75% plaintext anchor) and the judged P1 circuit on the 4th. The
learning rate was 1e-5 with cosine decay and 5% warmup, with `--var-weight 0.2`, no clamps, and P1 calibrated on 64
rows at the start. The run took 912 s on one H200. No rows went non-finite and no recalibration fired. Mean
stock-ops KL to base on the training rows fell from 0.046 (steps 0-49) to 0.036 (steps 150-199), and circuit KL from
0.090 to 0.078.

Supporting changes in `train_fhe_distill.py`, all off by default:

- `--init` starts the student from a checkpoint while the teacher stays `--model`.
- `--circuit-every k` runs the circuit on every k-th micro-batch and stock ops on the rest.
- `--domains` and `--skip-rows` filter and offset the corpus rows.

The checkpoint is on the Modal volume at `/mnt/fhe/runs/ifeval-rec-train/checkpoint`. It was not uploaded.

## Round 2: 264 more recovery steps did not move IFEval

Round 1 proposed about 400 more steps of R on unseen `instruction_following` rows. The corpus does not hold that many.
Replaying `train_fhe_distill.corpus_rows`'s seed-0 order over the pinned train split (sha256 `080812a4`, the Hub's LFS
oid) shows 11,972 `instruction_following` rows. The full run consumed 4,540 of them in its first 32,000 rows. R
consumed the next 3,200, which end at position 55,033 of that order. That leaves 4,232 unseen rows, which is 264 steps
of 16 rows. R2 trained on all of them rather than reuse rows or shrink the batch.

`recovery/scripts/recover_train.sh` ran with `INIT` set to R's checkpoint, `SKIP_ROWS=55034`, `STEPS=264`,
`LR=8e-6` (cosine, 5% warmup), `SAVE_EVERY=200` and R's other settings. Those settings are the base teacher, a 75%
stock-ops anchor (`--circuit-every 4`), `--var-weight 0.2`, no clamps, and P1 calibrated on 64 rows at the start. The
run took 1,025 s on one H200. One circuit row went non-finite and was skipped, and no recalibration fired. Mean
stock-ops KL to base on the training rows fell from 0.040 (steps 0-49) to 0.031 (steps 214-263), below R's final
0.036. Circuit KL fell from 0.090 to 0.077. The checkpoints are on the volume at `/mnt/fhe/runs/ifeval-rec2/checkpoint`
and `checkpoint-step200`. Logs and screen reports are in `recovery/train2/`.

The same job then ran `recovery.py screen` with `--trained` set to R2. These rows extend the table above.

| Candidate | IFEval union | Implied s0/s1/s2 | Implied 3-seed mean (Δ vs 87.0) | Gained/lost (p) | Stock ARC s0 | Stock ppl s0 | P1 ARC s0 | P1 ppl s0 | P1 IFEval s0 |
| :-- | --: | :-: | --: | --: | --: | --: | --: | --: | --: |
| R2 at step 200 | 82.1 | 83/85/79 | 82.3 (-4.7) | 6/16 (0.052) | 86.0 | 13.69 | 82.0 | 14.13 | 81.0 |
| R2 at step 200, soup t = 0.20 | 80.1 | 80/84/77 | 80.3 (-6.7) | 3/18 (0.002) | 86.8 | 13.51 | 80.0 | 14.19 | - |
| R2 (R + 264 steps) | 82.1 | 81/83/83 | 82.3 (-4.7) | 4/14 (0.031) | 86.0 | 13.69 | 82.4 | 14.12 | 80.0 |
| **R2, soup t = 0.15** | **82.5** | 84/88/79 | **83.7 (-3.3)** | 6/15 (0.078) | 86.4 | 13.54 | 80.4 | 14.15 | 80.0 |
| R2, soup t = 0.20 | 82.1 | 84/84/80 | 82.7 (-4.3) | 4/14 (0.031) | 86.4 | 13.51 | 80.0 | 14.19 | 77.0 |
| R2, soup t = 0.25 | 80.9 | 82/86/77 | 81.7 (-5.3) | 5/18 (0.011) | 87.2 | 13.47 | 79.2 | 14.23 | - |

Every candidate kept all 64 WikiText windows finite under P1. The rule for a 3-seed confirmation was fixed before the
screen ran. A candidate needed an implied drop of at most 2.5, stock ARC of at least 85.0, stock ppl below 13.70, no
non-finite P1 window, and P1 ARC of at least 80. No candidate met the IFEval condition, so `prep.sh` and the
confirmation did not run.

What round 2 shows:

- **Corpus distillation has stopped moving IFEval.** R2 matches base better than R on the training rows (stock KL
  0.031 against 0.036), and it scores the same IFEval union, 82.1. Both rounds assumed that lower teacher-forced KL on
  `instruction_following` rows restores IFEval. R's first 200 steps fit that assumption (+2 union points over
  028bf61e). The next 264 steps contradict it.
- **The lost items are spread out, not a fixed set.** Across the 18 candidates with an IFEval union, each loses 14 to
  24 items that base passes and gains 3 to 11 that base fails. Together they lose 59 different base-passing items.
  18 of those are lost by exactly one candidate, 18 by at least half, and only `ifeval:117` by all 18. The training
  lowered IFEval a little on many items. It did not break a few specific instruction types.
- **The remaining spread is noise around about 82.** The 12 soups and R-family candidates imply 82.3 ± 0.9. A drop of
  at most 2.5 needs 84.5, which is 2.5 standard deviations above that mean. Every screen scores the same 246 items
  that check #4 measures. Picking the best of more candidates would select for luck on those items, and the result
  would not hold on items outside seeds 0-2.

## What would likely close the gap

The gap needs a training signal that targets the student's own generations, not more of the same rows:

1. **Distill on the teacher's own responses.** Generate base's greedy answers to the corpus's `instruction_following`
   prompts, which may reuse seen prompts because the targets are new. Then train the same KL on those sequences, or
   on the student's own samples scored by the teacher. IFEval fails inside long generated answers, and corpus rows
   are written by other models, so teacher-forced KL on them stops short of those failures. The cost is about $3 for
   generation, 200 steps and a screen, plus about $5.5 for the 3-seed confirmation.
2. **Check any winner on held-out IFEval items.** IFEval has 541 prompts and seeds 0-2 draw 246 of them. Scoring the
   winner and base on the other 295 gives an estimate that no candidate was selected on. All 18 IFEval screens so
   far scored the same 246 items.

`prep.sh` (now with `TRAINED`, so a soup of R2 uses the screen's formula), the reload check in `recovery.py soup`,
and `upload_hf.py` (now handles a checkpoint with no training circuit and deletes files the new revision no longer
ships) are ready for that confirmation. None of them has run yet.

## Spend

Modal, at list price from client wall time (an upper bound; `gate/modal_ledger.jsonl`, the `ifeval-rec*` entries):
**$7.71**, of which round 1 cost $4.49 and round 2 cost $3.22.

| Job | GPU | Wall (s) | USD |
| :-- | :-- | --: | --: |
| `ifeval-rec-screen` (failed at start: checkpoint tensor names are `backbone.*`, the module's are not) | H200 | 37 | 0.05 |
| `ifeval-rec-screen2` (control, 4 soups, 3 checkpoints) | H200 | 1,168 | 1.62 |
| `ifeval-rec-train` (200 steps + screen of R) | H200 | 1,258 | 1.74 |
| `ifeval-rec-screen3` (R + soup, 3 extrapolations) | H200 | 774 | 1.07 |
| `ifeval-rec2` (264 steps + screen of 6 R2 candidates) | H200 | 2,323 | 3.22 |

All on H200 because the screen calibrates P1 on 128 rows. One GPU container at a time throughout.

## Reproduce

```bash
G=competition/fhe_nemotron
modal run $G/modal_runner.py --gpu H200 --name ifeval-rec-screen2 \
  --cmd "bash $G/results/final/recovery/scripts/screen.sh"
modal run $G/modal_runner.py --gpu H200 --name ifeval-rec-train \
  --cmd "bash $G/results/final/recovery/scripts/recover_train.sh"
X=/mnt/fhe/runs/ifeval-rec-train/checkpoint
modal run $G/modal_runner.py --gpu H200 --name ifeval-rec-screen3 --cmd "env CANDIDATES='combo:$X:2:0 \
  combo:$X:1:0.2 combo:$X:2:0.2 combo:$X:3:0' bash $G/results/final/recovery/scripts/screen.sh"
C=/mnt/fhe/runs/ifeval-rec2/checkpoint-step200
modal run $G/modal_runner.py --gpu H200 --name ifeval-rec2 --cmd "env INIT=$X SKIP_ROWS=55034 SAVE_EVERY=200 \
  STEPS=264 LR=8e-6 MINUTES=35 PREP=0 CANDIDATES='soup:0.2 soup:0 soup:0.15 soup:0.25 combo:$C:1:0 \
  combo:$C:0.8:0.2' bash $G/results/final/recovery/scripts/recover_train.sh"
python $G/results/final/recovery/scripts/summarize_screen.py
```

`recovery/scripts/prep.sh` and `recovery.py soup` write a candidate as a checkpoint and calibrate its five circuits on
it, for the confirmation step. `recover_train.sh` calls them only when its screen clears its gate. No screen has
cleared it, so neither has run.
