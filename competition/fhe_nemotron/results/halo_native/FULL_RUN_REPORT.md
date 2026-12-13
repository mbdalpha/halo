# Halo-native full run: 2,000 steps on HF Jobs, P1/P2/P3 calibration and the 3-seed eval (2026-12-12)

`halo_fhe_distill.py` ran the 028bf61e P1 recipe (`configs/halo_fhe_nemotron4b.yaml`) for all 2,000 steps inside the
stock Halo 1.3.1 image (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) on one HF Jobs H200. The weights, three
circuits calibrated on them, and the same `eval_fhe.py` protocol as `../final/eval_3seed_summary.json` were then
compared with 028bf61e and with the base model. Machine-readable results: `eval_3seed_halo_native.json`
(`scripts/summarize_full.py`). Raw outputs: `full_run/`.

**Verdict.** The Halo-native weights reproduce 028bf61e within noise in every mode. No task differs significantly per
item (the smallest p is 0.13). Composite deltas against 028bf61e: stock −0.2 ± 0.2, P1 −0.5 ± 1.2, P2 −0.1 ± 0.9, P3
+0.3 ± 1.1. Halo check #4 still fails on IFEval, as it did for 028bf61e: −5.3 ± 3.8 against base (5 items gained, 17
lost, p = 0.017), against 028bf61e's −5.0 ± 4.0. The one regression is a single non-finite WikiText window at seed 2
under P2 and P3 (0 for 028bf61e). The branch `halo-native` is ready to review. `main` is unchanged.

## Private Hub repo `mbdalpha/nemotron-3-nano-4b-fhe` (private throughout)

| Ref | Commit | Contents |
| :-- | :-- | :-- |
| `main` | `03f0150c` | unchanged: 028bf61e weights + P1/P1.5/P2/P2n0/P3 circuits |
| `halo-native` | `270a16e7` | step-1000 backup (stock `NemotronHForCausalLM`, tokenizer, train circuit) |
| `halo-native` | `1a9985b6` | step-2000 weights: what every row below scored |
| `halo-native` (head) | `261af3bc` | + `circuits/p1.json`, `p2.json`, `p3.json`; `fhe_circuit_config.json` = P1 |

`scripts/hub_push.py` commits only to `halo-native`. It refuses a public repo and checks that `main` did not move
(receipts: `full_run/train/hub_step*.json`, `full_run/hub_circuits.json`). The branch holds no file from `main`.

## Training (job `6b1c66e0cc12545d6562e708`)

2,000 steps in 10,330 s of `train_runtime` (5.13 s per step on average, peak 66.24 GiB allocated). Recalibrations ran at
steps 501, 1001 and 1501, as in 028bf61e. `full_run/train/` holds `fhe_steps.jsonl.gz`, `log_history.jsonl.gz`,
`trainer_state.json` (log history moved to its own file), `verify.json` and `job.log.gz`. The private bucket
`mbdalpha/jobs-artifacts/halo-native-full/` holds the uncompressed originals.

Means per step window, Halo against the 028bf61e loop (`../full/train/train-log.jsonl`) on the same rows:

| Steps | `kl` | `kl_plain` | `L_var` | grad norm |
| :-- | :-: | :-: | :-: | :-: |
| 1-250 | 0.1631 / 0.1603 | 0.0390 / 0.0383 | 0.0128 / 0.0127 | 1.740 / 1.729 |
| 251-1000 | 0.1015 / 0.1006 | 0.0489 / 0.0487 | 0.0111 / 0.0110 | 1.149 / 1.153 |
| 1001-1750 | 0.0746 / 0.0741 | 0.0337 / 0.0331 | 0.0103 / 0.0103 | 0.935 / 0.928 |
| 1751-2000 | 0.0666 / 0.0664 | 0.0274 / 0.0272 | 0.0102 / 0.0102 | 0.797 / 0.791 |

The curves track each other to within 2%. **One difference:** 143 of the 16,000 circuit rows went non-finite (028bf61e:
4). About 60 fell in steps 1-250 and about 80 in steps 251-1000, and 2 came after step 1000. A non-finite row adds no
gradient. Inferred, not measured: Halo's kernels (its patched Mamba scan, mem-efficient SDPA) or its KL over T-1
positions (`SUMMARY.md`) move early circuit rows over the edge more often. The eval below shows no cost from it.

`verify.json`: `checkpoint-2000` loads as `NemotronHForCausalLM` with the base model's exact key set. Its logits are
finite with stock ops and under its train circuit, and the two agree on top-1 at every position of the test prompt.

## Circuits (job `6b1c9126cc12545d65638eb0`, step 1)

`seq_calibrate.py diag` on `1a9985b6`, 128 corpus calib rows, 32 WikiText windows. The recipe strings are those of
028bf61e's circuits: P1 = `results/full/scripts/recal.sh` `p1`, P2 = its `p2s127`, P3 =
`results/final/p3/scripts/diag_staged.sh` `st2`.

| Circuit | sha256 | Levels / refreshes | diag ppl (stock 13.479) | KL to stock | 028bf61e diag ppl |
| :-- | :-- | :-: | --: | --: | --: |
| P1 | `63f330c2` | 689 / 63 | 13.781 | 0.052 | - |
| P2 | `970ac916` | 955 / 87 | 13.811 | 0.053 | 13.800 |
| P3 | `381d9933` | 1191 / 109 | 13.810 | 0.053 | 13.797 |

All 0 non-finite positions. The 028bf61e column is the P3 probe's run (`../final/p3/p3_probe_summary.json`, stock
13.456). Full report: `full_run/calib/report.json.gz`, budgets: `full_run/calib/ckks_budget.jsonl`.

## 3-seed eval

`eval_fhe.py`, seeds 0-2, `FHE_FUSED_CHEBYSHEV=1`, judged (alpha 1, no clamp), the same slices as
`../final/eval_3seed_summary.json`: GSM8K 200, ARC-C 250 and IFEval 100 per seed, fresh_eval_v1 250 (fixed), and 64
WikiText-103 windows. The 028bf61e and base rows are copied from that file, except Base P3, which was rescored on
2026-12-13 under this run's own `circuits/p3.json` (below). Mean ± sample std over seeds.

| Model / mode | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite | WikiText ppl | Levels |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| **Halo-native, stock ops** | 88.7 ± 3.3 | 83.1 ± 3.2 | 81.7 ± 4.0 | 29.2 | 70.6 ± 1.9 | 13.88 ± 0.16 | - |
| 028bf61e, stock ops | 89.8 ± 1.5 | 83.2 ± 2.6 | 82.0 ± 4.6 | 28.4 | 70.9 ± 1.7 | 13.86 ± 0.16 | - |
| Base, stock ops | 90.2 ± 1.3 | 84.0 ± 3.2 | 87.0 ± 1.0 | 29.6 | 72.7 ± 1.3 | 13.52 ± 0.17 | - |
| **Halo-native, P1** | 84.5 ± 1.8 | 79.6 ± 2.8 | 80.3 ± 2.1 | 24.8 | 67.3 ± 1.4 | 14.34 ± 0.19 | 689 |
| 028bf61e, P1 | 85.5 ± 2.3 | 79.7 ± 2.7 | 80.3 ± 5.1 | 25.6 | 67.8 ± 1.1 | 14.31 ± 0.19 | 689 |
| Base, P1 | 54.3 ± 5.5 | 50.8 ± 0.7 | 35.3 ± 5.5 | 19.2 | 39.9 ± 1.1 | inf (3/1/3 windows) | 689 |
| **Halo-native, P2** | 84.2 ± 1.0 | 79.6 ± 3.4 | 79.3 ± 3.5 | 25.6 | 67.2 ± 1.4 | inf (0/0/1 windows) | 955 |
| 028bf61e, P2 | 86.2 ± 0.3 | 79.3 ± 3.1 | 78.0 ± 4.4 | 25.6 | 67.3 ± 1.4 | 14.34 ± 0.19 | 955 |
| Base, P2 | 53.5 ± 4.1 | 51.3 ± 1.4 | 36.7 ± 3.1 | 20.4 | 40.5 ± 1.2 | inf (4/1/4 windows) | 955 |
| **Halo-native, P3** | 85.2 ± 0.3 | 79.5 ± 3.6 | 79.3 ± 0.6 | 26.0 | 67.5 ± 0.8 | inf (0/0/1 windows) | 1191 |
| 028bf61e, P3 | 84.8 ± 2.4 | 79.9 ± 2.8 | 78.3 ± 5.9 | 25.6 | 67.2 ± 1.5 | 14.34 ± 0.19 | 1191 |
| Base, P3 | 54.0 ± 2.2 | 51.1 ± 1.0 | 34.0 ± 3.6 | 16.4 | 38.9 ± 1.1 | inf (5/1/6 windows) | 1191 |

Halo-native WikiText ppl on the windows that stay finite: P2 14.14 / 14.51 at seeds 0 / 1 and P3 14.14 / 14.51, against
P1's 14.12 / 14.48 / 14.41. Non-finite generated items count as failed. They are `ifeval:487` (seed 1, P1 and P2) and
`ifeval:233` (seed 0, P2; the same item 028bf61e loses under P2 and P3).

Paired against 028bf61e on the same items. In parentheses: items gained/lost, pooled over seeds, and a two-sided sign
test.

| Halo-native vs 028bf61e | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite |
| :-- | --: | --: | --: | --: | --: |
| stock ops | −1.2 ± 1.9 (11/18, p=0.26) | −0.1 ± 0.6 (2/4, p=0.69) | −0.3 ± 1.5 (8/7, p=1) | +0.8 (4/2, p=0.69) | −0.2 ± 0.2 |
| P1 | −1.0 ± 0.5 (15/19, p=0.61) | −0.1 ± 0.6 (4/6, p=0.75) | +0.0 ± 4.6 (7/7, p=1) | −0.8 (3/5, p=0.73) | −0.5 ± 1.2 |
| P2 | −2.0 ± 0.9 (13/23, p=0.13) | +0.3 ± 1.0 (8/6, p=0.79) | +1.3 ± 2.3 (13/9, p=0.52) | 0.0 (2/2, p=1) | −0.1 ± 0.9 |
| P3 | +0.3 ± 2.5 (18/17, p=1) | −0.4 ± 1.1 (4/7, p=0.55) | +1.0 ± 5.3 (13/10, p=0.68) | +0.4 (4/3, p=1) | +0.3 ± 1.1 |

Each circuit's cost against Halo-native's own stock ops: P1 −3.3 ± 0.6, P2 −3.5 ± 0.6, P3 −3.2 ± 1.1 composite
(028bf61e: −3.1, −3.6, −3.7). Against base stock ops: P1 −5.4, P2 −5.5, P3 −5.2 (028bf61e: −4.9, −5.4, −5.5). The other
pairs are in the JSON.

## Base under the Halo-native P3 circuit, seeds 0-2 (job `6b1ea8fe83f78225c4a2ae34`, 2026-12-13)

[scripts/base_p3_eval.sh](scripts/base_p3_eval.sh) scored `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de` under
`circuits/p3.json` of `halo-native` @ `261af3bc` (sha256 `381d9933`, checked in the job, the same file as `main`
@ `3d9fb7e8`) at seeds 0, 1 and 2 in one HF Jobs H200 container, stock `hopper-1.3.1`, `FHE_FUSED_CHEBYSHEV=1`, batch
64, no `--limit`. Each seed's item suite equals `halo_s{seed}_p3.json`'s, so the two arms pair item for item. Raw
outputs: `full_run/eval/base_s{0,1,2}_p3.json` and `.responses.jsonl.gz`, log `base_p3_job.log.gz`, job record
`base_p3_job.json`. It replaces the earlier base P3 row (seed 0 only, 028bf61e's P3 circuit `3d3fbc63`, composite 39.6),
which the JSON keeps under `superseded`.

| Seed | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite | Non-finite WikiText windows | Wall |
| :-: | --: | --: | --: | --: | --: | --: | --: |
| 0 | 56.5 | 51.2 | 33.0 | 16.4 | 39.275 | 5 / 64 | 600 s |
| 1 | 53.0 | 50.0 | 31.0 | 16.4 | 37.600 | 1 / 64 | 533 s |
| 2 | 52.5 | 52.0 | 38.0 | 16.4 | 39.725 | 6 / 64 | 550 s |
| **Mean ± std** | 54.0 ± 2.2 | 51.07 ± 1.0 | 34.0 ± 3.6 | 16.4 | **38.87 ± 1.12** | | |

Paired against Halo-native P3 (67.49 ± 0.84) on the same items, `paired.halo_p3_vs_base_p3`: composite **+28.6 ± 1.6**
(per seed +29.0 / +30.0 / +26.9), GSM8K +31.2 ± 2.4 (175 gained / 15 lost, p = 9e-36), ARC-C +28.4 ± 4.1 (193/18,
p = 3e-38), IFEval +45.3 ± 4.0 (115/3, p = 2e-30), fresh_eval_v1 +9.6 (39/15, p = 0.0015). 0 non-finite generated items.

## Halo check #4 (stock ops within 3 points of base)

| Task | Halo-native − base | 028bf61e − base | Passes |
| :-- | --: | --: | :-: |
| GSM8K | −1.5 ± 2.2 (16/25, p=0.21) | −0.3 ± 0.3 | yes |
| ARC-C | −0.9 ± 0.2 (8/15, p=0.21) | −0.8 ± 0.7 | yes |
| IFEval | **−5.3 ± 3.8 (5/17, p=0.017)**, per seed −7 / −1 / −8 | −5.0 ± 4.0 (7/20, p=0.019) | **no** |
| fresh_eval_v1 | −0.4 (6/7, p=1) | −1.2 | yes |

**IFEval over all 510 gradable items** (`full_run/ifeval/`). `recovery.py screen --heldout` was run as in
`../final/IFEVAL_RECOVERY.md` round 3: stock ops, batch 128, H200. Base scored in this job matches base from round 3
item for item on all 510 items. So 028bf61e's round-3 arm sits in the same layout and is listed here.

| Arm | Union of seeds 0-2 (246) | Held-out (264) | All 510 |
| :-- | --: | --: | --: |
| Halo-native | 81.3 (−3.3, 8/16, p=0.15) | **80.3 (−1.9, 8/13, p=0.38)** | 80.8 (−2.5, 16/29, p=0.072) |
| 028bf61e (round 3) | 80.9 (−3.7, 10/19, p=0.14) | 82.2 (+0.0, 8/8, p=1) | 81.6 (−1.8, 18/27, p=0.23) |
| Base | 84.6 | 82.2 | 83.3 |

On the 264 held-out items Halo-native is 1.9 below base (not significant) and 1.9 below 028bf61e (4 items gained, 9
lost, p=0.27). Over all 510 items Halo-native and 028bf61e differ by 0.8 (13/17, p=0.58). Neither model passes check #4
as pre-registered. Halo-native does not improve IFEval over 028bf61e.

## HF Jobs spend (cap $25.00; $0 Modal, $0 Brev)

| Job | Flavor | Runtime | Cost | Note |
| :-- | :-- | --: | --: | :-- |
| `6b1c6274cc12545d6562c5c9` | h200 | 17 s | $0.02 | `sync_out` died under pipefail before any checkpoint existed (fixed) |
| `6b1c662283f78225c49e83a6` | h200 | 1 min 53 s | $0.16 | Halo refused a non-empty `output_dir` (job files moved to `$JOBD`) |
| `6b1c66e0cc12545d6562e708` | h200 | 2 h 56 min | $14.67 | training + both pushes + checkpoint check; "ERROR" only because the EXIT trap overwrote exit status 0 (fixed) |
| `6b1c9093cc12545d65638bb4` | h200 | not started | $0.00 | public ECR returned 429 on the image pull |
| `6b1c9126cc12545d65638eb0` | h200 | 1 h 42 min | $8.53 | calibration, push, 3 seeds, IFEval screen; canceled when the redundant 028bf61e re-screen began |
| **Total** | | | **$23.38** | runtimes × $5.00/h, from job start/cancel timestamps; 0 jobs running at the end |

Base P3 rescoring (separate $5.00 cap, 2026-12-13): `6b1ea8fe83f78225c4a2ae34`, h200, 29 min 7 s running, **$2.43**;
0 jobs running at the end.

## Reproduce

```bash
G=competition/fhe_nemotron S=$G/results/halo_native/scripts
ARTIFACTS=mbdalpha/jobs-artifacts/halo-native-full bash $S/hf_job.sh full_train.sh h200 4h
JOB_ENV="-e WEIGHTS=1a9985b660e6967d32358b007b98acd84bad583d -e FHE_FUSED_CHEBYSHEV=1" \
  EXTRA_PATHS="$G/eval_data_prereg $G/results/full/scripts/common.sh $G/results/final/scripts/eval_seeds.sh \
  $G/results/final/recovery/scripts/recovery.py $G/results/gate/scripts/ckks_budget.py" \
  ARTIFACTS=mbdalpha/jobs-artifacts/halo-native-full/eval bash $S/hf_job.sh full_eval.sh h200 115m
EXTRA_PATHS=$G/eval_data_prereg ARTIFACTS=mbdalpha/jobs-artifacts/final-base-p3 bash $S/hf_job.sh base_p3_eval.sh h200 50m
python $S/summarize_full.py
```
