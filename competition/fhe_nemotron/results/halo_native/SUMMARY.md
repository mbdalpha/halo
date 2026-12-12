# Halo-native FHE distillation smoke on HF Jobs

The full 2,000-step run, its P1/P2/P3 circuits and the 3-seed eval are in `FULL_RUN_REPORT.md`.

`halo_fhe_distill.py` runs the 028bf61e P1 recipe through Halo. `FHECircuitDistillationTrainer` subclasses
`DistributedTeacherDistillationTrainer`, and `train()` is Halo's. Halo's parser reads
`configs/halo_fhe_nemotron4b.yaml`. Halo's loaders place the student and the frozen teacher, Halo builds AdamWBF16 and
the cosine schedule, and Halo's checkpoint writer saves the weights. The FHE parts are a `TrainerCallback`
(`FHECircuitSchedule`: alpha, the anchor micro-batches, recalibration, `fhe_steps.jsonl`), a `compute_loss` that adds
`L_var`, `L_range` and `L_stab` to Halo's forward KL, and a `save_model` that saves through Halo with the student on
its stock modules and then writes `fhe_circuit_config.json`. `tests/test_halo_fhe_distill.py` pins the YAML to
`results/full/train/pilot-meta.json`.

## Smoke

HF Jobs `h200` (1x H200 141 GB), stock image `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (Halo 1.3.1 at
`/workspace/halo`, torch 2.11.0+cu130, transformers 5.26.0). The code of a commit is mounted read-only at `/code`
(`scripts/hf_job.sh`), and `scripts/smoke.sh` runs inside the container.

| Job | Commit | Billed | Result |
| :-- | :-- | --: | :-- |
| `6b1c5bdc83f78225c49e3a3e` | bb18b158 | 360 s, $0.50 | tests and 10 steps passed; the checkpoint check crashed (a JSON bug in the checker) |
| `6b1c5d8983f78225c49e437e` | ee5e6053 | 490 s, $0.68 | every stage passed: `smoke/` |

Job 2 ran the 14 CPU tests, then 10 steps of the recipe as written. Those 10 steps covered three recalibrations
(steps 2, 5 and 8) and the final save. A check of that checkpoint followed, then 3 steps with
`--fhe_homotopy_frac=1.0`. On a Modal CPU container the same 14 tests passed beside the existing
`test_seq_calibrate.py` and `test_poly_ops.py`, 53 in all, for $0.04.

**Parity with the 028bf61e run.** Step 1 is the only step with the same weights on both sides. Halo's warmup applies
learning rate 0 on it, and the pilot's step 0 applied 1.5e-7. Its logged values are means over the same 16 rows:

| | `kl` | `kl_plain` | `L_var` | median / p99 norm variance ratio | grad norm |
| :-- | --: | --: | --: | --: | --: |
| 028bf61e pilot, step 0 | 0.464715 | 0.000562 | 0.013161 | 3.748239 / 102.253068 | 3.5625 |
| Halo, step 1 | 0.466150 | 0.000555 | 0.013161 | 3.748239 / 102.253068 | 3.5781 |

The circuit's variance statistics agree to every logged digit, so the rows, their order, the calibration rows and the
calibrated circuit are the same. The KLs differ by 0.3% and 1.3%. The cause is not measured. Inferred: Halo's
Nemotron-H scan patch and its Hopper SDPA backend choice, which both touch the teacher's and the student's stock ops.

**Steps 1-10** (`smoke/log_history_recipe.jsonl`, `smoke/fhe_steps_recipe.jsonl`). Every value was finite: 0 of 80
circuit rows were non-finite, and `range_loss` and `stab_loss` stayed 0. `kl` went from 0.466 to 0.222 and `L_var` from
0.0132 to 0.0133. `kl_plain` rose to 0.04-0.07 from step 3 on, because a 10-step run warms up in one step and then
trains at the full 1.5e-5. The 028bf61e run averaged 0.038 over its steps 0-249.

**Throughput.** Steps 3-10 took 4.89-5.39 s, a mean of 5.11 s in job 2 and 5.29 s in job 1. `step_s` excludes
recalibration. Job 2's `train_runtime` of 73.5 s covers 53.3 s of steps, three recalibrations and one 7.9 GB save. The
028bf61e loop took 10,049 s for 2,000 steps on a Modal H200, 5.02 s per step with everything included.

**Memory.** Peak allocated 66.24 GiB (`torch.cuda.max_memory_allocated`), reached at the first recalibration next to
the optimizer state.

**Checkpoint** (`smoke/verify.json`). `checkpoint-10` loads as `NemotronHForCausalLM` with no missing or unexpected key,
under the base model's exact key set. Its logits are finite with stock ops and under its own `fhe_circuit_config.json`.
That config's summary gives 789 levels and 72 refreshes per token, as `../full/p1-fhe-circuit-config.json` does (689 and
63 count only the polynomial ops P1 keeps). Stock ops and the circuit pick the same top-1 token at every position of a
test prompt.

**Alpha ramp** (`smoke/fhe_steps_ramp.jsonl`, `smoke/job.log`):

| alpha | 0 | 0.333 | 0.667 |
| :-- | --: | --: | --: |
| `kl` | 0.000625 | 0.0321 | 0.128 |

At alpha 0 the circuit rows match stock ops, whose `kl_plain` was 0.000555.

## Projection for 2,000 steps (1x H200)

2,000 x 5.11-5.29 s gives 10,220-10,580 s. Add about 130 s of startup and about 45 s of recalibration and saves, for
2.9-3.0 h, inferred from the smoke's per-step and per-save times. The startup is the image pull plus about 29 s of
model load and calibration.

| Platform | Offer | $/h | 2,000 steps |
| :-- | :-- | --: | --: |
| HF Jobs | `h200`, 1x H200 141 GB, available | 5.00 | $14.4-14.9 |
| Modal | H200, list price | 4.99 | $14.4-14.9 |
| Brev | Nebius `gpu-h200-sxm.1gpu-16vcpu-200gb` | 6.48 | $18.7-19.3 |
| Brev | cheapest 1x H100 80 GB (Hyperstack) | 3.24 | not tested: 66.2 GiB peak allocated |

HF Jobs has no H100 flavor. Its `a100-large` costs $2.50/h, but an A100 is outside Halo's supported GPUs. The
container's disk is deleted when the job exits. A full run on HF Jobs therefore has to copy its checkpoints to a private
bucket or a private model repo before the job ends.

## Where the Halo run differs from the pilot loop

- **Warmup.** Halo's cosine schedule uses `step / 100` over the first 100 steps, the pilot `(step + 1) / 100`. Halo's
  first step therefore applies learning rate 0. From step 100 on the two schedules are equal.
- **KL positions.** Halo averages the KL over a row's T-1 shifted positions. The pilot averaged over all T positions,
  so Halo drops each row's last position.
- **Kernels.** Halo patches Nemotron-H's Mamba scan per group, which its docs give as equal to upstream within 1e-7. On
  Hopper it runs masked SDPA calls on the mem-efficient kernel. Both apply to the teacher and to the student's stock ops.
- **Not in the recipe.** `FHE_FUSED_CHEBYSHEV=1` is an evaluation flag: the 028bf61e training ran without it, and so
  does this YAML. The 028bf61e run held alpha at 1 from step 0 (`homotopy_frac 0`) and recalibrated at 25, 50 and 75%,
  never at 100%. The YAML does the same, and `--fhe_homotopy_frac` turns the ramp on.

## Spend

HF Jobs billed 850 s of `h200`, $1.18. Modal billed two CPU test runs, $0.04. The total is $1.22. The code sync created
the private bucket `mbdalpha/jobs-artifacts`, which holds the two staged code copies, about 1 MB each.
