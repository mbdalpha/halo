# Final push, phase 1: review fixes, security, L2/L3/L6, Demo v2, 2026-12-11

- **Demo v2 passes end to end on the plaintext stand-in.** The prompt's tokens after the 5-token public chat-template
  prefix go through 52 encrypted decode steps, teacher-forced. Then 40 tokens are generated, with refresh ranges from
  a calibration set that does not contain the prompt. **92/92 steps match the PyTorch P3 chain, top-1 and top-5 in
  order.** No bootstrap input left its range across 10 SSM-state refreshes. KL is at most 1.0e-7 and layer 41's
  relative L2 at most 2.07e-4, the fp32 floor, with no rise after any refresh.
- **The per-head SSM state scale (C1c) closes the post-refresh precision loss on the H100.** On the same fixtures, after a
  forced refresh, the next step lands at layer-41 rel L2 2.1e-4 and KL 1.1e-8 with the fold. Without it, it lands at
  6.9e-3 and 7.5e-6: 32x and ~700x worse. That is the loss the 22-token demo showed after its first refresh.
- **L3 (drop unused levels early) cuts the 1x H100 token from 13.45 s to 12.94 s (-3.8%)**, with the same 170
  bootstraps and the same per-layer errors. On the stand-in it changes no value (bit-identical, 42 layers).
  **L2 (no per-operation synchronization) gives nothing on one H100**: L2+L3 took 13.25 s, 0.3 s slower than L3 alone,
  in both the cold and the warm pass. Its default stays off.
- **The encapsulation key estimates at 166.0 bits** (h = 32, the dense-to-sparse key at log Q'P' 112). The chain's bound
  stays the main key's 129.7. **dnum 7 stays out**: 127.6 bits at the same Q (measured overnight).
- **The HEonGPU build links again (B1).** The GPU encoder refuses coefficients of 2^63 or more. The cut WS6 files are gone.

Modal spend: **$4.35** of the $5.00 cap (itemized below). One container at a time, never more than one GPU. No app is
running.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, P3 circuit (sha256 `3d3fbc63…`),
no exact op, no refit. Chain: `bootparam_40_l18_stc_first_h192_d8.json` (129.7 bits). Library: Cheddar `ddca3f3c` with
the multi-device and overnight patches. Branch: `fhe/ws5-final-push`.

## Blocking fixes

- **B1, the HEonGPU build.** `gpu/ws5_jit.cu` now defines `Jit::begin_pass` and `Jit::idle`, as no-ops (HEonGPU has
  no prefetch), as `gpu/plaintext/ws5_jit.cpp` does. The HEonGPU image (`gpu/modal_gpu.py`, HEonGPU `62fa9b92`)
  compiles and links `ws5_gpu_verify` and `ws5_bench` again. `modal run gpu/modal_gpu.py::build` lists the binaries
  without a GPU.
- **Encoder overflow guard.** The `residues` kernel in `cheddar/session/gpu_encode.cu` no longer calls `llrint` on a
  coefficient it cannot hold. A coefficient with `|m| >= 2^63`, or one that is not finite, gets zeros and sets a sticky
  flag in mapped host memory. `GpuEncoder::check_overflow` throws on that flag, and `slots()` calls it after its
  synchronize, so the next decryption on that device reports the overflow. No run since has tripped it.
- **B6, cut WS6 files.** Removed `build_wc_grpo_dataset.py` (it held the red-team string literal), `eval_wc_safety.py`,
  `configs/fhe_wc_offline_grpo.yaml` and `configs/fhe_wc_scoring.yaml`. Also removed the two files that only they used:
  `train_fhe_offline_grpo.py` (the stage-2 White Circle GRPO trainer) and `configs/whitecircle_policies.json`. `grep -rn`
  finds no reference to any of them. Strings shaped like injections remain in one place: the pre-registered eval's
  privacy items (`eval_data_prereg/fresh_eval_v1.jsonl` and its generator `build_prereg_eval.py`). They test whether
  the model under evaluation resists an instruction inside a document, they are hashed into the pre-registration
  (sha256 `a6515273…`), and they are not WS6. Whether to keep them in the public fork is the participant's call.

## Security

`ckks_verify/cheddar/security_estimate.py --key encapsulation` estimates Cheddar's dense-to-sparse switching key.
That key is an RLWE sample under the sparse secret (`sparse_hamming_weight` 32), taken modulo the short base, as
Cheddar's `UserInterface::PrepareEvk(kDenseToSparseKeyIndex, GetNPForEvk(-1), …)` builds it: level 0's 2 terminal
primes and 2 auxiliary primes, [30539777, 37224449, 2147352577, 2146959361], log Q'P' 112.0, N 2^16, sigma 3.2. Lattice
estimator `67e4e7d7`, MATZOV cost model (`security_estimate_bootparam_40_l18_stc_first_h192_d8_encapsulation_targeted.json`):

| Attack | bits |
| :-- | --: |
| uSVP, BDD, dual, dual hybrid | infinite (log q too small for the lattice) |
| primal hybrid, no meet in the middle (guesses 62,534 coordinates) | 201.2 |
| primal hybrid with meet in the middle | 174.2 |
| **dual hybrid with meet in the middle** (EspJouKha20, 62,714 guessed, h1 12) | **166.0** |

The sparse-to-dense key is under the dense secret at the full PQ, which is the main key's instance. So the chain's
estimate stays the main key's **129.7 bits** (`security_estimate_…_d8_targeted.json`).

**L4, dnum 7: not kept.** At the same Q it estimates at 127.6 bits (`security_estimate_…_d7_targeted.json`, overnight).
That is below 128. Getting over 128 would mean dropping a Q prime, which costs a usable level, and the stack's circuits
need every one they have. The chain stays at dnum 8.

## L2 and L3 on one H100

**L3** (`--drop-early`, default 1) drops the levels nothing downstream uses before the operations that would carry them.
A drop is a rescale, so the operation that follows works on fewer RNS limbs:

- the norm before a matvec whose output is refreshed anyway keeps only what the matvec and that refresh need: MLP
  `up_proj`, Mamba `in_proj` and the conv, attention `q|k|v`;
- the arguments of ReLU^2's and Mamba's activation series keep only the series' depth plus what follows them;
- Mamba's group norm keeps only what keeps out_proj's output at the residual's levels;
- attention's `q`, and with it the key cache, keeps only what the scores and the first stage's refresh need.

Each target comes from exact level accounting (`ChebSeries::depth`, `norm_levels_used`). A drop is made only where a
refresh happens either way, or where the extra levels would be discarded at the residual. So no layer's output loses a
level and no bootstrap is added.

**L2** (`--op-sync 0`, default 1) skips the device synchronizations around every bootstrap, matvec and phase and after
every layer. The host then waits only where it needs a result.

One 1x H100! container ran the 42-layer P3 stack of every earlier receipt (`/fix/final-p3-42layer-gpu`) three times,
with the flags of the 13.42 s d8 receipt and two passes each (cold, then warm):

| Variant | warm s/token | cold s/token | bootstraps | median layer rel L2 | layer 41 rel L2 | next token |
| :-- | --: | --: | --: | --: | --: | :-- |
| base (`--op-sync 1 --drop-early 0`) | 13.451 | 14.95 | 170 | 1.02e-4 | 1.99e-4 | ` This`, top-5 in order |
| **L3** (`--drop-early 1`) | **12.940** | 14.75 | 170 | 1.06e-4 | 2.05e-4 | ` This`, top-5 in order |
| L2+L3 (`--op-sync 0 --drop-early 1`) | 13.246 | 15.17 | 170 | 1.00e-4 | 2.01e-4 | ` This`, top-5 in order |

(`receipt_cheddar_l23_{base,l3,l2l3}_1xh100_d8.json.gz`.) The per-phase breakdown of the two synchronized runs shows
where L3's 0.51 s comes from:

| Phase, 42 layers | base s | L3 s | change |
| :-- | --: | --: | --: |
| MLP `up_proj` (17 layers, 2 fewer limbs) | 1.529 | 1.339 | -0.189 |
| MLP ReLU^2 | 0.811 | 0.755 | -0.056 |
| Mamba activations (21 layers, 6 fewer limbs) | 1.595 | 1.456 | -0.139 |
| Mamba norm + `in_proj` | 2.423 | 2.360 | -0.063 |
| Mamba out (group norm, `out_proj`) | 1.528 | 1.492 | -0.037 |
| Mamba scan | 2.659 | 2.706 | +0.047 |
| attention project (`q|k|v`, 3 fewer limbs) | 0.543 | 0.481 | -0.062 |
| attention scores | 0.071 | 0.056 | -0.016 |
| bootstraps (170) | 2.935 | 2.934 | 0 |

Every refresh site now receives its input with exactly the levels it uses (2): ReLU^2 went from 4, Mamba `z|x|BC` from
8, `q|k|v` from 5, attention's first stage from 9. Layer outputs keep their 3 levels.

**Exactness on the stand-in** (`standin_l2l3_exactness.json`): the same 42 layers through the plaintext stand-in, with
`--op-sync 1 --drop-early 0` and with `--op-sync 0 --drop-early 1`. All 84 decrypted outputs and states were
bit-identical (max abs difference 0.0).

**L2 is not a win on one GPU.** The cold and warm passes put it 0.2-0.3 s behind L3 alone. One container ran each
variant once, so this is a measurement, not a profile. The bootstrap path (copy into the captured graph's input,
`cudaGraphLaunch`, copy out) has no host wait to hide, so on one GPU the device is the bottleneck either way. Why it
came out slower, rather than equal, is not established. A repeat A/B would cost ~$0.7, which the cap did not leave.
`--op-sync 0` stays opt-in. It may matter on 8 GPUs, where the host coordinates peers; Phase 2 should A/B it there.

## L6: throughput launcher

`ckks_verify/cheddar/run_throughput_64u.py` starts G independent one-GPU verifiers (`CUDA_VISIBLE_DEVICES=r`). Each
runs `batched_verify.py --stack --lanes B` over the 42-layer stack for its own batch of B users (64 users at G = B = 8),
with users rotated per GPU. The verifier now records each online pass's Unix start and end. The launcher takes the
window in which every process is in its passes, sums each process's rate over its passes inside that window, and
collects every lane's next-token top-1/top-5 and layers passed into `receipt_<tag>.json`. The aggregation was checked
on synthetic receipts. It has not run on GPUs. `--dry-run` prints the commands.

**Memory risk (inferred, not measured):** B = 8 needs 13.5 GiB of weights per GPU (8x8 receipt), plus 8 users' carried
state, roughly 630 SSM ciphertexts each at ~10 MB. That probably exceeds one 80 GB H100. `--users-per-gpu 4` (32
users) is the fallback.

## Demo v2: encrypted prefill, calibration-set ranges, the fixes

**C1a, the multi-token attention slowdown.** `Attention::staged_constants` now parses the staged circuit's
coefficients once, and computes each head's gmax once (its 4,001-point scan). Each decode step it rebuilds only what
depends on the key count: the score scales and offset, g, the valid-key masks, the stages' argument maps, and stage 0's
series (kappa). Those constants are marked transient, so Cheddar encodes them from its stream-ordered pool
(`Encoder::encode_transient`). Before, every one went through an exact `cudaMalloc`, and the `cudaFree` when the step
dropped it synchronized the device. The constants that do not depend on the key count (head_two, the extract masks,
the later stages' series) keep their plaintexts across steps.

| | before (22-token demo, 8x H100) | after |
| :-- | --: | --: |
| `advance` per step (host) | 1.34-1.72 s | 0.059 s (1x H100), 0.046 s median (stand-in, 91 steps) |
| step 1 vs step 0 | attention +1.16 s (1.12 -> 2.28 s) | whole step +0.33-0.46 s (12.80 -> 13.26 s, 1x H100) |

The "after" GPU numbers come from a 2-step smoke on 1 H100 with `--op-sync 0`, where per-layer times are host times,
so the comparison uses whole-step totals. The 8x H100 figure is Phase 2's to measure.

**C1c, the per-head SSM state scale.** A layer's Mamba heads differ by up to 7 orders of magnitude in state (layer 0
spans 1.9e-4 to 1227 on the calibration set). One refresh range per layer lost the small heads' state at every refresh.
When a fixture's bounds carry each head's largest state (`ssm_state_heads`), the carried state now holds h / 2^e_h for
head h, each head within 0.8 of one range. 2^-e_h folds into `sel[k]` (the inflow dt x B) and 2^e_h into
`block_mask[k]` (y = sum_n h C). It costs no level and no bootstrap. The client encrypts the scaled initial state, and
`decrypt_states` scales back. e_h is raised where needed to keep the inflow's dt x 2^-e_h under 2^8 (|x| <= 2^k_x,
|dt| <= its static value), well inside CKKS's range. `--ssm-head-scales 0` turns it off.

| Step 1 after a forced refresh, 1x H100, same fixtures | layer-41 rel L2 | KL |
| :-- | --: | --: |
| one range per layer (`--ssm-head-scales 0`) | 6.87e-3 | 7.5e-6 |
| **per-head scales** | **2.13e-4** | **1.1e-8** |
| step 0, before any refresh (both) | 1.79-1.87e-4 | 1.3-1.5e-9 |

(`receipt_cheddar_demo2_smoke{,_nofold}_1xh100_d8.json`; `--decode-refresh-every 1` forces the refresh after step 0.)

**C1b, calibration-set ranges and encrypted prefill.** `multitoken.py calibrate` runs the PyTorch chain on 12
calibration prompts (`ckks_verify/calib_prompts.json`). They are the first rows of the train splits the circuit itself
was calibrated on: GSM8K train 0-7, ARC-Challenge train 0-1 and UltraChat train_sft 0-1. Each run starts from the
public prefix, teacher-forces the prompt (truncated at 72 tokens), then takes up to 48 greedy tokens: 991 decode steps
in 1,158 s on a 16-core CPU. Every refresh site's largest value over all of them, per Mamba head and per gated group,
is `calib_bounds_p3_public5.json`. `export --bounds … --bounds-margin 1.5` writes those, times 1.5, into the fixtures,
and nothing of the test prompt sets a range. The chain now carries each layer's state from step to step (O(L) per
trajectory instead of O(L^2)), and step 0 is checked against the fixture export's own output.

The prompt was chosen by a rule fixed before the export. Among 8 candidates written for this demo (none in the
calibration set), it is the first whose P3 greedy answer (HF generate) ends with `<|im_end|>`, has 40-56 tokens and
contains the expected number. An earlier round with "Show the steps briefly." produced answers over 60 tokens for every
candidate.

> **Prompt:** A train travels at 60 km per hour for 3 hours and then at 40 km per hour for 2 hours. How far does it
> travel in total? Answer in two short sentences.
>
> **Decrypted answer:** The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours. In total,
> it travels 260 km.

The chat prompt is 58 tokens. The client encrypts the state of the 5 public tokens (`<|im_start|>system\n<|im_end|>\n`),
and the other 53 go through the circuit encrypted: 52 teacher-forced steps, the last of which predicts the answer's
first token. The answer is correct (60 x 3 + 40 x 2 = 260). The P3 circuit student (HF generate) writes the same 40
tokens; the stock model words it differently and is also correct. The largest ratio of a test value to its
calibration maximum is 2.19, on one small SSM head (layer 4, head 3). With its power-of-two range it still reached only
0.68 of that range. Every layer-wide site stayed within 1.03 of its calibration maximum (`demo2_trajectory.json`).

**Stand-in result** (`receipt_plaintext_demo2.json.gz`; exact arithmetic, levels tracked, any bootstrap input
outside [-1, 1] throws):

| Steps | top-1 | top-5 order | KL max | layer-41 rel L2 max (mean) | smallest PyTorch top-1 margin |
| :-- | --: | --: | --: | --: | --: |
| 0-51, encrypted prefill (teacher-forced) | 52/52 | 52/52 | 1.0e-7 | 2.07e-4 (1.61e-4) | 0.018 |
| 52-91, generated | 40/40 | 40/40 | 2.7e-8 | 1.89e-4 (1.50e-4) | 0.118 |

The SSM state was refreshed after steps 8, 17, …, 89 (10 times, 630 bootstraps each); the stand-in counts the state's
levels one lower than Cheddar, which refreshes every 10 steps. Layer 41 after each refresh stays at 1.4-1.8e-4. Step 0
is bit-identical to the single-token path on the same fixtures (`standin_demo2_single_token_check.json`). The
stand-in's refresh is exact apart from the sine term, so the H100 smoke above is the measure of C1c.

**1x H100 smoke** (2 steps, `--op-sync 0 --decode-refresh-every 1`): both steps match the chain's top-1 and top-5 in
order. Step 0 took 12.80 s for 42 layers, step 1 13.26 s, and each forced refresh 11.7 s on one GPU. Setup to the first
step took 148 s.

## Phase 2

- Demo v2 on 8x H100: `modal run ckks_verify/cheddar/modal_cheddar.py::multitoken --stage gpu --fixtures-dir
  /fix/mt/demo2 --steps 0 --tag cheddar_demo2_8xh100_d8 --timeout 2400`. The 92-step decode needs more than the old
  540 s; `--timeout` and `--gpus` are new. Adding `--verifier-args "--primary-giants 0 --op-sync 0"` would A/B L2 on 8
  GPUs.
- Throughput: `python ckks_verify/cheddar/run_throughput_64u.py --gpu-binary <cheddar_verify> --fixtures-from
  <b42-u0> … --fixtures-from <b42-u7> --out-dir <dir> --tag cheddar_throughput_8x8 [--users-per-gpu 4]`.
- L3 is on by default (`--drop-early 1`); every Phase 2 receipt includes it.

## Spend

`modal billing report`, app `ws5-final-push`:

| Container | $ |
| :-- | --: |
| security: encapsulation estimate, twice (the first run's dual MITM call was wrong) | 0.21 |
| CPU: probe (8 prompts, all over 60 tokens) + calibration | 0.74 |
| CPU: probe (8 prompts) + export of the chosen one | 0.30 |
| CPU: HEonGPU build check | 0.003 |
| CPU: stand-in L2/L3 exactness | 0.08 |
| CPU: stand-in Demo v2 decode, 92 steps (4,151 s) | 1.46 |
| 1x H100!: Demo v2 smoke x2, L2/L3 A/B x3 (1,090 s) | 1.56 |
| **Total** | **4.35** |

## Code

- `gpu/ws5_gpu_verify.cpp`: `--op-sync`, `--drop-early`, `--ssm-head-scales` (or `WS5_OP_SYNC`, `WS5_DROP_EARLY`,
  `WS5_SSM_HEAD_SCALES`), `--decode-refresh-every`; transient constants; the staged-constant rebuild; the per-head
  state scale; per-pass Unix timestamps.
- `gpu/ws5_jit.cu` (B1); `cheddar/session/gpu_encode.{cu,hpp}` (the guard); `cheddar/session/heongpu/heongpu.hpp`
  (`encode_transient`).
- `multitoken.py`: `calibrate`, `--public-prefix`, `--bounds`, the carried-state chain, teacher-forced `drive`.
- `cheddar/modal_cheddar.py`: `plan` and `standin_ab` stages, `multitoken` suite steps, `--gpus`/`--timeout` for the GPU
  decode; `gpu/modal_gpu.py::build`; `cheddar/security_estimate.py --key encapsulation`;
  `cheddar/run_throughput_64u.py`.
