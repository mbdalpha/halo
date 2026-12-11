# Demo v2 on 8x H100: 92 encrypted steps, 92/92 match PyTorch P3, 2026-12-11

- **The whole answer comes out of the encrypted circuit, and every step matches the PyTorch P3 chain.** After a 5-token
  public chat-template prefix, 53 prompt tokens go through the 42-layer circuit encrypted (52 teacher-forced prefill
  steps). Then 40 tokens are generated, ending with `<|im_end|>`, all on the 129.7-bit `dnum 8` chain. **Prefill top-1
  52/52, generated 40/40, total 92/92; top-5 in the same order 92/92.** The decrypted answer is the P3 student's,
  word for word, and it is correct (60 x 3 + 40 x 2 = 260 km).
- **9 live encrypted SSM-state refreshes** (after steps 9, 19, ..., 89; 630 bootstraps each, 1.53 s on 8 GPUs). No
  refresh degraded the steps that follow it. The median layer-41 rel L2 of each 10-step segment stays between 1.8e-4
  and 3.0e-4. The 22-token demo, before the per-head state scale, rose to 1.6e-2 after its first refresh.
- **Largest error: KL 1.33e-6, layer-41 rel L2 8.34e-4, both at step 49.** That step is in the prompt's chat-template
  tail and comes just before a refresh, not after one (see Precision). The top-1 margin there is 1.99, so nothing came
  close to flipping. The median over all 92 steps is KL 9.4e-9 and layer-41 rel L2 2.24e-4.
- **6.671 s per token, mean over all 92 steps (0.150 tok/s), including the refreshes.** 92 steps took 613.95 s of wall
  time. Eval averages 6.367 s per step, and the per-step attention advance is 0.049 s (median). The 22-token demo ran
  at 9.09 s per token on this setup.

Modal spend: **$7.61** (cap $12.00), one `gpu="H100!:8"` container. Afterwards `modal app list` shows no app running.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, P3 circuit (sha256 `3d3fbc63…`),
no exact op, no refit. Chain: `bootparam_40_l18_stc_first_h192_d8.json` (129.7 bits). Library: Cheddar `ddca3f3c` with
the multi-device and overnight patches. Verifier flags: `--preset slim --correct-sites gated,cubic --cache-gb 0
--reserve-gb 12 --gpus 8 --primary-giants 0`, with the defaults `--drop-early 1` (L3), `--op-sync 1` and
`--ssm-head-scales 1`. Fixtures: `/fix/mt/demo2` (Phase 1's export, refresh ranges from `calib_bounds_p3_public5.json`
= `/fix/mt/calib/calib_bounds.json` x 1.5). Branch: `fhe/ws5-demo2`, from `work` @ `115be1ef`.

## Prompt

> A train travels at 60 km per hour for 3 hours and then at 40 km per hour for 2 hours. How far does it travel in
> total? Answer in two short sentences.

The chat prompt is 58 tokens. Phase 1 chose this prompt by a rule fixed before the export, and it is not in the
calibration set.

| Part | Tokens | Text | How it runs |
| :-- | --: | :-- | :-- |
| public prefix | 5 (0-4) | `<|im_start|>system\n<|im_end|>\n` | plaintext chain; the client encrypts its SSM/conv/KV state as step 0's initial state |
| encrypted prompt | 53 (5-57) | `<|im_start|>user\nA train travels … two short sentences.<|im_end|>\n<|im_start|>assistant\n<think></think>` | one encrypted 42-layer step each: steps 0-51 are the teacher-forced prefill, and step 52 takes the last token (`</think>`) and puts out the first answer token |
| generated | 40 | the answer below | steps 52-91; each step's decrypted top-1 is encrypted and fed back, and the last token (`<|im_end|>`) is not fed back |

The circuit never sees a plaintext token, an intermediate activation or a state. The client looks up each token's
embedding row and encrypts it. It decrypts only layer 41's output, then applies the circuit's polynomial final norm
and `lm_head` in float64.

## Output

| Source | Text |
| :-- | :-- |
| **Decrypted (8x H100, CKKS)** | The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours. In total, it travels 260 km.`<|im_end|>` |
| PyTorch P3 chain (same circuit, float, step by step) | The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours. In total, it travels 260 km.`<|im_end|>` |
| P3 circuit student (HF generate) | The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours. In total, it travels 260 km.`<|im_end|>` |
| Stock ops (same weights, exact ops, 49 tokens) | The train travels 180 km at 60 km/h for 3 hours. It then travels 80 km at 40 km/h for 2 hours. In total, it covers 260 km.`<|im_end|>` |

The stock-ops model words the answer differently from the polynomial circuit, so they do not agree token by token,
but both get 260 km. The encrypted run is measured against P3, the function it computes.

| Match | Count |
| :-- | --: |
| prefill top-1 (`prefill_match`) | **52/52** |
| generated top-1 (`gen_match`) | **40/40** |
| total top-1 (`total_match`) | **92/92** |
| top-5 in the same order | **92/92** (52/52 prefill, 40/40 generated) |
| smallest PyTorch top-1 margin | 0.018 (step 40, prefill), 0.118 (step 67, generated) |

Every generated token (`␣` is a space):

| step | gen # | decrypted | PyTorch P3 | top-1 | top-5 order | KL | layer-41 rel L2 | P3 top-1 margin |
| --: | --: | :-- | :-- | :-: | :-: | --: | --: | --: |
| 52 | 1 | `The` | `The` | ✓ | ✓ | 2.4e-07 | 2.69e-04 | 1.952 |
| 53 | 2 | `␣train` | `␣train` | ✓ | ✓ | 1.2e-08 | 2.60e-04 | 4.542 |
| 54 | 3 | `␣travels` | `␣travels` | ✓ | ✓ | 9.8e-09 | 2.11e-04 | 3.089 |
| 55 | 4 | `␣` | `␣` | ✓ | ✓ | 1.1e-07 | 2.64e-04 | 3.262 |
| 56 | 5 | `1` | `1` | ✓ | ✓ | 1.2e-09 | 1.66e-04 | 2.114 |
| 57 | 6 | `8` | `8` | ✓ | ✓ | 6.4e-10 | 1.61e-04 | 5.781 |
| 58 | 7 | `0` | `0` | ✓ | ✓ | 3.8e-11 | 2.52e-04 | 9.972 |
| 59 | 8 | `␣km` | `␣km` | ✓ | ✓ | 1.8e-08 | 1.82e-04 | 3.364 |
| 60 | 9 | `␣in` | `␣in` | ✓ | ✓ | 1.3e-07 | 2.62e-04 | 0.502 |
| 61 | 10 | `␣the` | `␣the` | ✓ | ✓ | 3.8e-08 | 2.40e-04 | 3.369 |
| 62 | 11 | `␣first` | `␣first` | ✓ | ✓ | 9.9e-11 | 2.40e-04 | 9.099 |
| 63 | 12 | `␣` | `␣` | ✓ | ✓ | 5.5e-08 | 2.44e-04 | 1.100 |
| 64 | 13 | `3` | `3` | ✓ | ✓ | 4.2e-12 | 2.05e-04 | 10.020 |
| 65 | 14 | `␣hours` | `␣hours` | ✓ | ✓ | 2.8e-10 | 2.35e-04 | 6.362 |
| 66 | 15 | `.` | `.` | ✓ | ✓ | 3.7e-07 | 2.77e-04 | 1.347 |
| 67 | 16 | `␣It` | `␣It` | ✓ | ✓ | 2.1e-07 | 2.33e-04 | 0.118 |
| 68 | 17 | `␣travels` | `␣travels` | ✓ | ✓ | 4.9e-08 | 2.12e-04 | 1.455 |
| 69 | 18 | `␣` | `␣` | ✓ | ✓ | 1.2e-07 | 2.67e-04 | 0.569 |
| 70 | 19 | `8` | `8` | ✓ | ✓ | 2.4e-10 | 2.05e-04 | 7.365 |
| 71 | 20 | `0` | `0` | ✓ | ✓ | 4.6e-12 | 2.21e-04 | 12.683 |
| 72 | 21 | `␣km` | `␣km` | ✓ | ✓ | 2.4e-10 | 2.51e-04 | 8.381 |
| 73 | 22 | `␣in` | `␣in` | ✓ | ✓ | 2.0e-09 | 2.30e-04 | 6.824 |
| 74 | 23 | `␣the` | `␣the` | ✓ | ✓ | 4.3e-12 | 2.40e-04 | 11.899 |
| 75 | 24 | `␣next` | `␣next` | ✓ | ✓ | 2.5e-09 | 2.37e-04 | 2.889 |
| 76 | 25 | `␣` | `␣` | ✓ | ✓ | 9.4e-11 | 2.57e-04 | 9.277 |
| 77 | 26 | `2` | `2` | ✓ | ✓ | 2.5e-12 | 2.05e-04 | 11.615 |
| 78 | 27 | `␣hours` | `␣hours` | ✓ | ✓ | 5.0e-11 | 2.52e-04 | 9.671 |
| 79 | 28 | `.` | `.` | ✓ | ✓ | 4.4e-09 | 2.35e-04 | 1.651 |
| 80 | 29 | `␣In` | `␣In` | ✓ | ✓ | 3.3e-07 | 2.34e-04 | 0.277 |
| 81 | 30 | `␣total` | `␣total` | ✓ | ✓ | 2.4e-11 | 2.51e-04 | 11.294 |
| 82 | 31 | `,` | `,` | ✓ | ✓ | 1.6e-08 | 2.51e-04 | 4.190 |
| 83 | 32 | `␣it` | `␣it` | ✓ | ✓ | 1.9e-07 | 2.71e-04 | 1.318 |
| 84 | 33 | `␣travels` | `␣travels` | ✓ | ✓ | 7.6e-09 | 2.26e-04 | 0.357 |
| 85 | 34 | `␣` | `␣` | ✓ | ✓ | 7.0e-09 | 2.36e-04 | 5.091 |
| 86 | 35 | `2` | `2` | ✓ | ✓ | 2.4e-09 | 2.50e-04 | 4.878 |
| 87 | 36 | `6` | `6` | ✓ | ✓ | 8.6e-11 | 2.19e-04 | 7.959 |
| 88 | 37 | `0` | `0` | ✓ | ✓ | 1.7e-12 | 2.40e-04 | 11.291 |
| 89 | 38 | `␣km` | `␣km` | ✓ | ✓ | 1.2e-08 | 2.41e-04 | 4.596 |
| 90 | 39 | `.` | `.` | ✓ | ✓ | 3.0e-08 | 3.39e-04 | 6.267 |
| 91 | 40 | `<\|im_end\|>` | `<\|im_end\|>` | ✓ | ✓ | 4.3e-09 | 2.62e-04 | 7.070 |

## Precision across the 9 refreshes

KL is from the PyTorch P3 next-token distribution to the decrypted one. Layer-41 rel L2 is the decrypted layer-41
output against the PyTorch chain's, over the whole hidden state. A step marked as refreshing has its own error
measured before its refresh. The refresh happens after that step's eval and before the next step.

| Steps (segment) | KL min | KL median | KL max | layer-41 min | layer-41 median | layer-41 max |
| :-- | --: | --: | --: | --: | --: | --: |
| 0-9 (initial state) | 7.8e-10 | 1.9e-8 | 7.4e-8 | 1.51e-4 | 1.79e-4 | 2.30e-4 |
| 10-19 | 1.0e-9 | 3.8e-8 | 1.6e-7 | 1.39e-4 | 2.12e-4 | 2.50e-4 |
| 20-29 | 3.4e-10 | 2.0e-9 | 3.8e-8 | 1.42e-4 | 1.88e-4 | 3.86e-4 |
| 30-39 | 1.9e-10 | 9.0e-9 | 7.2e-8 | 1.70e-4 | 2.04e-4 | 2.12e-4 |
| 40-49 (template tail) | 7.1e-11 | 1.1e-8 | **1.3e-6** | 1.98e-4 | 2.53e-4 | **8.34e-4** |
| 50-59 | 3.8e-11 | 1.1e-8 | 3.7e-7 | 1.61e-4 | 2.56e-4 | 4.25e-4 |
| 60-69 | 4.2e-12 | 5.2e-8 | 3.7e-7 | 2.05e-4 | 2.40e-4 | 2.77e-4 |
| 70-79 | 2.5e-12 | 1.7e-10 | 4.4e-9 | 2.05e-4 | 2.36e-4 | 2.57e-4 |
| 80-89 | 1.7e-12 | 7.3e-9 | 3.3e-7 | 2.19e-4 | 2.41e-4 | 2.71e-4 |
| 90-91 | 4.3e-9 | 1.7e-8 | 3.0e-8 | 2.62e-4 | 3.00e-4 | 3.39e-4 |
| **all 92** | 1.7e-12 | 9.4e-9 | **1.33e-6** | 1.39e-4 | 2.24e-4 | **8.34e-4** |

Across each refresh (the last step before it, then the first step after it):

| Refresh after step | before: KL / layer-41 | after: KL / layer-41 | refresh time |
| --: | :-- | :-- | --: |
| 9 | 1.8e-8 / 1.76e-4 | 2.6e-9 / 1.85e-4 | 1.645 s |
| 19 | 1.0e-9 / 2.06e-4 | 1.8e-8 / 1.42e-4 | 1.530 s |
| 29 | 1.3e-9 / 1.97e-4 | 7.2e-8 / 1.90e-4 | 1.533 s |
| 39 | 1.1e-8 / 2.04e-4 | 4.7e-7 / 3.86e-4 | 1.529 s |
| 49 | 1.3e-6 / 8.34e-4 | 3.7e-7 / 4.25e-4 | 1.528 s |
| 59 | 1.8e-8 / 1.82e-4 | 1.3e-7 / 2.62e-4 | 1.533 s |
| 69 | 1.2e-7 / 2.67e-4 | 2.4e-10 / 2.05e-4 | 1.533 s |
| 79 | 4.4e-9 / 2.35e-4 | 3.3e-7 / 2.34e-4 | 1.524 s |
| 89 | 1.2e-8 / 2.41e-4 | 3.0e-8 / 3.39e-4 | 1.531 s |

What this shows:

- **The per-head SSM state scale holds the post-refresh precision on real hardware for 9 refreshes.** Every
  segment's median is 1.8-3.0e-4. Phase 1's 1x H100 smoke measured 2.1e-4 after one forced refresh. The 22-token
  demo, with one range per layer, rose to 1.6e-2 and KL 2.9e-5 after its first refresh. Here the worst step after a
  refresh is 4.25e-4 (step 50).
- **The fp32 floor holds for most steps, but not every one.** The plaintext stand-in (exact arithmetic) has
  layer-41 rel L2 at most 2.07e-4 over these 92 steps. On the H100s, 58 of 92 steps are above 2.07e-4 and 7 are
  above 3e-4. The generated steps' median is 2.40e-4, against 2.04e-4 for the prefill. That is a slight upward drift.
  It is not a jump at a refresh.
- **The largest error, at steps 40-51, is GPU noise on the chat-template tail, not refresh loss.** Those steps take
  the tokens `<|im_end|>\n<|im_start|>assistant\n<think></think>`. Layer 41 rose 3.86e-4 (step 40) -> 8.34e-4 (step
  49) -> 4.25e-4 (step 50) -> 3.05e-4 (step 51), and KL peaked at 1.2e-6 (step 41) and 1.3e-6 (step 49). The
  stand-in, on the same fixtures and steps, stays at 1.36-1.85e-4 and KL at most 1.0e-7. So the excess comes from
  CKKS/bootstrap noise and is not in the circuit itself. Step 49 is the last step before a refresh, and the steps
  after that refresh are lower. Which layer or site amplifies the noise on those special tokens was not measured.
  It would take a per-layer decrypt of steps 40-51 (inferred: one decode on 1 H100, ~$1.5).
- **No decision came close to flipping.** The tightest P3 margin (0.018, step 40, a prefill prediction of the
  template) and the tightest generated margin (0.118, step 67, ` It`) both decrypted to the same top-1 and the same
  top-5 order.

## Timing

| | value |
| :-- | --: |
| **mean step wall, all 92 steps (incl. refreshes)** | **6.671 s/token = 0.1499 tok/s** |
| generated steps only (40) | 6.768 s/token (0.1477 tok/s) |
| prefill steps only (52) | 6.596 s/token (0.1516 tok/s) |
| steps without a refresh (83) | 6.517 s |
| eval (42 layers, 170 bootstraps), mean / min / max | 6.367 / 6.037 / 6.678 s |
| attention advance per step (staged-constant rebuild, all blocks' `advance`), median / max | 0.049 / 0.071 s |
| attention layers' eval (4 layers), step 0 -> step 91 (6 -> 97 keys) | 0.92 -> 1.51 s |
| SSM-state refresh (630 bootstraps over 8 GPUs) x 9, mean | 1.54 s (1.645 first, 1.524-1.533 after) |
| client: head + embedding / next-input encrypt / decrypt, mean | 0.075 / 0.028 / 0.0004 s |
| initial state encryption (step 0, not in the step wall) | 4.52 s |
| **92 steps, wall (first step start to last token)** | **613.95 s** |
| setup to the first step (fixtures 71.5 s, GPU 0 keys and checks 103.8 s, 7 peers 139.5 s, blocks, JIT check, prime pass) | 190.4 s |
| drive process (setup + decode + receipt) | 830 s |

Step wall = server (eval + refresh + decrypt) + client head + next-input encryption. Eval rises from ~6.2 s to ~6.6 s
over the run because attention's cost grows with the key cache. The per-step advance went from 1.34-1.72 s
(22-token demo) to 0.049 s, which is most of the drop from 9.09 to 6.67 s/token. The rest is not attributed here
(L3's earlier level drops are among the changes). `--op-sync 0` (L2) was not A/B tested on 8 GPUs here, since one clean run was the goal.

## Run and spend

```
WS5_MODAL_APP=ws5-demo2 modal run ckks_verify/cheddar/modal_cheddar.py::multitoken --stage gpu \
  --fixtures-dir /fix/mt/demo2 --steps 0 --tag cheddar_demo2_8xh100_d8 --timeout 1200 --first-layer-s 480
```

One `gpu="H100!:8"` container (8x NVIDIA H100 80GB HBM3, driver 620.70.10, cpu 24). Its timeout of 1200 s put the
worst case at ~$11.2, under the cap. `run_mt_gpu` now runs the drive in its own process group under the suite's
`_watch`. It stops the run if no layer has finished within `--first-layer-s` (480 s), or 60 s before the container
timeout, and the logs still come back. Neither limit was hit: decode started at 190 s, and the drive exited 0 after
830 s.

`modal billing report`, app `ws5-demo2` (`ap-JOBMeOokYBX9mGpVsV475K`):

| Resource | $ |
| :-- | --: |
| H100 (8x) | 7.207 |
| CPU | 0.241 |
| Memory | 0.162 |
| **Total** | **7.61** |

## Files

- `receipt_cheddar_demo2_8xh100_d8.json.gz`: the full receipt, with each step's decrypted top-5, PyTorch P3 top-5,
  KL, layer-41 and logits rel L2, margin, and the server and client times. It also holds each step's per-layer eval
  and bootstraps, the setup, the multi-GPU split and the verifier command.
- `verifier_cheddar_demo2_8xh100_d8.log.gz`: the verifier's log, with timestamped setup phases and per-layer `[gpu]`
  lines for every step.
- `ckks_verify/cheddar/modal_cheddar.py`: `run_mt_gpu` gains the setup watchdog and the internal deadline, and
  `multitoken` gains `--first-layer-s`.
