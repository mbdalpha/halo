# Halo-native CKKS receipts on 8x H100, 2026-12-12

Every headline CKKS receipt now comes from the Halo-native checkpoint: `mbdalpha/nemotron-3-nano-4b-fhe`, branch
`halo-native`, revision `261af3bc` (weights `1a9985b6`), circuit `circuits/p3.json` (sha256 `381d9933…`, 1191
levels, no exact op, no refit). Chain: `bootparam_40_l18_stc_first_h192_d8.json`, 129.7 bits, `dnum 8`, `log Δ = 40`.
Both 8x H100 receipts ran back to back in one `gpu="H100!:8"` container.

- **Single token, 42/42 layers P3, 8x H100: 6.32 s/token warm (0.158 tok/s), 10.73 s cold, 6.49 s with the SSM-state
  refresh amortized.** The decrypted next token is ` The`, the PyTorch P3 chain's top-1. The top-5 is the same in the
  same order, KL is 2.0e-8, and layer 41's rel L2 is 1.95e-4. The chain's top-1 margin is only 0.006 logits.
  This is the first single-token 8x receipt with L3 (`--drop-early 1`) on. It is 0.58 s slower than the 028bf61e 8x
  receipt (5.74 s). The bootstraps are identical, and almost all of the extra time is in the multi-GPU shared phases (see below).
- **Demo v2, 8x H100: 92/92 encrypted steps match the PyTorch P3 chain.** Prefill matches 52/52 and generation 40/40,
  with the top-5 in the same order 92/92, across 9 live SSM-state refreshes. The decrypted answer equals the chain's and
  the HF-generate P3 student's word for word, and it is correct: "The train travels 180 km in the first 3 hours. It
  travels 80 km in the next 2 hours. In total, it travels 260 km." **6.617 s/token** on average (0.151 tok/s), with
  refreshes included. **Max KL 1.81e-6** and max layer-41 rel L2 9.03e-4, both at step 49. That is the chat-template
  tail just before a refresh, the same step that peaked in the 028bf61e run (1.33e-6). The median KL is 9.7e-9.
- **The plaintext stand-in passed first.** It ran the same 92 steps, matched 92/92 with the top-5 in order 92/92, and
  stayed in range through 10 refreshes. Its max KL is 4.8e-8, and its decrypted text equals the PyTorch P3 chain's.
- **`log Δ = 35` probe: security passes, precision was not measured, and the headline stays on `log Δ = 40`.** A 35-bit
  chain built like ours (h = 192, l18, `dnum 8`, log PQ 1555.0) estimates at **139.5 bits** on the main key. The
  encapsulation key gives **166.0 bits**. The 1x H100 A/B did not run because the $14.00 cap left $0.22 after the 8x
  container, and the A/B needs about $0.70. Its plan is committed and ready to run.

Modal spend: **$13.78** of the $14.00 cap, one container at a time. `modal app list` shows no running app.

## Single token, 42 layers, 8x H100

`verify_ckks_blocks.py --stack` on the Halo-native fixtures (`/fix/halo_native/p3-42layer`, the 26-token prompt of
every earlier single-token receipt). Verifier flags: `--cold-first 1 --drop-early 1 --ssm-head-scales 1 --primary-giants
0`, plus the defaults BootReal, batched JIT encode, peer prefetch (8 GB per peer) and `--op-sync 1`. `--online-repeats 2`:
the first pass encodes every constant (cold), and the second reuses them (warm).

| | Halo-native `261af3bc`, L3 on (this run) | 028bf61e, no L3 (`receipt_cheddar_overnight_8xh100_42l_d8.json`) |
| :-- | --: | --: |
| cold pass | 10.726 s | 9.488 s |
| **warm pass** | **6.318 s (0.158 tok/s)** | 5.741 s (first warm of 4: 5.725-5.743) |
| warm + SSM refresh / 10 tokens | 6.495 s | 5.907 s |
| SSM state refresh (630 bootstraps over 8 GPUs) | 1.771 s | 1.662 s |
| bootstraps per token, mean | 170 x 17.26 ms = 2.935 s | 170 x 17.26 ms = 2.934 s |
| GPU 0 only (bootstraps + activations, norms, attention) | 4.422 s | 4.380 s |
| GPU 0 waiting on peers' matvecs | 1.068 s | 0.776 s |
| Mamba scan (sharded) | 0.689 s | 0.461 s |
| JIT diagonal encode, device time over all ranks | 2.742 s (11.2 us/diagonal) | 2.936 s (12.0 us/diagonal) |
| prefetch hits / misses | 9,408 / 0 | 9,408 / 0 |
| layers within the 1e-4 rule | 29/42 | 25/42 |
| median / max layer rel L2 | 9.72e-5 / 2.00e-4 (layer 39) | 1.02e-4 / 2.07e-4 |
| layer 41 rel L2 | 1.95e-4 | 2.05e-4 |
| next token, top-5 (decrypted = PyTorch chain) | ` The`, ` This`, `<\|im_end\|>`, ` That`, ` ` | ` This`, ` The`, `<\|im_end\|>`, ` That`, ` ` |
| KL, PyTorch to decrypted | 2.0e-8 | 2.5e-8 |

**Why the warm token is 0.58 s slower (inferred, not isolated).** The device work did not grow: the bootstraps match
to the hundredth of a millisecond, and JIT encoding fell 7% (L3 hands the matvecs fewer limbs). The extra 0.52 s is in
the two phases GPU 0 shares with its peers. GPU 0 waits 0.29 s longer for the peers' giant-step sums, and the sharded
scan takes 0.23 s longer. The rest is spread over the other phases. These are the phases that depend on the node: the
host, the peer copies and the NVLink topology. A different 8x node ran each receipt, and Phase 1 measured L3 only on one
H100 (13.45 -> 12.94 s). So L3's effect on 8 GPUs is not established here. A same-container A/B (`--drop-early 0`
against `1`) would settle it for about $3.

Per block type, the median layer rel L2 is 9.6e-5 for Mamba (14 of 21 layers within 1e-4), 1.1e-4 for the MLP (7 of
17) and 9.0e-5 for attention (3 of 4). The new SSM states reach at most 3.0e-5, and the refreshed states at most 8.2e-5.

## Demo v2 on 8x H100

**Prompt** (the 028bf61e Demo v2 prompt, picked by the pre-registered rule below; not in the calibration set):

> A train travels at 60 km per hour for 3 hours and then at 40 km per hour for 2 hours. How far does it travel in
> total? Answer in two short sentences.

The chat prompt is 58 tokens. The client encrypts the state of the 5 public chat-template tokens
(`<|im_start|>system\n<|im_end|>\n`). The other 53 go through the 42-layer circuit encrypted. Steps 0-51 are
teacher-forced prefill, and step 52 takes `</think>` and emits the first answer token. Steps 52-91 generate. The client
decrypts only layer 41's output, then applies the circuit's polynomial final norm and `lm_head` in float64.

| Source | Text |
| :-- | :-- |
| **Decrypted (8x H100, CKKS)** | The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours. In total, it travels 260 km.`<\|im_end\|>` |
| PyTorch P3 chain (same circuit, fp32, step by step) | same 40 tokens |
| P3 circuit student (HF generate) | same 40 tokens |
| Stock ops, same weights (HF generate, cut at 40 tokens) | The train travels 180 km at 60 km/h for 3 hours. It then travels 80 km at 40 km/h for 2 hours. In total, |

The Halo-native P3 answer is the same 40 tokens as 028bf61e's.

| Match | Count |
| :-- | --: |
| prefill top-1 (`prefill_match`) | **52/52** |
| generated top-1 (`gen_match`) | **40/40** |
| total top-1 (`total_match`) | **92/92** |
| top-5 in the same order | **92/92** |
| smallest PyTorch top-1 margin | 0.104 (step 40, prefill, ` kilometers`) |

### Precision across the 9 refreshes

KL is from the PyTorch P3 next-token distribution to the decrypted one. Layer-41 rel L2 compares the decrypted output
with the chain's over the whole hidden state.

| Steps | KL min | KL median | KL max | layer-41 min | layer-41 median | layer-41 max |
| :-- | --: | --: | --: | --: | --: | --: |
| 0-9 (initial state) | 6.6e-10 | 2.6e-8 | 1.9e-7 | 1.49e-4 | 1.82e-4 | 2.24e-4 |
| 10-19 | 5.3e-10 | 1.8e-8 | 7.5e-8 | 1.35e-4 | 2.01e-4 | 2.41e-4 |
| 20-29 | 2.0e-10 | 6.5e-9 | 3.4e-8 | 1.33e-4 | 1.99e-4 | 4.20e-4 |
| 30-39 | 1.2e-9 | 1.3e-8 | 1.3e-7 | 1.84e-4 | 2.08e-4 | 2.19e-4 |
| 40-49 (template tail) | 3.5e-10 | 7.8e-8 | **1.8e-6** | 2.20e-4 | 2.69e-4 | **9.03e-4** |
| 50-59 | 7.1e-11 | 2.4e-8 | 1.6e-7 | 1.74e-4 | 2.25e-4 | 3.99e-4 |
| 60-69 | 1.8e-11 | 6.0e-8 | 3.9e-7 | 2.08e-4 | 2.33e-4 | 2.64e-4 |
| 70-79 | 1.1e-12 | 9.2e-11 | 3.9e-9 | 1.91e-4 | 2.20e-4 | 2.58e-4 |
| 80-89 | 1.1e-11 | 1.3e-10 | 2.2e-7 | 1.87e-4 | 2.27e-4 | 2.54e-4 |
| 90-91 | 3.1e-9 | 4.7e-9 | 6.4e-9 | 2.95e-4 | 3.02e-4 | 3.09e-4 |
| **all 92** | 1.1e-12 | 9.7e-9 | **1.81e-6** | 1.33e-4 | 2.17e-4 | **9.03e-4** |

Across each refresh (the last step before it, then the first step after it):

| Refresh after step | before: KL / layer-41 | after: KL / layer-41 | refresh |
| --: | :-- | :-- | --: |
| 9 | 9.9e-9 / 1.75e-4 | 5.6e-9 / 1.91e-4 | 1.683 s |
| 19 | 1.6e-9 / 2.03e-4 | 1.2e-8 / 1.33e-4 | 1.541 s |
| 29 | 2.0e-9 / 2.18e-4 | 2.5e-8 / 1.99e-4 | 1.538 s |
| 39 | 1.3e-8 / 2.08e-4 | 1.3e-6 / 5.44e-4 | 1.518 s |
| 49 | 1.8e-6 / 9.03e-4 | 1.6e-7 / 3.99e-4 | 1.533 s |
| 59 | 3.9e-9 / 1.86e-4 | 2.9e-7 / 2.64e-4 | 1.538 s |
| 69 | 5.8e-8 / 2.30e-4 | 1.2e-10 / 1.91e-4 | 1.536 s |
| 79 | 3.1e-10 / 2.07e-4 | 2.2e-7 / 2.20e-4 | 1.516 s |
| 89 | 7.4e-11 / 2.52e-4 | 3.1e-9 / 2.95e-4 | 1.510 s |

The 028bf61e run showed the same pattern. Every segment median stays at 1.8-2.7e-4. The largest errors sit at
steps 40-51, which take the tokens `<|im_end|>\n<|im_start|>assistant\n<think></think>`. Layer 41 reaches 5.44e-4 at step
40 and 9.03e-4 at step 49, then falls to 3.99e-4 and 3.25e-4 at steps 50-51. On the same steps the stand-in stays at
KL 4.8e-8 or below and layer 41 at 2.10e-4 or below, so the excess is CKKS/bootstrap noise, not the circuit. Step 49 comes
before a refresh, not after one. No decision came near flipping: the tightest margin (0.104, step 40) decrypted to the
same top-1 and the same top-5 order. Which layer amplifies the noise on these tokens is still unmeasured, as it was for
028bf61e.

### Timing

| | value |
| :-- | --: |
| **mean step wall, all 92 steps (incl. refreshes)** | **6.617 s/token = 0.1511 tok/s** (028bf61e: 6.671) |
| generated steps only (40) / prefill only (52) | 6.690 / 6.562 s |
| steps without a refresh (83) | 6.457 s |
| eval (42 layers, 170 bootstraps), mean / min / max | 6.344 / 5.732 / 6.939 s |
| SSM-state refresh x 9 (630 bootstraps over 8 GPUs), mean | 1.546 s (1.683 first) |
| client: head + embedding / next-input encrypt / decrypt, mean | 0.038 / 0.033 / 0.0003 s |
| initial state encryption (step 0, not in the step wall) | 5.60 s |
| **92 steps, wall** | **609.0 s** |
| setup to the first step (fixtures 20.6 s, GPU 0 ready 58.2 s, peers 99.7 s, prime pass done 159.6 s) | 159.6 s |
| drive process (setup + decode + receipt) | 795 s |

## Step 1: fixtures, calibration bounds, stand-in

One 16-core CPU container (2,535 s) did the whole export in order. It ran no GPU: `export_ckks_blocks` and the
multitoken chain are fp32 PyTorch on the CPU, so a 1x H100 would have sat idle.

1. `multitoken.py fetch` copied `circuits/p3.json` from the private repo at `261af3bc` and checked its sha256
   (`381d9933…`).
2. `verify_ckks_blocks.py --export-only` wrote the 42-layer single-token fixtures to
   `/fix/halo_native/p3-42layer/fixtures_halo-p3-42layer` in 138 s (`exports/export_halo-p3-42layer.json`).
3. `multitoken.py calibrate` ran the PyTorch chain on the 12 calibration prompts (`ckks_verify/calib_prompts.json`,
   sha256 `bad11909…`). Those are the train-split rows of GSM8K, ARC-Challenge and UltraChat. Each starts from the
   public prefix, teacher-forces the prompt (72 tokens at most) and then greedy-decodes up to 48 tokens: 992 steps in
   1,670 s. Every refresh site's largest value, per Mamba head and per gated group, went to
   **`calib_bounds_halo_p3_public5.json`** (`/fix/halo_native/calib/calib_bounds.json`). Nothing of the test prompt
   sets a range.
4. `probe` and `select` used a rule fixed before the run. Take the 028bf61e Demo v2 prompt if its P3 greedy answer
   ends with `<|im_end|>` within 20-40 tokens and contains 260. Otherwise take the first of three backups that meets
   the same rule. The train prompt met it (40 tokens). The three backups also met it at 21-23 tokens, but they were
   not needed.
5. `multitoken.py export --public-prefix 5 --bounds … --bounds-margin 1.5 --steps 40` wrote `/fix/halo_native/demo2`
   in 373 s. The largest ratio of a test value to its calibration maximum is 2.10, on layer 4, where 028bf61e had 2.19.
   The 1.5 margin and the power-of-two ranges absorb it (`demo2_trajectory_halo.json`).

**Stand-in** (`receipt_plaintext_halo_demo2.json.gz`). This is ws5_gpu_verify built against the exact-arithmetic
plaintext backend. It tracks levels, and any bootstrap input outside [-1, 1] aborts the run. It exited 0, so there was
no range overflow.

| Steps | top-1 | top-5 order | KL max | layer-41 rel L2 max |
| :-- | --: | --: | --: | --: |
| 0-51, encrypted prefill | 52/52 | 52/52 | 4.8e-8 | 2.10e-4 |
| 52-91, generated | 40/40 | 40/40 | 4.8e-8 | 2.10e-4 |

It refreshed the SSM state 10 times (after steps 8, 17, …, 89; the stand-in counts the state's levels one lower than
Cheddar). Step 0 is bit-identical to the single-token stack path on the same fixtures (max abs 0.0,
`standin_halo_demo2_single_token_check.json`). The decrypted text equals the PyTorch P3 chain's and the HF P3 student's.
It took 39.1 s per step on 32 cores, about the same as Phase 1's 41 s on 16 (measured). The stand-in does not scale
past 16 threads: the extra 16 cores cost about $0.80 and bought nothing, so the `--cpus` option this
run used was removed afterwards.

## Step 2: the `log Δ = 35` probe

**What Cheddar ships.** `bootparam_35.json` and `bootparam_35_stc_first.json` both use a dense secret (h = 32768),
log PQ 1771, 16 usable levels. The dense secret costs 13x per-operation noise and already failed parity at
`log Δ = 40` (`CHEDDAR_H100.md`). So neither stock set is a fair test.

**The comparable chain.** `ckks_verify/cheddar/params/bootparam_35_l18_stc_first_h192_d8.json` comes from Cheddar's
`tools/generate_parameters.py --log-scale 35 --normal-level 18 --method continuous --log-message-ratio 10
--max-rounding-int 15 --dense-hamming-weight 192 --dnum 8`, with `stc_first` added. At `--log-scale 40` the same command
reproduces `bootparam_40_l18_stc_first_h192_d8.json` exactly. It keeps the level structure (output level 15), with 42
main primes, 5 terminal and 6 auxiliary, log Q 1369.0 and log P 186.0. The top normal level holds 23 RNS limbs against
26 at `log Δ = 40`.

Lattice estimator `67e4e7d7`, MATZOV cost model, targeted attacks (`log35_probe_summary.json`):

| Key | log modulus | uSVP | BDD | primal hybrid | dual | dual hybrid | MITM hybrids | **estimate** |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| main, `log Δ = 35` | PQ 1555.0 | 144.3 | 144.3 | 139.5 | 145.3 | 145.0 | not run | **139.5** |
| main, `log Δ = 40` (headline) | PQ 1680.4 | 133.2 | 133.0 | 129.7 | 134.1 | 134.0 | not run | **129.7** |
| encapsulation (h = 32), both chains | Q'P' 112.0 | inf | inf | 201.2 | inf | inf | 174.2 / 166.0 | **166.0** |

The encapsulation key's short base is the level-0 terminal primes plus two auxiliary primes. The two chains share
those primes, so the instance is the same.

**Precision and speed: not measured.** Both keys clear 128 bits. The plan was one 1x H100 container running the
single-token 42-layer pass at `log Δ = 40` and then at 35. It would report bootstrap ms, s/token, layer-41 rel L2,
top-1/top-5 and KL. That plan is `halo_native_plans/probe_1xh100.json`, which needs about $0.70 (two 1x passes of
about 240 s each). Once the 8x container's $10.44 was billed, $0.22 was left under the cap, so it did not run. I ran
the 8x headline first on purpose. Running the probe first would have left about 20 s of 8x time as margin for a
container expected to take about 1,050 s, and it billed 1,128 s.

**Verdict: keep `log Δ = 40`.** The adoption rule needs `>= 128` bits AND KL < 1e-6 with the exact top-5 through all 42
layers. Only the first half is measured. Expectation (inferred, not measured): a 2^-35 scale carries about 32x the
per-rescale noise of 2^-40. The `log Δ = 40` run's CKKS noise already sits near the fp32 floor: 13 of 42 layers miss
the 1e-4 rule, and Demo v2 peaks at KL 1.8e-6. So `log Δ = 35` would likely fail the KL < 1e-6 gate. In its favor, it has 3 fewer
limbs at the top level and 10 more bits of security margin. Run the A/B to measure it:

```
WS5_MODAL_APP=ws5-halo-ckks modal run ckks_verify/cheddar/modal_cheddar.py::suite \
  --plan results/ckks/halo_native_plans/probe_1xh100.json --params bootparam_40_l18_stc_first_h192_d8.json \
  --gpus 1 --timeout 780
python3 ckks_verify/cheddar/halo_summary.py   # fills log35_probe_summary.json's A/B and gate
```

## Run and spend

`modal billing report --for today --show-resources`, app `ws5-halo-ckks`, one container at a time:

| Container | Wall | $ |
| :-- | --: | --: |
| Step 1: fetch + single-token export + calibration + probe + Demo v2 export (CPU 16, 64 GB) | 2,535 s | 0.896 |
| Step 1: stand-in Demo v2 decode, 92 steps (CPU 32, 64 GB) | 3,914 s | 2.205 |
| Step 2: security, main key (CPU 8) | ~10 min | 0.129 |
| Step 2: security, encapsulation key (CPU 8) | ~9 min | 0.101 |
| Step 3: 8x H100! single token + Demo v2 (24 CPU, 96 GB; H100 $9.896) | 1,041 s | 10.444 |
| **Total** | | **13.775** |

The 8x node started with no queue. Its single-token step took 240 s. The prime pass ended 183 s in (fixtures loaded at 42 s, GPU 0
ready at 79 s, peers at 121 s, prime pass 23 s). The demo step took 795 s.

## Files

- `receipt_cheddar_halo_8xh100_42l_d8.json.gz`, `verifier_cheddar_halo_8xh100_42l_d8.log.gz`: the single-token receipt
  (per-layer errors, phases, bootstraps, next token, cold and warm passes) and its verifier log.
- `receipt_cheddar_halo_demo2_8xh100_d8.json.gz`, `verifier_cheddar_halo_demo2_8xh100_d8.log.gz`: Demo v2, with every
  step's decrypted and PyTorch top-5, KL, layer-41 and logits rel L2, margin and times.
- `receipt_plaintext_halo_demo2.json.gz`, `standin_halo_demo2_single_token_check.json`: the stand-in.
- `calib_bounds_halo_p3_public5.json`, `demo2_trajectory_halo.json`, `exports/export_halo-p3-42layer.json`: Step 1.
- `security_estimate_bootparam_35_l18_stc_first_h192_d8{,_encapsulation}_targeted.json`, `log35_probe_summary.json`.
- `halo_native_ckks_summary.json`: the compact summary, from `ckks_verify/cheddar/halo_summary.py` (stdlib; reads the
  receipts above).
- `halo_native_plans/`: the three plans that ran or are ready (`step1_export_cpu.json`, `step3_8xh100.json`,
  `probe_1xh100.json`).

Code: `multitoken.py` takes `--model`/`--revision` on probe, export and calibrate, and gains `fetch`.
`modal_cheddar.py` forwards `HF_TOKEN` to its CPU stages when the launching shell has it, so a revision missing from
the hf-cache volume can download. Its plans take `{"script": …}` steps (e.g. `verify_ckks_blocks.py --export-only`).

Reproduce, from `competition/fhe_nemotron` with `HF_TOKEN` set:

```
WS5_MODAL_APP=ws5-halo-ckks modal run ckks_verify/cheddar/modal_cheddar.py::multitoken --stage plan \
  --args results/ckks/halo_native_plans/step1_export_cpu.json
WS5_MODAL_APP=ws5-halo-ckks modal run ckks_verify/cheddar/modal_cheddar.py::multitoken --stage plaintext \
  --fixtures-dir /fix/halo_native/demo2 --steps 0
WS5_MODAL_APP=ws5-halo-ckks modal run ckks_verify/cheddar/security_estimate.py \
  --params bootparam_35_l18_stc_first_h192_d8.json --mode targeted [--key encapsulation]
WS5_MODAL_APP=ws5-halo-ckks modal run ckks_verify/cheddar/modal_cheddar.py::suite \
  --plan results/ckks/halo_native_plans/step3_8xh100.json --params bootparam_40_l18_stc_first_h192_d8.json \
  --gpus 8 --timeout 1620
```
