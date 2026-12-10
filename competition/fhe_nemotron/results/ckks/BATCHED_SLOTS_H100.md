# Batched slot layouts on one H100 (Cheddar, h=192, hoisted), 2026-12-10

Lever #4 packs B users into each block's ciphertexts. All B = 1, 2, 4 and 8 runs were measured on one H100 under
Cheddar, on 8 distinct user prompts. Every user's lane passed the verifier's parity rule at every B, and no value
leaked between users.

The throughput gain is small. With every diagonal pre-encoded, the best case is **B = 2: 11.77 s/token amortized,
0.0849 tok/s aggregate**. That is 1.12x the same container's B = 1 (13.21 s/token) and 1.10x the earlier P3 per-layer
sum (13.01). B = 4 and B = 8 do worse than B = 2. When every diagonal is encoded just in time, as in the measured
42-layer run, batching shares the encodes across users, and **B = 8 reaches 13.34 s/token, 1.52x the same container's
B = 1** (20.26). Scaling the measured 42-layer run (23.17 s/token) by that ratio gives a **projected 15.26 s/token**.
That is a projection, not a measured batched 42-layer run.

The reason is the layout. Mamba-2 and attention fill all 32,768 slots for one user, so a batch shares only their norm
and diagonal encodes, and runs each user's core on its own. They are 74% of a B = 1 token in the pre-encoded sum, and
their per-user cost stays flat with B. Only the MLP packs users into one ciphertext.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, P3 circuit
(`results/final/p3/p3-fhe-circuit-config.json`). Chain: `bootparam_40_l18_stc_first_h192.json`. Library: Cheddar
`ddca3f3c` (v1.1.0), hoisted baby steps and fused giant steps, as in `CHEDDAR_H100.md`. Summary:
`batched_summary_h100.json`. Receipts: `receipt_cheddar_batched_b{1,2,4,8}.json` (pre-encoded) and
`receipt_cheddar_batched_b{1,2,4,8}_jit.json` (just in time). Spend: $1.16. The code ran from the uncommitted tree on
`f5365e76`, so the receipts record `dirty: true`. That tree is the commit that adds this file.

## Users and layout

Each user is one prompt, cut to its first 26 tokens so every attention row has the same context. User 0's prompt is
the one every earlier receipt used (`export_ckks_blocks.DEFAULT_PROMPT`, 26 tokens). Users 1 to 7 are unrelated texts:
encryption, a poem, calculus, a business report, a translation, Mamba, and a safety question
(`ckks_verify/batched_modal.py`, `PROMPTS`). For each user, layers 0 (Mamba-2), 1 (MLP) and 12 (P3 staged decode
attention) were exported. Each fixture holds that user's own input, carried state (conv and SSM state, key/value
cache) and PyTorch student reference. A batch of B runs the first B users.

User u's virtual slot v sits at physical slot `v * B + u`.

- **MLP.** It runs on the batch's 32,768 / B virtual slots. Every rotation steps B physical slots, so no product pairs
  two users. At B = 4 and B = 8 the intermediate vector no longer fits the virtual slots. It splits into 2 and 4
  ciphertexts, and down_proj sums their products before its giant-step rotations.
- **Mamba-2 and attention.** The norm runs on the batch. Each user's normalized input is then masked out and
  unpacked to the physical B = 1 layout. in_proj (qkv_proj) reads it with stride B. The user's B = 1 core follows: the
  conv, scan and SSM state update for Mamba, and the decode row against the user's own cache for attention. out_proj
  (o_proj) writes the result to the user's lane. The diagonals of both matrices are encoded once per batch for all
  users.
- **Refresh bounds** are the largest over the batch's users at each site, since the batch shares one circuit.

## Latency

These are arithmetic sums of measured per-layer batch latencies: 21 Mamba-2 (layer 0) + 17 MLP (layer 1) + 4 P3
attention (layer 12). s/token = s per batch / B. Each per-layer value is the last of 3 online repeats
(`online_repeats_s_per_batch`). The repeats agree within 6%, except the pre-encoded B = 1 MLP (0.185, 0.180,
0.202 s). With that layer's median, B = 1 would sum to 12.92 s/token and B = 2's gain would be 1.10x, not 1.12x. "With refresh" adds every user's Mamba state refresh. One event
refreshes B x 30 state ciphertexts per Mamba layer, it serves 10 tokens, and its cost is spread over them. All 8 rows
ran in one container in this order: pre-encoded B = 1, 2, 4, 8, then just in time B = 1, 2, 4, 8.

**Pre-encoded diagonals** (setup encodes what fits in about 26 GiB, as for the B = 1 block receipts):

| B | s/batch | s/token (amortized) | aggregate tok/s | s/token with refresh | tok/s with refresh | vs same-run B = 1 (with refresh) | vs P2 12.70 | vs P3 13.01 |
| --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | 13.21 | 13.21 | 0.0757 | 14.47 | 0.0691 | 1.00x (1.00x) | 0.96x | 0.99x |
| **2** | 23.55 | **11.77** | **0.0849** | **13.04** | **0.0767** | **1.12x (1.11x)** | 1.08x | 1.10x |
| 4 | 48.65 | 12.16 | 0.0822 | 13.42 | 0.0745 | 1.09x (1.08x) | 1.04x | 1.07x |
| 8 | 102.66 | 12.83 | 0.0779 | 14.10 | 0.0709 | 1.03x (1.03x) | 0.99x | 1.01x |

**Just-in-time encoding** (`--cache-gb 0`, every diagonal encoded online, as in the measured 42-layer run):

| B | s/batch | s/token (amortized) | aggregate tok/s | s/token with refresh | tok/s with refresh | vs same-run B = 1 (with refresh) | Projected 42-layer run, s/token (with refresh) |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | 20.26 | 20.26 | 0.0494 | 21.52 | 0.0465 | 1.00x (1.00x) | 23.17 (24.44), measured |
| 2 | 34.06 | 17.03 | 0.0587 | 18.29 | 0.0547 | 1.19x (1.18x) | 19.48 (20.77) |
| 4 | 58.12 | 14.53 | 0.0688 | 15.80 | 0.0633 | 1.39x (1.36x) | 16.62 (17.94) |
| **8** | 106.71 | **13.34** | **0.0750** | **14.61** | **0.0685** | **1.52x (1.47x)** | **15.26 (16.59)** |

The projection multiplies the measured B = 1 P3 42-layer run (`receipt_cheddar-hoisted-p3-gpu.json`) by each B's
just-in-time sum over B = 1's. It assumes the stack's extra cost over the per-layer sum (input refreshes, chaining)
scales like the sum. That was not measured.

The B = 1 reference here is the P3 circuit. The P2 per-layer sum (12.70) differs only in its attention circuit, which
a batch does not run (`Attention` refuses a batch outside staged decode). It is listed for comparison only.

### Per layer, s per batch (s per user)

| B | Mamba-2, pre | MLP, pre | Attention, pre | Mamba-2, JIT | MLP, JIT | Attention, JIT |
| --: | --: | --: | --: | --: | --: | --: |
| 1 | 0.401 (0.401) | 0.202 (0.202) | 0.335 (0.335) | 0.556 (0.556) | 0.368 (0.368) | 0.580 (0.580) |
| 2 | 0.873 (0.437) | 0.151 (0.076) | 0.661 (0.331) | 1.125 (0.562) | 0.399 (0.200) | 0.912 (0.456) |
| 4 | 1.681 (0.420) | 0.484 (0.121) | 1.281 (0.320) | 1.874 (0.468) | 0.757 (0.189) | 1.476 (0.369) |
| 8 | 3.449 (0.431) | 1.198 (0.150) | 2.469 (0.309) | 3.406 (0.426) | 1.451 (0.181) | 2.631 (0.329) |

The B = 1 rows reproduce the earlier receipts: Mamba 0.403, MLP 0.187 and attention 0.342 s in `CHEDDAR_H100.md`.

## What limits the gain

The phase timers in the receipts give the answer, all measured:

- **Mamba-2's core is per user.** The activations, scan and out_proj go from 149 / 122 / 81 ms at B = 1 to
  1,464 / 1,006 / 627 ms at B = 8 (pre-encoded), about 8x. Bootstraps go from 4 to 32 and rotations from 603 to 4,714.
  The shared part, the norm and in_proj, costs 49 ms at B = 1 and 44 ms per user at B = 8. With diagonals
  pre-encoded there is no encode left to share, so Mamba's per-user time stays at 0.40-0.44 s.
- **Attention's decode row is per user.** The squaring stages take 183 ms at B = 1 and 1,450 ms at B = 8, and
  bootstraps go from 7 to 56. Per user, attention falls only from 0.335 to 0.309 s.
- **The MLP packs, but only B = 2 fits in memory.** At B = 2 one ciphertext holds both users, with 8,192 diagonals
  against 6,144 for one user, all pre-encoded. That gives 0.076 s per user, 2.7x. At B = 4 and B = 8 the split
  intermediate vector needs 16,384 and 32,768 diagonals. The pre-encode budget runs out, so 7,040 and 23,232 are encoded
  online (224 and 717 ms), and the MLP gives back most of its gain.
- **Part of the MLP's B = 2 gain comes from host-side work, not packing.** B = 1's single ReLU^2 series takes 138 ms
  (116 ms just in time). At every B >= 2 the same series takes 62 to 72 ms per ciphertext. The likely cause is `Ops::cheb_split` rebuilding per-slot coefficient vectors at the full 32,768 slots for
  B = 1, and at 32,768 / B for a batch (the host-side lever in `CHEDDAR_H100.md`). That is inferred, not profiled. With
  that work removed from B = 1, the MLP's B = 2 gain would be about 1.8x, not 2.7x.
- **Just in time, batching shares the encodes.** At B = 1, encodes are 162 / 189 / 248 ms of Mamba / MLP / attention.
  At B = 8 Mamba and attention each encode 5,120 diagonals once for all 8 users, and the batch gets close to its
  pre-encoded speed (Mamba 3.406 against 3.449 s). Most of the 1.52x comes from this.

The SSM state refresh scales with B. One event takes 0.60 s for 30 ciphertexts at B = 1 and 4.83 s for 240 at B = 8,
the same 20 ms per ciphertext. It serves 10 tokens at every B, since the gated refresh keeps 9 levels.

A larger gain needs Mamba-2 and attention layouts that take 32,768 / B slots per user: a channel layout and SSM state
ciphertexts at 1/B width, and a key/value cache grouped to fit. The B = 1 circuits do not have those.

## Parity

The rule is the verifier's: a lane passes when its output (and, for Mamba, its new and refreshed SSM state) has max abs
error or rel L2 below 1e-4. Each lane is compared with that user's own PyTorch student output (alpha = 1, fp32) on its
own prompt.

| | Pre-encoded | Just in time |
| :-- | :-- | :-- |
| Lanes passing (outputs, all blocks, B = 1+2+4+8) | 45 of 45 | 45 of 45 |
| Worst lane, Mamba-2 output, max abs (rel L2) | 1.69e-5 (1.07e-4) | 2.32e-5 (1.10e-4) |
| Worst lane, MLP output | 7.48e-6 (8.49e-5) | 7.69e-6 (8.48e-5) |
| Worst lane, attention output | 1.98e-4 (2.55e-5) | 2.16e-4 (2.94e-5) |
| Worst lane, new SSM state | 1.55e-3 (3.54e-6) | 1.55e-3 (3.67e-6) |
| Worst lane, refreshed SSM state | 1.63e-3 (1.82e-5) | 1.67e-3 (1.83e-5) |

The worst max abs and the worst rel L2 can come from different lanes. **75 of the 90 lane outputs have both errors
below 1e-4.** The other 15 pass on one of them:

- **Attention max abs, 1.01e-4 to 2.16e-4, with rel L2 at most 2.9e-5.** The outputs reach |x| = 6 to 12. The B = 1
  lane itself gave 1.17e-4 pre-encoded and 6.6e-5 just in time. `CHEDDAR_H100.md` measured 6.6e-5 to 1.03e-4 for this
  block at B = 1 and traced it to Cheddar's rotation noise. Across all lanes it ranges from 2.7e-5 to 2.2e-4. The 5
  worst values are at B = 4 and B = 8, so a small rise with B is possible, though one run per B cannot settle it.
- **Mamba rel L2, 1.00e-4 to 1.10e-4, with max abs at most 2.3e-5.** These are users 2 and 3 at B = 4 and B = 8. Both
  modes give the same values, so the cause is those users' prompts, not batch size. User 0's Mamba rel L2 is 6.6e-5 to
  7.2e-5 at B = 1 and 7.4e-5 to 8.3e-5 at B = 8. That small rise may come from the shared, larger refresh bounds
  (inferred).
- **SSM state max abs, about 1.5e-3 to 1.7e-3, with rel L2 at most 1.8e-5.** B = 1 has the same max abs (1.54e-3 new,
  1.63e-3 refreshed), so batching did not cause it.

Each user's MLP error varies by under 10% across B: user 0 has 5.6e-6 to 6.1e-6, user 1 7.0e-6 to 7.7e-6.

**Isolation.** A value leaked between users would show up at the scale of the outputs, 0.3 to 12, against errors of
1e-5. Each lane's error follows that user's own reference, at every B.

### Plaintext check, before the GPU

`batched_modal.py::plaintext` builds the verifier against the exact-arithmetic stand-in (`gpu/plaintext`) and runs
the same batches on one Modal CPU container. All 45 lanes passed. The worst output errors (max abs, rel L2) were
Mamba 1.78e-6 and 1.14e-5, MLP 7.40e-6 and 8.41e-5, and attention 6.11e-6 and 1.02e-6. They are the circuit's own
polynomial approximation errors, and a given user's lane gives the same error at every B. That run's receipts are not committed.

## Memory

On the 79.2 GiB H100, 40.4 GiB were in use after key generation. With just-in-time encoding, 41.0 to 41.5 GiB were in
use after the online passes at every B. The B users' ciphertexts, including B x 30 Mamba state ciphertexts and B
key/value caches, add under 0.5 GiB at B = 8. Pre-encoded runs fill most of the remaining memory with diagonals, up to
26 GiB, leaving 12 GiB in reserve before the online pass. The B = 8 MLP ended with 0.3 GiB free (77.8 to 78.9 GiB in
use at B = 4 and 8). Weights on the device are 0.07 to 0.15 GiB per block in bf16, and 0.30 / 0.59 GiB for the
chunked B = 4 / 8 MLP, which uploads the raw weights once per chunk. Cheddar's pool does not report a peak.

## What changed

- `gpu/ws5_gpu_verify.cpp`: `--lanes B --lane-fixtures ...` runs a batch. `Ops` gains lanes, physical rotations,
  `expand`, `lane_mask` and `unpack`. `Diagonals` gains a stride and `interleave`, and the new `strided_input`,
  `repeated_output` and `pack_users` build the batched matvecs. `Ops::matvec_users` encodes a matrix's diagonals once
  for all users, and `Ops::matvec_sum` handles the chunked MLP. `harmonize_batch` checks that a batch's fixtures share
  weights and config, and takes the largest refresh bounds. Mamba and attention keep per-user state.
- `gpu/ws5_jit.hpp`, `gpu/ws5_jit.cu`, `cheddar/session/ws5_jit.cu`, `gpu/plaintext/ws5_jit.cpp`: diagonals with a
  stride, and `Jit::giant_steps`. On Cheddar it encodes a giant step's diagonals once for several users' baby steps.
- `export_ckks_blocks.py`, `verify_ckks_blocks.py`: `--prompt-tokens`. The fixture records its prompt.
- `ckks_verify/batched_verify.py` (new) runs a batch and checks every lane. `ckks_verify/batched_modal.py` (new) does
  the per-user fixture export and the plaintext check on Modal CPU. `ckks_verify/batched_summary.py` (new) writes
  `batched_summary_h100.json`. `cheddar/modal_cheddar.py::batched` runs the GPU receipts.

Reproduce:

```
modal run competition/fhe_nemotron/ckks_verify/batched_modal.py::export
modal run competition/fhe_nemotron/ckks_verify/batched_modal.py::plaintext --lanes 1,2,4,8
modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::batched --lanes 1,2,4,8 --modes pre,jit
python competition/fhe_nemotron/ckks_verify/batched_summary.py
```

## Runs and spend

There was strictly one H100 container, from one `.remote()` call. Nothing fanned out.

| Run | Container | Cost (Modal billing) |
| :-- | --: | --: |
| Per-user fixture export, 8 users, one CPU container each in sequence | 48 + 7 x 16-21 s | |
| Plaintext check, one run stopped when its client exited, then one complete run | 175 s (complete run) | |
| All `ws5-batch` CPU apps above | | $0.09 |
| H100: B = 1, 2, 4, 8, pre-encoded then just in time (`ws5-cheddar` app `ap-lCA10uurxsI1vx8J0hpAgX`) | 710 s | $1.07 |
| **Total** | | **$1.16** |

`modal app list` showed no running app after the runs.
