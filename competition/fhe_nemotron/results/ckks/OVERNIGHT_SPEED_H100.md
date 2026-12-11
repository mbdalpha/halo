# Overnight: the 42-layer P3 token on 1 and 8 H100s, 2026-12-11

The parameter set every Cheddar receipt used, N 2^16 with log PQ 1742.3 and a weight-192 secret, comes out at
**125.5 bits** in the lattice estimator's default model. That is below the 128 bits the receipts claimed. Regenerating
the same chain with 8 key-switching digits instead of 6 (two fewer auxiliary primes, log PQ 1680.4, same levels) puts
it at **129.7 bits** and costs 5% on one H100. The headline numbers are on that set:

- **8 H100s: 5.73 s per token** (0.175 tok/s; four warm passes 5.725-5.743 s), **5.89 s** with the SSM state
  refresh, **22.6x faster than Day-1** (129.3 s). Turbo took 6.99 s.
- **1 H100: 13.42 s per token** (14.57 s with refresh), **9.6x faster than Day-1**. Turbo took 18.57 s.
- **8 H100s, 8 users per ciphertext, complete for the first time: 15.25 s per batch, 1.906 s per token amortized
  (0.525 tok/s aggregate)**, 2.053 s (0.487 tok/s) with the refresh. Every user decrypts its own PyTorch chain's next
  token with the top 5 in order.

On the old 125.5-bit set, comparable with every earlier receipt: 8 H100s 5.60 s, 1 H100 12.85 s, the batch 1.776 s per
token (0.563 tok/s).

Every B = 1 receipt below decrypts ` This` (the PyTorch chain's top 1) with the top 5 in order and KL below 3.1e-8, on
the locked weights, with no exact op and no refit.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, P3 circuit (sha256
`3d3fbc63…`). Chains: `bootparam_40_l18_stc_first_h192_d8.json` (new, 129.7 bits) and
`bootparam_40_l18_stc_first_h192.json` (old, 125.5 bits). Library: Cheddar `ddca3f3c` with
`cheddar/patches/multi_device.patch` and the new `cheddar/patches/overnight.patch`. Fixtures: the 42-layer P3
fixtures of every earlier receipt (`/fix/final-p3-42layer-gpu`) and, for the batch, the 8 users' stacks
(`/fix/b42-u{0..7}`). Summary: `overnight_summary_h100.json` (`ckks_verify/cheddar/overnight_summary.py`). Code:
branch `fhe/ws5-overnight`.

## Progression

Real 42-layer P3 runs, one token, never decrypted between layers, every weight diagonal encoded just in time.
"Online" is a warm token; "with refresh" adds the 21 Mamba layers' state refresh amortized over the 10 tokens one
refresh serves.

| Run | GPUs | s/token | tok/s | with refresh | vs Day-1 |
| :-- | --: | --: | --: | --: | --: |
| Day-1 (HEonGPU) | 1 | 129.3 | 0.0077 | | 1.0x |
| Lever #2, Cheddar hoisted (`d2159e6c`) | 1 | 23.17 | 0.043 | 24.44 | 5.6x |
| Lever #1, multi-GPU (`54263212`) | 1 | 21.98 | 0.046 | 23.24 | 5.9x |
| Lever #1 | 8 | 13.76 | 0.073 | 13.95 | 9.4x |
| Turbo (`f9e90e76`) | 1 | 18.57 | 0.054 | 19.83 | 7.0x |
| Turbo | 8 | 6.99 | 0.143 | 7.18 | 18.5x |
| Turbo's paths, this container | 1 | 18.25 | 0.055 | 19.52 | 7.1x |
| **Overnight** | **1** | **12.85** | **0.078** | **13.87** | **10.1x** |
| Overnight, no prefetch | 2 | 8.64 | 0.116 | 9.16 | 15.0x |
| Turbo's paths, this container | 8 | 7.23 | 0.138 | 7.42 | 17.9x |
| Overnight, no prefetch | 8 | 5.95 | 0.168 | 6.10 | 21.7x |
| Overnight | 8 | 5.60 | 0.179 | 5.75 | 23.1x |
| **Overnight, 129.7-bit chain** (dnum 8) | **1** | **13.42** | **0.075** | **14.57** | **9.6x** |
| Overnight, old chain, the same container | 1 | 12.73 | 0.079 | 13.75 | 10.2x |
| **Overnight, 129.7-bit chain** (dnum 8) | **8** | **5.73** | **0.175** | **5.89** | **22.6x** |

Rows above the last three use the old chain (125.5 bits), like every earlier receipt. The 129.7-bit 8-GPU run is also
the check that the 8-GPU number reproduces in another container: its four warm passes took 5.741, 5.743, 5.725 and
5.728 s (0.3% spread), and every giant step on the peers was prefetched (9,408 of 9,408). On the old chain each
configuration ran one warm pass.

Batches (8 users per ciphertext, 8 H100s):

| Run | s per batch | s/token amortized | aggregate tok/s | with refresh | parity |
| :-- | --: | --: | --: | --: | :-- |
| Turbo, attempt 2 (`f55036cd`) | 16.17 | 2.02 | 0.495 | not measured | none: stopped before decryption |
| Overnight, old chain | 14.21 | 1.776 | 0.563 | 1.907 (0.524 tok/s) | 8/8 lanes: top 1 and top-5 order |
| **Overnight, 129.7-bit chain** | **15.25** | **1.906** | **0.525** | **2.053 (0.487 tok/s)** | **8/8 lanes: top 1 and top-5 order** |

The first token after model load is slower ("cold": every device's constant cache starts empty, and 6,196 constants
are encoded at use on the host). On 8 GPUs it took 15.45 s here, against 16.68 s for Turbo's paths in the same
container and 10.74 s in Turbo's own container: the cold token is host-bound, and these 8-GPU hosts were slower.

Against the targets, on the 129.7-bit chain: 1 H100 ≤ 11-13 s, missed by 0.42 s (13.42 s; 12.85 s on the old chain);
8 H100s ≤ 4.5-5.0 s, not met (5.73 s; see [What bounds 8 GPUs now](#what-bounds-8-gpus-now)); the batch ≤ 1.5-2.0 s per
token with a complete receipt and ≥ 0.50 tok/s, met (1.906 s, 0.525 tok/s; 2.053 s with refresh).

## Where the time went

GPU 0's wall time summed over the 42 layers (as in `TURBO_H100.md`): matvecs and the Mamba scan split over the GPUs;
GPU 0 runs the bootstraps and everything else (activations, norms, attention stages, extracts) alone.

| Part, s/token | 1x Turbo paths | 1x overnight | 8x Turbo paths | 8x no prefetch | 8x overnight |
| :-- | --: | --: | --: | --: | --: |
| matvecs | 10.09 | 5.36 | 1.84 | 1.18 | 0.86 |
| Mamba scan | 2.57 | 2.56 | 0.48 | 0.48 | 0.47 |
| bootstraps (170) | 3.23 | 2.57 | 3.24 | 2.59 | 2.61 |
| everything else on GPU 0 | 2.31 | 2.31 | 1.52 | 1.54 | 1.50 |
| all layers | 18.20 | 12.80 | 7.09 | 5.80 | 5.44 |
| just-in-time encode, device time (all GPUs) | 7.63 | 2.87 | 8.34 | 3.01 | 2.95 |
| mean bootstrap, ms | 18.99 | 15.12 | 19.08 | 15.25 | 15.35 |

On the 129.7-bit chain on 8 GPUs: bootstraps 2.93 s (17.26 ms each), matvecs 0.78 s, scan 0.46 s, everything else
1.45 s; 5.62 s over all layers.

Each lever's measured share, same container:

- **BootReal**: bootstraps 3.23 → 2.57 s on 1 GPU and 3.24 → 2.59 s on 8 (−0.65 s), 19.0 → 15.1 ms each.
- **Batched encode**: encode device time 7.63 → 2.87 s on 1 GPU (31.2 → 11.7 µs per diagonal); matvecs
  10.09 → 5.36 s. On 8 GPUs, matvecs 1.84 → 1.18 s.
- **Peers encode ahead, GPU 0 out of the giant steps** (8 GPUs only): matvecs 1.18 → 0.86 s, the token
  5.95 → 5.60 s. Every one of the 9,408 giant-step requests on the peers was prefetched.

## What changed

### 1. BootReal: one EvalMod per bootstrap

Every message the verifier encrypts is real. An StC-first bootstrap's CoeffToSlot leaves `c_j + i c_{j+n}` in slot
`j`. Cheddar's `Boot` runs EvalMod on the real part and on the imaginary part, then adds them. For a real message the
imaginary part's EvalMod returns only the message's imaginary noise, so `BootReal` (`overnight.patch`) takes
`main + conj(main)`, runs one EvalMod and stops. The session runs it by default (`CHEDDAR_REAL_BOOT=0` restores
`Boot`), after a setup check that its error at 0.8 is within 1.5x of `Boot`'s.

On one H100 (`overnight_bench_h100.json`, medians of 10):

| | eager ms | CUDA graph ms | max error at 0.8 |
| :-- | --: | --: | --: |
| `Boot` | 21.1 | 18.73 | 3.346e-6 |
| `BootReal` | 16.5 | 14.86 | 3.346e-6 |

`Boot`'s stages, eager: StC 1.23 ms, scale-up 0.01, ModUpToMax 0.36, CoeffToSlot 9.88, conjugate add 0.40, one EvalMod
4.41.

It costs a little precision. In `Boot` the conjugation's key-switch noise enters both branches and cancels when they
are added back (to first order); `BootReal` keeps it. The setup self-check's fit residual went from 1.48e-7 to 1.51e-7
and its fitted cubic moved by 0.1%. Per layer, against Turbo's paths in the same container, the median layer's rel L2
rose 3.7% on 1 GPU (90% of layers a little worse) and 2.9% on 8 (71%). The decrypted token, its top-5 order and the
KL did not move.

### 2. Batched just-in-time encoding

A giant step's diagonals (32 or 64) used to go through one 65,536-point FFT and one NTT per diagonal. Now they go
through one batched cuFFT plan, one residue kernel and one `NTTBatch` launch pair (Cheddar's two NTT kernels take a
batch on `blockIdx.z`; `overnight.patch`). The residue kernel reduces each rounded coefficient in exact double
arithmetic (`floor(r / p)`, `fma`, one correction) instead of 64-bit integer remainders, which the GPU emulates.

| level (limbs), diagonals | per diagonal before | batched | of which: coefficients, NTT, PAccum |
| :-- | --: | --: | :-- |
| 11 (17), 64 | 29.9 µs | 13.3 µs | 5.9, 7.4, 3.1 µs |
| 6 (10), 64 | 25.8 µs | 9.6 µs | 5.2, 4.4, 2.1 µs |

Every word is identical: the batched FFT against one at a time, `NTTBatch` against `NTT`, double against integer
residues (0 mismatches each, over 2.1e7 to 7.1e7 words), and the verifier's JIT check against `Backend::encode` (0 of
1.1e8). At 17 limbs the NTT moves ~18 MB per diagonal, so its 7.4 µs is near the H100's memory bandwidth. Switches:
`WS5_JIT_BATCHED=0`, `WS5_DOUBLE_RESIDUES=0`.

### 3. GPU 0 out of the giant steps, peers encode ahead (8 GPUs)

On 8 GPUs, GPU 0 runs the token's serial chain and the 7 peers wait for it most of the time. With
`--primary-giants 0` a split matvec's giant steps go to the peers only, so GPU 0 no longer encodes its share. Each
peer records the giant-step encodes of a pass (the verifier marks pass starts with `Jit::begin_pass`) and, in the
next pass, encodes the upcoming ones into a pool of buffers (`WS5_PREFETCH_GB`, 6 GB) on its own stream while it is
idle. A request takes its prefetched buffer, or encodes on demand if the replay lost track.

Two faults showed on a 2-GPU smoke run before it worked. Pass detection that keyed on the first request ever seen
never matched (that request came from setup's shard check, at another level), so every request missed and re-encoded
the pool. Refills issued right after each hit ran beside the matvec's products and made them 3x slower (0.73 against
0.24 ms per giant step). Now passes are marked explicitly, a key the replay lacks stops prefetching for that pass, and
peers refill only between tasks. On 2 GPUs one peer cannot hold its whole share, so prefetching is an 8-GPU lever.

### 4. Setup logging and a setup watchdog

The verifier prints timestamped `[setup]` lines (fixture load, each device's context, keys, EvalMod and FFT
preparation, bootstrap rotation keys, checks, peer links, blocks, checks, prime pass), and `modal_cheddar.py`'s suite
streams them and stops a step that shows no layer `first_layer_s` after it started. The batch's setup took 271 s:
49.5 s loading user 0's fixtures, 122 s loading and harmonizing the other seven users' fixtures on the host, 33 s for
GPU 0's keys and bootstrap preparation (18 s of it EvalMod and FFT preparation), 38 s for the 7 peers' sessions in
parallel, and 27 s for blocks and checks. Turbo's attempt 3 stopped inside a 480 s step with no timestamps; this run
finished setup, prime pass (67.6 s), a cold pass (39.7 s), a warm pass, the refresh and decryption in 505 s.

## The batch of 8 users

Each user's prompt is one of `batched_modal.PROMPTS` (26 tokens), exported as a 42-layer P3 stack; users 1 to 7 share
user 0's weights. The batch shares one circuit, so each refresh site's scale is the largest of the 8 users' bounds.

| Lane | prompt starts | layers passing | final layer rel L2 | decrypted top 1 | top-5 order | KL | nearest other user's rel L2 |
| --: | :-- | --: | --: | :-- | :-- | --: | --: |
| 0 | The White Circle Halo competition… | 26 | 1.98e-4 | ` This` | same | 2.4e-8 | 0.871 |
| 1 | Homomorphic encryption lets… | 23 | 1.53e-4 | ` seeing` | same | 3.0e-8 | 0.937 |
| 2 | Write a short poem about… | 15 | 1.99e-4 | `.` | same | 3.8e-8 | 0.870 |
| 3 | Explain step by step… | 15 | 1.58e-4 | ` again` | same | 3.1e-8 | 0.785 |
| 4 | The quarterly report shows… | 18 | 1.83e-4 | ` the` | same | 4.0e-8 | 0.710 |
| 5 | Translate into French… | 21 | 1.32e-4 | ` ` | same | 3.1e-8 | 0.988 |
| 6 | Mamba layers keep a fixed size… | 17 | 1.30e-4 | ` linearly` | same | 3.2e-8 | 0.975 |
| 7 | Is it safe to mix bleach… | 14 | 1.86e-4 | ` safer` | same | 1.2e-8 | 0.893 |

Isolation: each lane's last layer is 1.3-2.0e-4 (rel L2) from its own user's reference and 0.71-0.99 from the
nearest other user's, so no lane holds another user's values. Per batch: 1,005 bootstraps (692 in Mamba layers, 85 in
MLP, 228 in attention), spread over the 8 GPUs by the user fan-out. The lanes other than 0 pass fewer layers (14-23);
their final-layer errors sit in the same range as lane 0's (fp32 floor 1.92e-4 for user 0), and their fp32 floors were
not measured, so how much of that is the shared refresh scales and how much each prompt's own floor is open.

The SSM state refresh takes 10.48 s per batch and serves 10 tokens, 1.05 s per batch-token. The cold first pass took
39.67 s per batch.

On the 129.7-bit chain the batch's 8 lanes again all decrypt their own top 1 with the top 5 in order (KL 0.7e-8 to
8.7e-8; layers passing 28, 30, 15, 13, 15, 23, 13, 16; final-layer rel L2 1.34e-4 to 2.06e-4), each 0.71-0.99 from the
nearest other user's reference. The refresh takes 11.79 s per batch, the cold pass 25.72 s.

## Tried and dropped

- **Sparse-slot bootstrapping.** A 4,096-slot bootstrap (the residual stream's period) is 13.53 ms against 14.86 ms
  for all 32,768 slots (`BootReal`, graph). CoeffToSlot keeps its four levels, so it only falls from 9.9 to 7.1 ms, and
  the trace that sparse packing needs adds 1.6 ms. About 0.05 s per token over the 41 eligible sites.
- **Splitting CoeffToSlot over GPUs.** CoeffToSlot is two thirds of a bootstrap, so I wrote a partial fused-BSGS
  evaluation (a device sums its range of giant steps in the extended basis; the sums add exactly and one device runs
  the final ModDown) and the verifier side, and benchmarked the phases first. At levels 30-27 Cheddar does not fuse
  them: each phase has 8 hoisted baby steps and only 2, 2, 4 and 4 giant steps (2.18, 2.03, 3.00 and 2.86 ms,
  `overnight_bench_cts_h100.json`). A device given some giant steps still forms every baby step, so a split saves at
  most ~1-1.5 ms of a 15 ms bootstrap before NVLink copies and thread handoffs. The code was removed.
- **Overlapping encodes with bootstraps on one GPU.** Ten bootstraps took 149.7 ms, ten 64-diagonal encodes 8.5 ms,
  both on two streams 157.8 ms. A bootstrap saturates the H100, so nothing hides behind it; prefetching is off on GPU 0.
- **Prefetch for the batch.** Every device's constant cache used its full 12.7 GB budget in the batch and 7.4 GB was
  left free; a pool there holds about a fifth of an MLP layer's diagonals per GPU, so it was not run.

## What bounds 8 GPUs now

At 5.60 s (old chain; 5.73 s on the 129.7-bit chain, whose bootstraps take 17.26 ms) the token is 2.61 s of bootstraps
(170, 15.35 ms each, serial on GPU 0), 1.50 s of GPU 0's other serial
work, 0.86 s of matvecs and 0.47 s of scan. Every bootstrap's input depends on the one before it, so the bootstraps
cannot overlap at one token; CoeffToSlot (two thirds of each) does not split usefully; sparse slots save 1.3 ms. The
levers left are fewer bootstraps (more usable levels per refresh, or lower-degree activations: Lever #3's degree-31
ReLU^2 and SiLU are a different circuit, so they were not used for these receipts on the locked P3 circuit), faster
CoeffToSlot kernels in Cheddar itself, and the batch, where the serial chain is shared by 8 users.

## Parity

The rule is max abs error or rel L2 below 1e-4 against the PyTorch student, per layer; the fp32 floor at layer 41 is
1.92e-4 (an exact stand-in gives the same errors).

| Run | layers passing | median layer rel L2 | layer 41 rel L2 | top 1 / top 5 | KL |
| :-- | --: | --: | --: | :-- | --: |
| 1x Turbo paths | 28 of 42 | 0.980e-4 | 2.027e-4 | ` This` / same order | 2.7e-8 |
| 1x overnight | 23 of 42 | 1.041e-4 | 2.082e-4 | ` This` / same order | 2.6e-8 |
| 2x overnight, no prefetch | 26 of 42 | 1.000e-4 | 2.034e-4 | ` This` / same order | 2.4e-8 |
| 8x Turbo paths | 29 of 42 | 0.984e-4 | 2.021e-4 | ` This` / same order | 2.2e-8 |
| 8x overnight, no prefetch | 25 of 42 | 1.035e-4 | 1.988e-4 | ` This` / same order | 1.9e-8 |
| 8x overnight | 23 of 42 | 1.014e-4 | 2.018e-4 | ` This` / same order | 3.0e-8 |
| 1x overnight, old chain, rerun | 22 of 42 | 1.030e-4 | 2.013e-4 | ` This` / same order | 2.6e-8 |
| 1x overnight, 129.7-bit chain | 29 of 42 | 0.969e-4 | 1.963e-4 | ` This` / same order | 2.6e-8 |
| 8x overnight, 129.7-bit chain | 25 of 42 | 1.020e-4 | 2.048e-4 | ` This` / same order | 2.5e-8 |

As in every 42-layer receipt, the median layer sits on the 1e-4 line and noise moves layers across it (20-29 of 42 so
far). BootReal moves the median up 3-5% (see above). The 8-GPU runs' startup checks: shard check (one matvec split
over 8 GPUs against GPU 0 alone) 1.6-1.7e-7; peer check (each peer's rotate, scale and bootstrap) as in Turbo.

## Security

The overnight code changes (BootReal, batched encoding, prefetch) do not touch the parameters. Every receipt before
tonight, and every overnight receipt not marked "129.7-bit chain", uses the old chain:

| | |
| :-- | :-- |
| ring degree N | 2^16 |
| log Q (46 main + 4 terminal primes) | 1463.38 |
| log P (9 auxiliary primes) | 278.96 |
| log PQ | 1742.34 |
| secret | ternary, Hamming weight h = 192 |
| bootstrapping key encapsulation | sparse secret, h = 32 |
| error | discrete Gaussian, sigma 3.2 |

`ckks_verify/cheddar/security_estimate.py` runs the lattice estimator (`malb/lattice-estimator` at `67e4e7d7`) on the
key's LWE instance (dimension 2^16, modulus PQ as the exact product of the primes, ternary secret of weight h, error
sigma 3.2) on a Modal CPU container.

**With the estimator's default cost model (MATZOV) this parameter set is below 128 bits: 125.5 bits**
(`security_estimate_bootparam_40_l18_stc_first_h192_targeted.json`):

| Attack | this set (h = 192, log PQ 1742.3) | Lattigo's 128-bit h = 192 set (log QP 1546) |
| :-- | --: | --: |
| uSVP | 128.2 (beta 322) | 145.2 |
| BDD | 128.2 | 145.1 |
| primal hybrid (guesses 3,120 zero coordinates of the sparse secret) | **125.5** (beta 300) | 140.3 |
| dual | 129.1 | 146.4 |
| dual hybrid | 129.0 | 146.1 |

The meet-in-the-middle hybrids were not run (the full `LWE.estimate` did not finish in 31 minutes), so 125.5 is an
upper bound on what the estimator would report. The quick pass in the core-SVP model (0.292 beta) gives 94.0 bits for
this set, 92.0 for the HE standard's 128-bit point (uniform ternary, log Q 1772) and 111.8 for Lattigo's set
(`security_estimate_bootparam_40_l18_stc_first_h192.json`): in that model the set matches the standard's point, but the
quick pass leaves out the hybrids that use a sparse secret, and the hybrid is what decides here.

This applies to every Cheddar receipt since `c00d8a8d`, which chose HEonGPU's secret weight (h = 192) at HEonGPU's
modulus to keep per-operation noise low enough for parity; the receipts' `security_basis` said the set had not been
through the estimator. None of the overnight changes touch the parameters.

A heavier secret does not fix it at this modulus (`security_estimate_bootparam_40_l18_stc_first_h192_targeted_weights.json`):
the primal hybrid gives 126.2, 126.5, 127.3, 127.5 and 127.9 bits for h = 224, 256, 320, 384 and 512, and uSVP stays at
128.2 whatever h is. The modulus has to shrink.

The cheapest place to shrink it is P, the key-switching modulus. Cheddar's `tools/generate_parameters.py` (`--log-scale
40 --normal-level 18 --method continuous --log-message-ratio 10 --max-rounding-int 15 --dense-hamming-weight 192`)
reproduces the old chain exactly at `--dnum 6`. At `--dnum 7` and `--dnum 8` it keeps every main and terminal prime
and the EvalMod coefficients, so no level is lost, and keeps 8 or 7 of the 9 auxiliary primes:

| Chain | log P | log PQ | uSVP | primal hybrid | dual hybrid | estimate |
| :-- | --: | --: | --: | --: | --: | --: |
| dnum 6 (old) | 279.0 | 1742.3 | 128.2 | 125.5 | 129.0 | 125.5 |
| dnum 7 | 248.0 | 1711.4 | 130.5 | 127.6 | 131.4 | 127.6 |
| **dnum 8** (`bootparam_40_l18_stc_first_h192_d8.json`) | **217.0** | **1680.4** | **133.2** | **129.7** | **134.0** | **129.7** |

(`security_estimate_bootparam_40_l18_stc_first_h192_d{7,8}_targeted.json`; BDD and the plain dual are within 0.3 bits
of uSVP and the dual hybrid.) The estimate is the minimum over uSVP, BDD, the primal hybrid (no meet in the middle), the
dual and the dual hybrid with the MATZOV cost model. The meet-in-the-middle hybrids were not run.

More digits make each key switch do more work and each key bigger (dnum x (limbs + alpha): 6 x 59 to 8 x 57 limbs at
the top level). Measured on one H100 in one container: a bootstrap 15.21 → 17.21 ms, the token 12.73 → 13.42 s (+5.4%),
matvecs unchanged. The new chain's errors are no worse: 29 of 42 layers pass against 22, the median layer's rel L2 is
0.97e-4 against 1.03e-4 (79% of layers better), and the token, top-5 order and KL (2.6e-8) match. On 8 H100s the token
is 5.73 s against 5.60 s on the old chain (2.3%; different containers); the batch 15.25 against 14.21 s per batch.

The bootstrapping key encapsulation (a sparse secret, h = 32, used only inside a bootstrap's ModRaise) was not
estimated; it is the same in both chains.

## Runs and spend

Modal billed **$22.70** for app `ws5-overnight` (`modal billing report --for today`), one container at a time; `modal
app list` showed none running at the end. The $40 cap was not approached.

| Container | Cost | Result |
| :-- | --: | :-- |
| CPU builds and three 1x H100 benchmarks | $0.19 | `overnight_bench_h100.json`, `overnight_bench_cts_h100.json` |
| 1x H100: Turbo's paths and overnight, 42 layers | $0.67 | `receipt_cheddar_overnight{,_base}_1xh100.json` |
| 2x H100: broken prefetch, then no prefetch | $1.73 | the prefetch faults; `receipt_cheddar_overnight_2xh100.json` |
| 2x H100: fixed prefetch | $0.64 | every giant step prefetched; 10.98 s/token (one peer holds every giant step) |
| 8x H100: prefetch, no prefetch, batch, Turbo's paths (~16 min of the 38 queued) | $13.01 | four receipts |
| CPU: lattice estimates (quick, stopped full, targeted, weights, dnum 7, dnum 8) | $0.81 | `security_estimate_*.json` |
| 1x H100: dnum 8 and the old chain, 42 layers | $0.78 | `receipt_cheddar_overnight_1xh100_d{8,6_r2}.json` |
| 8x H100: dnum 8, B = 1 (5 passes) and the batch | $4.85 | `receipt_cheddar_overnight_8xh100_{42l,b8}_d8.json` |

## Files

- Report: `results/ckks/OVERNIGHT_SPEED_H100.md`; summary `results/ckks/overnight_summary_h100.json`.
- Receipts: `receipt_cheddar_overnight_1xh100.json`, `receipt_cheddar_overnight_base_1xh100.json`,
  `receipt_cheddar_overnight_2xh100.json`, `receipt_cheddar_overnight_8xh100_42l_pf.json` (headline 8x),
  `receipt_cheddar_overnight_8xh100_42l.json` (no prefetch), `receipt_cheddar_overnight_base_8xh100_42l.json`,
  `receipt_cheddar_overnight_8xh100_b8.json`; on the 129.7-bit chain `receipt_cheddar_overnight_1xh100_d8.json`,
  `receipt_cheddar_overnight_8xh100_42l_d8.json`, `receipt_cheddar_overnight_8xh100_b8_d8.json`, and the old chain's
  same-container rerun `receipt_cheddar_overnight_1xh100_d6_r2.json`.
- Parameters: `ckks_verify/cheddar/params/bootparam_40_l18_stc_first_h192_d8.json` (129.7 bits) and `_d7.json`.
- Benchmarks: `overnight_bench_h100.json`, `overnight_bench_cts_h100.json`; security
  `security_estimate_bootparam_40_l18_stc_first_h192{,_targeted,_targeted_weights,_d7_targeted,_d8_targeted}.json`.
- Logs and plans: `results/ckks/logs_overnight/`.
- Code: `ckks_verify/cheddar/patches/overnight.patch`, `ckks_verify/cheddar/session/{gpu_encode.cu,ws5_jit.cu,
  heongpu/heongpu.hpp}`, `ckks_verify/gpu/{ws5_gpu_verify.cpp,ws5_jit.hpp}`, `ckks_verify/cheddar/{overnight_bench.cpp,
  overnight_summary.py,security_estimate.py,modal_cheddar.py}`.

To rerun the 8-GPU suite: `WS5_MODAL_APP=ws5-overnight modal run
competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::suite --plan logs_overnight/plan_8x.json --gpus 8
--timeout 2700`, then `python3 competition/fhe_nemotron/ckks_verify/cheddar/overnight_summary.py`.
