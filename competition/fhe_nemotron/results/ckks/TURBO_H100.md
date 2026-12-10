# Turbo: the 42-layer P3 token on 1 and 8 H100s, 2026-12-10

One encrypted token now runs through all 42 P3 layers on 8 H100s of one NVLink node in **6.99 s** (0.143 tok/s), or
**7.18 s** with the SSM state refresh. Lever #1 took 13.76 s (13.95 s) on the same kind of node, so Turbo is 1.97x
faster. Day-1 took 129.3 s, so this is 18.5x faster. The decrypted next token is ` This`, the PyTorch chain's top-1,
and the top-5 match in order.

On one H100, the `babd1ea7` code and Turbo ran in the same container: **25.42 s before, 18.57 s after** (1.37x).

With 8 users packed into each ciphertext on the 8-GPU node, one 42-layer pass for all 8 users took **16.17 s, so
2.02 s per token amortized (0.495 tok/s aggregate)**. That run is incomplete. Both B = 8 attempts were stopped
before decryption, so they have no parity check, no state refresh time and no next token (see [Batch of 8 users on 8
GPUs](#batch-of-8-users-on-8-gpus)).

The gain comes from GPU 0's own work: the part no other GPU shares. On 8 GPUs it fell from 11.21 s to 4.65 s per
token. Bootstraps are 3.24 s of what is left.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, P3 circuit, chain
`bootparam_40_l18_stc_first_h192.json` (secret weight 192, 15 usable levels). Library: Cheddar `ddca3f3c` with
`cheddar/patches/multi_device.patch`. Fixtures: the 42-layer P3 fixtures of every earlier receipt
(`/fix/final-p3-42layer-gpu`), and for the batch the 8 users' stacks of `batched_modal.py::export_stack`. Summary:
`turbo_summary_h100.json`, written by `ckks_verify/cheddar/turbo_summary.py`. Code: branch `fhe/ws5-turbo`.

## Latency

Real 42-layer P3 runs, one token, never decrypted between layers, every weight diagonal encoded just in time
(`--cache-gb 0`). "Warm" is a steady-state token. "Cold" is the first token after model load: every device's
constant cache starts empty (`--cold-first 1`). "With refresh" adds the 21 Mamba layers' state refresh, amortized over
the 10 tokens one refresh serves.

| Run | s/token | tok/s | with refresh | vs Day-1 |
| :-- | --: | --: | --: | --: |
| Day-1 | 129.3 | 0.0077 | | 1.0x |
| Lever #2, 1x H100 (`d2159e6c`) | 23.17 | 0.043 | 24.44 | 5.6x |
| Lever #1, 1x H100 (`54263212`) | 21.98 | 0.046 | 23.24 | 5.9x |
| Lever #1, 8x H100 (`54263212`) | 13.76 | 0.073 | 13.95 | 9.4x |
| `babd1ea7`, 1x H100, same container as Turbo 1x | 25.42 | 0.039 | 26.69 | 5.1x |
| **Turbo, 1x H100**, warm (cold 23.51) | **18.57** | **0.054** | **19.83** | 7.0x |
| **Turbo, 8x H100**, warm (cold 10.74) | **6.99** | **0.143** | **7.18** | **18.5x** |
| Turbo, 8x H100, 8 users per ciphertext, amortized (incomplete) | 2.02 | 0.495 aggregate | not measured | 64x |

The 1x container was slow. The same `babd1ea7` work that took 21.98 s in Lever #1's 1x container took 25.42 s here.
Its host-heavy part grew most (8.97 s against 6.36 s), as seen before between containers. Compare the 1x rows only
within the same container: 25.42 s to 18.57 s.

## Where GPU 0's time went

GPU 0's wall time, summed over the 42 layers. "Shared" is the matvecs (encodes, products, rotations, NVLink copies and
joins) and the Mamba scan, which split over the GPUs. GPU 0 runs the rest alone at one token per batch: the
bootstraps and everything else (activations, norms, attention stages, extracts).

| Part, s/token | 1x `babd1ea7` | 1x Turbo, same container | 8x Lever #1 | 8x Turbo |
| :-- | --: | --: | --: | --: |
| matvecs | 10.31 | 10.16 | 1.96 | 1.75 |
| Mamba scan | 2.84 | 2.70 | 0.51 | 0.49 |
| **shared total** | 13.15 | 12.86 | 2.47 | 2.24 |
| bootstraps (170, 19 ms each) | 3.23 | 3.22 | 3.23 | 3.24 |
| everything else on GPU 0 | **8.97** | **2.43** | **7.97** | **1.42** |
| **GPU 0 alone** | 12.20 | **5.66** | 11.21 | **4.65** |
| all layers | 25.36 | 18.52 | 13.68 | 6.89 |

The serial floor the brief names (9.6 s, Lever #1's one-GPU GPU-0-only time) is now 5.66 s on one GPU and 4.65 s on
8. Of the 6.56 s cut on 8 GPUs, 6.56 s came out of "everything else", and the bootstraps did not move.

By block type on 8 GPUs, "everything else" (all minus matvecs, bootstraps and scan) went:

| Block, 8x, s/token | Lever #1 | Turbo |
| :-- | --: | --: |
| Mamba (21 layers): activations phase, bootstraps included | 3.59 | 1.14 |
| Mamba, everything else | 3.80 | 0.72 |
| MLP (17 layers), everything else | 3.61 | 0.33 |
| attention (4 layers), everything else | 0.56 | 0.37 |

On one GPU in the same container, the MLP's ReLU^2 phase went from 3.94 s to 0.83 s and Mamba's activation phase from
4.15 s to 1.68 s, bootstraps included in both.

## What changed

1. **Constants built once, encoded once per device and level** (`Const`, `ChebSeries`, `Ops::plain`). Each
   Chebyshev series (ReLU^2, SiLU, the norms' inverse RMS, staged attention's g and 1/z) used to rebuild its split
   coefficient vectors on the host, and encode every one, on every token. Every mask, scale and bias was encoded on
   every token too: 9,216 encodes per token. Now a series is split once when its block is built. A uniform
   coefficient (the ReLU^2 and RMS-norm series) is a scalar product with no plaintext. Each device encodes a vector
   constant the first time it meets it at a level, and keeps the plaintext. The cache has a memory budget: the device
   memory past `--reserve-gb` when the prime pass starts. Constants past it are encoded at use, as before.
   - On one H100 the budget (20.3 GiB) holds 3,442 of the token's constants, and 2,810 are encoded at use.
   - On 8 H100s nothing is encoded at use. GPU 0 keeps 10.6 GiB (1,886 plaintexts) and each peer 3.2 to 5.3 GiB.
   - A cold token encodes them all: 23.51 s on one GPU, 10.74 s on 8.
   - `Ops::scale` also no longer forms a product it threw away at every cubic-corrected refresh site.
2. **Smaller baby steps per GPU** (`choose_baby_split`). On G GPUs every device forms all baby - 1 baby steps but
   only 1/G of the giant steps, so the best baby step shrinks. The cost model counts a hoisted baby step as 0.6 of a
   rotation (Cheddar's 31 hoisted rotations: 4.8 ms against 8.1 ms one by one). For 4,096 diagonals on 8 GPUs it picks
   32 instead of 64. Matvecs went from 1.96 s to 1.75 s per token on 8 GPUs.
   - Measured at startup on in_proj (4,096 diagonals, 8 levels left): one matvec took 30.1 ms with baby 32 and 31.6 ms
     with 64. Each peer formed its own baby steps in 3.7 ms (32) and 7.2 ms (64).
   - Sharing them instead took 11.9 ms and 23.7 ms: GPU 0 forms them and every peer copies them over NVLink. Sharing
     loses by 3.2x, so it is not used.
3. **Chebyshev subtrees on the peers** (`Ops::cheb_fleet`). A series whose halves keep degree >= 15 splits over the
   GPUs. GPU 0 forms T_1..T_8 and sends them. Each GPU evaluates its degree-15 subtrees of the degree-127 SiLU and
   ReLU^2. GPU 0 forms T_16, T_32 and T_64 meanwhile and joins the subtrees. On 8 GPUs, an MLP layer's GPU 0 does 39
   ciphertext products instead of 88. Staged attention's degree-31 1/z splits in two.
4. **A batch's users fan out** (`Ops::fan_out`, for 8 users on 8 GPUs). User u's Mamba core and attention row run on
   GPU u mod G, with its conv, SSM and key/value state resident there. Its carried state is encrypted there too
   (`Ops::encrypt_on`). At B = 4 and 8, the MLP's chunks take their ReLU^2 on separate GPUs. Before, every user's core
   ran on GPU 0 in turn, so the batch's ~1,000 bootstraps per token were serial.

The first two items help every configuration. The last two need several GPUs. The A/B switches are `--const-cache 0`,
`--split-baby 0`, `--cheb-split-min 0` and `--fan-out-users 0`. Only the first was timed on a GPU (indirectly, as the
`babd1ea7` baseline). On one GPU, items 2 to 4 do nothing, so the 1x gain is item 1.

## Batch of 8 users on 8 GPUs

Each user's prompt is one of `batched_modal.PROMPTS` (26 tokens), exported as a 42-layer P3 stack.
`export_stack` checked that every weight tensor of users 1 to 7 (241 per user) is byte-identical to user 0's.
It then kept only their prompt's tensors, so the batch reads 6.6 GB of weights instead of 53 GB.

| Attempt | Pass | s per batch of 8 | s/token amortized | aggregate tok/s | Stopped by |
| :-- | :-- | --: | --: | --: | :-- |
| 1 (`44004857`) | prime | 32.01 | | | |
| 1 | online, cold | 27.55 | 3.44 | 0.290 | the step's 720 s limit, while encrypting state for the next pass |
| 2 (`f55036cd`) | prime | 48.51 | | | |
| 2 | **online, warm** | **16.17** | **2.02** | **0.495** | the container's 300 s limit, in the SSM state refresh |
| 3 (`f9e90e76`) | none | | | | the step's 480 s limit, still in key setup (no layer logged) |

A pass's time is its 42 layers' times summed from the verifier's log. In the finished B = 1 runs that sum is within
1.5% of the measured interval. In the warm pass, per batch, a Mamba layer took 0.47 s on average (33 bootstraps), an
MLP layer 0.26 s (5) and an attention layer 0.45 s (57).

Neither attempt decrypted a lane. Attempt 1 encrypted every user's carried state on GPU 0, about 190 s a pass. That
is fixed in `f55036cd`. Attempt 2 then spent its time in the state refresh. A batch that fans out keeps each user's
whole state on one GPU, and `refresh_state` refreshed user by user, so the GPUs took turns. That is fixed after the
run: one call refreshes every user's state, each GPU its own at once. The stand-in shows all 8 ranks refreshing their
30 ciphertexts together. A third run on `f9e90e76` (`--online-repeats 2 --cold-first 1`, step limit 480 s, container limit 540 s) logged no
layer at all. Its verifier log (`logs_turbo_8xh100_b8/attempt3_verifier.txt`) ends in the 8 ranks' rotation key
generation, 75 "Overwriting the evk" lines against 196 in the complete B = 1 8-GPU run. Attempt 2 finished setup, the
prime pass and an online pass inside 300 s on `f55036cd`, and `f9e90e76` changes only `refresh_state`, which runs after
the passes. So either that container's host was much slower or setup hangs intermittently. The log has no timestamps,
so it cannot say which. The batch's parity, refresh time and next tokens remain unmeasured. A next try should log
setup times and give setup its own limit, so that a stall costs minutes rather than the whole run.

What does show the lanes are right:

- In the plaintext stand-in (exact arithmetic), G = 8, B = 8 lanes equal G = 1, B = 1 within 4.6e-14 on P3 Mamba 0,
  MLP 1 and attention 12, with fan-out on and off.
- On a 2x H100 smoke run (layers 10 to 12 of users 0 and 1, B = 2, fan-out), every lane passed every layer. Final
  rel L2 was 7.0e-5 and 7.5e-5, and 1.06 to 1.09 from the other user's reference. That smoke run's receipts were not
  kept in the repo.

`--lanes 2 --gpus 8` was not run: the 8-GPU suite's time rule skipped it.

## Parity

The rule is max abs error or rel L2 below 1e-4 against the PyTorch student, per layer.

| Run | layers passing | median layer rel L2 | layer 41 rel L2 (fp32 floor 1.92e-4) | top-1 / top-5 | KL |
| :-- | --: | --: | --: | :-- | --: |
| 8x Lever #1 | 27 of 42 | 1.02e-4 | 2.01e-4 | ` This` / same order | 2.5e-8 |
| 1x `babd1ea7` | 25 of 42 | 1.03e-4 | 2.02e-4 | ` This` / same order | 2.1e-8 |
| 1x Turbo | 26 of 42 | 1.00e-4 | 2.04e-4 | ` This` / same order | 2.6e-8 |
| 8x Turbo | 23 of 42 | 1.04e-4 | 2.01e-4 | ` This` / same order | 2.3e-8 |

As in every 42-layer receipt so far, the median layer sits on the 1e-4 line. Noise moves layers across it, so the
count runs 20 to 27 between runs. Turbo did not change the errors. Per layer, 8x Turbo's rel L2 over Lever #1's has a
median of 1.015. In exact arithmetic the stand-in's outputs at G = 1, B = 1 are bit-identical to `babd1ea7`'s. On 4/1,
8/1, 8/8 and the other G/B pairs tried (2/1, 1/2, 1/8, 2/8, 4/2, 4/4, 8/2, 8/4) they agree within 5.9e-14. Under the
stand-in's CKKS noise model, Mamba's output error is 2.6e-5 and 2.9e-5 rel L2 (Turbo on 1 and 8 GPUs) against
2.9e-5 for `babd1ea7`.

The 8-GPU run also checks each peer at startup. peer_check: a peer's rotate, scale and bootstrap decrypts within
5.3e-7 to 5.4e-7. shard_check: one matvec split over the GPUs agrees with GPU 0 alone within 1.6e-7.

## Runs and spend

Modal billed **$14.85** for app `ws5-turbo` and **$4.75** for attempt 3's app `ws5-turbo-b8` (`modal billing report
--for today`), **$19.60** in all, one container at a time. `modal app
list` showed none running at the end.

| Container | Wall | Cost | Result |
| :-- | --: | --: | :-- |
| CPU, export user 0 (then failed stripping user 1) | | $0.05 | user 0's 42-layer fixtures |
| CPU, export users 1-7 | 818 s | $0.20 | lane fixtures, weights checked against user 0's |
| 1x H100: `babd1ea7` and Turbo, 42 layers | 448 s | $0.68 | `receipt_cheddar_turbo_base_1xh100.json`, `receipt_cheddar_turbo_1xh100.json` |
| 2x H100 smoke | 235 s | $0.64 | GPU passes fine; the receipt code failed on lm_head's shape |
| 2x H100 smoke, again | 191 s | $0.51 | lanes pass, no leakage (receipts in /tmp, not kept) |
| 8x H100: 42 layers B = 1, then B = 8, then B = 2 | 948 s | $9.57 | `receipt_cheddar_turbo_8xh100_42l.json`; B = 8 stopped at 720 s; B = 2 skipped |
| 8x H100: B = 8 again | ~300 s + queue | $3.19 | stopped at 300 s after its online pass |
| 8x H100: B = 8, attempt 3 (app `ws5-turbo-b8`) | ~480 s + ~20 min queue | $4.75 | stopped at 480 s in key setup |

The B = 8 record, `receipt_cheddar_turbo_8xh100_b8.json`, is `ckks_verify/cheddar/b8_partial.py`'s reading of the two
attempts' logs (`logs_turbo_8xh100_b8/`). It says `"status": "incomplete"`.

	WS5_MODAL_APP=ws5-turbo WS5_BASE_SOURCE=<babd1ea7's gpu/ws5_gpu_verify.cpp> modal run \
		competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::suite --plan plan_8x.json --gpus 8 --timeout 1500
	python3 competition/fhe_nemotron/ckks_verify/cheddar/turbo_summary.py

A plan is a JSON list of steps (see `run_suite`). The 8-GPU B = 1 step was `verify` with the 42-layer spec of
`MULTIGPU_H100.md` plus `--gpus 8 --online-repeats 2 --verifier-args '--cold-first 1'`. The batch steps were
`batched` with `--lanes 8 --stack --gpus 8 --cache-gb 0`.

## Next levers

- **Bootstraps are now the token.** On 8 GPUs at B = 1, the 170 bootstraps (3.24 s) are 70% of GPU 0's own time and
  46% of the token. They are serial: each one's input depends on the last. Fewer refresh sites, or faster bootstraps,
  are what move B = 1 now.
- **Rerun the 8 x 8 batch, with setup timed.** The code that stopped attempts 1 and 2 is fixed and checked on the
  stand-in. Attempt 3 stalled in key setup (see above), so log setup's phases with timestamps before spending on another
  8-GPU container. `--lanes 2` would add about 4
  minutes.
- **One GPU cannot hold every constant.** On one H100, 45% of a token's constants are still encoded at use.
  Constants at a high level cost the most memory. Encoding a constant only where its ciphertext's level is low would
  fit more.
- HEonGPU's session has no `add_plain`, so that build encodes added constants at use (`WS5_SESSION_ADD_PLAIN`). It
  was not compiled here.
