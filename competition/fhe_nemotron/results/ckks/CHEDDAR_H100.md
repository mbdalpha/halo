# Cheddar on one H100: hoisted rotations, fused giant steps and P3, 2026-12-10

The Cheddar port runs the current verifier (`0b11d48c`) again, P3 staged attention included. It has two changes since
the first port (`c00d8a8d`). Each giant step of a matvec is now one fused Cheddar `PAccum` kernel, and baby-step rotations are
hoisted. Under the submitted P2 circuit, the 42-layer arithmetic sum fell from **16.15 to 12.70 s/token** (13.96 s with
the SSM state refresh). That is 2.49x HEonGPU. Hoisting is a small part of the gain. It saves about 3 ms per matvec, and
the fused giant steps give the rest.

P3 runs every op as a polynomial, and it runs on Cheddar with no refit. One encrypted token went through all 42 layers
in **23.17 s** (0.0432 tok/s), or **24.44 s** with the state refresh (0.0409 tok/s). HEonGPU took 38.65 s and 43.04 s.
The decrypted next token is ` This`, the PyTorch chain's top-1, and the top-5 match in order. The per-layer sum for P3
is 13.0 s/token (14.3 s with the refresh). The measured run is slower than the sum for two reasons. Every weight
diagonal is encoded just in time (7.6 s per token), and each stack layer refreshes its input.

Cheddar is noisier than HEonGPU at the same secret weight. Its rotation error is 2.5x HEonGPU's. In the P3 42-layer run,
20 of 42 layers pass the per-block rule, against 38 on HEonGPU. The last layer lands on the float32 floor, with rel L2
2.0e-4 against 1.92e-4 in exact arithmetic.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`. Chain:
`bootparam_40_l18_stc_first_h192.json` (secret weight 192, 15 usable levels, log PQ 1742). Library: Cheddar
`ddca3f3c` (v1.1.0). Fixtures: the HEonGPU receipts' fixtures on the `ws5-ckks-fixtures` volume. Summary:
`gpu_summary_cheddar_hoisted.json`. Spend: $1.94 over 8 Modal apps, one H100 container at a time.

## Latency

P2, the submitted circuit. Per-layer online latency of the block runs, with every diagonal pre-encoded, summed as 21
Mamba + 17 MLP + 4 attention layers. The four rows of this commit ran in the listed order in one container.

| Config | Mamba / MLP / attention, s | s/token | tok/s | s/token with refresh | tok/s with refresh | vs HEonGPU |
| :-- | :-- | --: | --: | --: | --: | --: |
| HEonGPU (`648e533c`) | 1.011 / 0.428 / 0.792 | 31.68 | 0.0316 | 36.04 | 0.0277 | 1.00x |
| Cheddar, first port (`c00d8a8d`) | 0.483 / 0.264 / 0.380 | 16.15 | 0.0619 | 17.43 | 0.0574 | 1.96x |
| Cheddar, not hoisted, run 1 | 0.419 / 0.196 / 0.269 | 13.20 | 0.0758 | 14.46 | 0.0691 | 2.40x |
| **Cheddar, hoisted, run 1** | 0.403 / 0.187 / 0.265 | **12.70** | **0.0787** | **13.96** | **0.0716** | **2.49x** |
| Cheddar, not hoisted, run 2 | 0.362 / 0.158 / 0.272 | 11.38 | 0.0879 | 12.64 | 0.0791 | 2.78x |
| Cheddar, hoisted, run 2 | 0.409 / 0.185 / 0.265 | 12.78 | 0.0782 | 14.05 | 0.0712 | 2.48x |

The state refresh is measured. One event refreshes a Mamba layer's 30 state ciphertexts in 0.60 s and serves 10
tokens, because the gated refresh runs with 9 levels left. Bootstraps per token: 105, or 168 with the refresh.

P3, every op polynomial:

| Run | s/token | tok/s | s/token with refresh | tok/s with refresh |
| :-- | --: | --: | --: | --: |
| HEonGPU, 42 layers measured (`0b11d48c`) | 38.65 | 0.0259 | 43.04 | 0.0232 |
| **Cheddar hoisted, 42 layers measured** | **23.17** | **0.0432** | **24.44** | **0.0409** |
| Cheddar hoisted, per-layer sum, run 1 | 13.01 | 0.0769 | 14.27 | 0.0701 |
| Cheddar hoisted, per-layer sum, run 2 | 13.09 | 0.0764 | 14.35 | 0.0697 |

The P3 sum takes Mamba and MLP from the P2 block runs and adds 4x the P3 layer-12 attention block (0.342 s). Layers
0-11 have the same circuit in the P2 and P3 configs. P3 changes attention and the calibration downstream of it.

## Parity

The rule is max abs error or rel L2 below 1e-4 against the PyTorch student.

| Check | Cheddar max abs (rel L2) | HEonGPU | Passed |
| :-- | :-- | :-- | :-- |
| Mamba layer 0, P2 block, 4 runs | 3.8e-6 to 1.5e-5 | 1.6e-6 | 4 of 4 |
| MLP layer 1, P2 block, 4 runs | 6.0e-6 to 6.4e-6 | 6.2e-6 | 4 of 4 |
| Attention layer 12, P2 block, 4 runs | 1.7e-6 to 3.6e-6 | 2.6e-6 | 4 of 4 |
| Attention layer 12, P3 staged, hoisted | 6.6e-5 (2.55e-5) | 1.0e-5 (4.5e-6) | yes |
| Attention layer 12, P3 staged, not hoisted | 1.03e-4 (2.59e-5) | | yes, on rel L2 |
| P2 stack 0-3, final layer, hoisted / not | 1.9e-5 / 3.5e-5 | 1.3e-5 | 2 of 2, every layer |
| P3 42 layers, layers 0-3 | 3.6e-6, 8.2e-6, 1.2e-5, 2.4e-5 | | yes |
| P3 42 layers, all layers | 20 of 42 pass | 38 of 42 | see "Precision" |
| P3 42 layers, layer 41 | 3.2e-2 (2.0e-4) | 2.8e-2 (1.92e-4) | no, as on HEonGPU |

P3 refits nothing on the fixtures. `exact_op_refit` is null for all 42 layers, as in the HEonGPU receipts.

## Hoisted rotations

Cheddar's `HRot` is `MultKey` then `Permute`. `MultKey` takes the ModUp of the ciphertext's `a` part, multiplies it
with the key and takes the ModDown. The ModUp depends only on the ciphertext, so `rotate_hoisted` in
`session/heongpu/heongpu.hpp` runs it once for a matvec's baby steps. It then runs the key product, the `p_prod * b`
term, the ModDown and the permutation for each step, in `HRot`'s own order.

**No Cheddar patch was needed.** The first port's report said the ModUp helpers were protected. That was wrong.
`Context::mod_switch_handlers_`, `ModSwitchHandler::ModUp` and `ModDown`, `Context::p_prod_`,
`Context::MultKeyNoModDown`, `ElementWiseHandler::CAccum` and `Context::Permute` are all public. Only the
one-line `GetPProd` and `AdjustLevelForMultKey` are protected, and the adapter computes both itself. Cheddar's fused
baby-step kernel (`HoistHandler::BSFusedKeyMult`) is private, and it is not used here.

At setup, the adapter compares hoisted rotations by 1, 2, 5 and 64 with `HRot`, word for word. It does this at the
output level and 8 levels lower. Every run found 0 differing words. `CHEDDAR_HOIST=0` rotates each step on its own.

`cheddar_primitives_hoisted_h100.json` times 31 baby steps (rotations by 1 to 31), medians of 20. Two bench runs in
two containers, the second on the committed code:

| Level | One by one, ms | Hoisted, ms | Speedup | Saved per step |
| --: | :-- | :-- | :-- | --: |
| 18 (output) | 7.99, 8.09 | 4.76, 4.80 | 1.68x, 1.68x | 0.105 ms |
| 6 | 4.32, 4.40 | 2.71, 2.78 | 1.59x, 1.58x | 0.052 ms |

In the blocks, hoisting changes only the baby steps of a matvec. The phases that hold them moved by the expected amount,
two runs per side, with a spread of 0.8 ms or less:

| Phase | Not hoisted, ms | Hoisted, ms | Saved |
| :-- | :-- | :-- | --: |
| Mamba norm + in_proj | 52.5, 52.8 | 49.5, 49.6 | 3.1 ms |
| Mamba out (out_proj and its refresh) | 77.7, 77.7 | 77.2, 77.3 | 0.4 ms |
| Attention project (q, k, v) | 73.5, 74.3 | 70.7, 70.8 | 3.2 ms |
| Attention finalize (o_proj) | 42.1, 42.3 | 38.8, 38.9 | 3.4 ms |

That is 0.07 s per token from the 21 Mamba layers and 0.03 s from the 4 attention layers (measured). The MLP has no
phase timer. At about 3 ms per matvec, its 2 matvecs would save about 0.1 s over 17 layers (inferred). The total is
about 0.2 s of a 12.7 s token, 1.6%.

The block totals do not resolve that. Mamba's activation phase took 106 to 160 ms in four processes with identical op
counts, and the MLP took 158 to 196 ms. Attention, which has no degree-127 activation, stayed within 7 ms. The spread is
likely the activations' host-side work (inferred from the code, not profiled). `Ops::cheb_split` copies and rebuilds
per-slot coefficient vectors, 128 vectors of 32,768 doubles for degree 127, at every level of its recursion. That is
about 200 MB of host copies per series, and the results are then encoded from pageable memory. That host work does not
depend on hoisting.

## Fused giant steps

Since `0c38bc1a`, the verifier builds each giant step through `ws5::Jit` (`gpu/ws5_jit.hpp`), which existed only for
HEonGPU. So the first port no longer built against `0b11d48c`. `session/ws5_jit.cu` now implements `Jit` on Cheddar:

- The weights stay on the device in bf16 with their slot maps. A giant step gathers its diagonals there with the
  verifier's `diag_value`.
- Encoding uses the session's GPU encoder, batched: one scatter kernel, one residue kernel and the single-message
  cuFFT plan for each diagonal, then Cheddar's NTT for each diagonal into one buffer.
- `ElementWiseHandler::PAccum` multiplies and sums the step's products in one pass. `PAccum` is the kernel behind
  Cheddar's own `Ct x Pt` product, so the result equals `multiply_plain` plus `add` mod every prime.
- `jit_check` compares the gathered values, the plaintext words against `Backend::encode` of the same values from host
  memory, and the fused step against the unfused one. Every run found 0 differences.

This is most of the gain over the first port. With the same op counts, Mamba's norm and in_proj went from 102 to 52 ms,
attention's projections from 123 to 74 ms, its o_proj from 85 to 42 ms, and the MLP from 264 to 158-196 ms. A
block's products now take 23 ms (Mamba, 5,120 diagonals), 27 ms (MLP, 6,144) and 34 ms (attention, 8,192).

When the diagonals are not pre-encoded, encoding is the cost. In the 42-layer run every diagonal is encoded just in
time, 244,736 per token. Encoding them one at a time took 8.99 s per token. The batch takes 7.57 s, or 31 µs per
diagonal, against HEonGPU's 19.4 µs. Each diagonal still runs its own N-point complex FFT and its own NTT. A batched FFT
plan could round differently from the single-message plan that `Backend::encode` uses, so `jit_check` would no longer
match word for word. That was not tried.

## P3 on Cheddar

**Layer 12 alone** (`receipt_cheddar-p3-attn-hoisted.json`). It takes 0.342 s with 7 bootstraps, against 1.006 s on
HEonGPU. Phases, Cheddar vs HEonGPU: project 72 / 237 ms, scores 17 / 55, the five squaring stages 186 / 495, finalize
67 / 218. A bootstrap takes 18.9 ms against 59.9. Hoisting saves 3 ms each in project and finalize (0.352 s without
it). Every stage keeps 3 levels on Cheddar's 15-level chain, where HEonGPU's 14 levels leave 2.

**42 layers** (`receipt_cheddar-hoisted-p3-gpu.json`, tag `cheddar-hoisted-p3-42layer`). The two repeats took 23.31 and
23.17 s. By layer type, in seconds per token:

| | Layers | Eval | Just-in-time encode | Fused products | Bootstraps |
| :-- | --: | --: | --: | --: | --: |
| Mamba | 21 | 12.58 (HEonGPU 24.07) | 3.38 (2.12) | 0.47 (0.55) | 1.99 (6.66) |
| MLP | 17 | 8.04 (10.22) | 3.20 (2.02) | 0.43 (0.52) | 0.64 (2.05) |
| Attention | 4 | 2.51 (4.32) | 0.99 (0.62) | 0.13 (0.16) | 0.61 (1.93) |

There are 170 bootstraps per token on both libraries. The state refresh for all 21 Mamba layers (630 bootstraps)
takes 12.65 s per event, against 39.48 s on HEonGPU. It serves 10 tokens, against 9. Device memory in use was 40.4 GiB
after key generation and 46.9 GiB after the online passes, of 79.2 GiB, including 5.9 GiB of bf16 weights. Cheddar's
pool does not report a peak.

Encrypting the carried states took 20.3 s, against 0.8 s on HEonGPU. That step stands in for state the server already
holds encrypted, and it runs before the timed interval. Cheddar's `UserInterface` encryption is test-only code.

## Precision

Cheddar's per-layer rel L2 in the P3 42-layer run is a median 1.68x HEonGPU's (1.04x to 2.72x). Layers 8 to 27 and 39
to 41 fail the per-block rule, with rel L2 between 1.0e-4 and 2.1e-4. The four that also fail on HEonGPU (10, 39, 40,
41) fail in exact arithmetic too. From layer 28 the errors shrink relative to the residual stream, and layer 41 ends
within 5% of the float32 floor. The first port's P2 stack showed a similar ratio, 1.4x to 2.6x HEonGPU's at layers 0-3.

The bootstraps are not the cause. After the cubic correction, Cheddar's bootstrap errs by 1.6e-7 at 0.8 and HEonGPU's
by 1.8e-7. Rotations are the measured difference. The verifier's self-check finds a rotation error
of 1.43e-8 on Cheddar and 5.75e-9 on HEonGPU, 2.5x. Staged attention divides by row sums as small as 1/26, so it
amplifies this most. Layer 12 alone has 5.7x HEonGPU's error. The likely source is the key switching of the l18 chain
(dnum 6, 9 auxiliary primes of about 31 bits, log P 279, against HEonGPU's 5 primes of 60 bits, log P 300). That is
inferred, not measured.

## Next levers

- **Just-in-time encoding, 7.6 s of the 23.2 s token.** A half-size special FFT for real slots, as HEonGPU's encoder
  uses, or one batched FFT plan shared by `Backend::encode` and the batch.
- **Host-side Chebyshev coefficients, up to 54 ms per Mamba or MLP layer.** `cheb_split` rebuilds its per-slot
  coefficient vectors on every call. They are constants of the block, so setup could split and encode them once.
- **Precision.** A chain with a larger special modulus, or 64-bit words, to bring rotation noise to HEonGPU's level.

## What changed

- `session/heongpu/heongpu.hpp`: `rotate_hoisted` and its setup check, `CHEDDAR_HOIST`, and `encode_slots`, which
  encodes from host or device memory.
- `session/ws5_jit.cu`: new. `ws5::Jit` on Cheddar, with fused `PAccum` giant steps and batched encoding.
- `session/gpu_encode.cu`: `coefficients_batch`, and copies from device memory.
- `cheddar_bench.cpp`: times 31 baby steps one by one and hoisted.
- `modal_cheddar.py`: ships `gpu/ws5_jit.hpp`. `--variants` runs one spec several times in one container, each with
  its own environment and tag.
- `hoist_summary.py`: new. It writes `gpu_summary_cheddar_hoisted.json`.

## Runs and spend

Strictly one H100 container at a time.

| Run | H100 container | Result |
| :-- | --: | :-- |
| Bench, h192 chain only | 42 s | first bench run |
| P2 blocks 0, 1, 12: not hoisted, hoisted, not hoisted, hoisted | 287 s | the four `receipt_cheddar-p2-blocks-h192-*.json` |
| P3 layer 12: hoisted, not hoisted | 104 s | `receipt_cheddar-p3-attn-*.json` |
| P3 42 layers, one diagonal at a time | 259 s | 24.19 s/token; superseded by the batched run |
| P2 stack 0-3: hoisted, not hoisted | 153 s | superseded by the run on the final code |
| P3 42 layers, batched encoding | 265 s | `receipt_cheddar-hoisted-p3-gpu.json` |
| P2 stack 0-3 on the final code: hoisted, not hoisted | 174 s | `receipt_cheddar-p2-stack-h192-*.json` |
| Bench on the committed code | 45 s | `cheddar_primitives_hoisted_h100.json` |

The block and layer-12 receipts ran before batched encoding. Their online passes used only pre-encoded diagonals, which
`Jit::encode` builds through the unchanged `encode_slots`. Their `jit_check` ran the earlier per-diagonal encoder, also
with 0 differences. `modal billing report --for today` gives **$1.94** for the 8 `ws5-cheddar` apps at 17:30 UTC,
image builds included. `modal app list` showed none of them running afterwards.

	modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::bench --params bootparam_40_l18_stc_first_h192.json \
		--out competition/fhe_nemotron/results/ckks/cheddar_primitives_hoisted_h100.json
	modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::verify --params bootparam_40_l18_stc_first_h192.json \
		--variants "nohoist:CHEDDAR_HOIST=0;hoisted:CHEDDAR_HOIST=1;nohoist2:CHEDDAR_HOIST=0;hoisted2:CHEDDAR_HOIST=1" \
		--spec "--layers 0,1,12 --attn-decode --model mbdalpha/nemotron-3-nano-4b-fhe \
		--revision 028bf61efe95ac2543b7d01eaa7e7c9d4381da48 --online-repeats 3 --boot-preset slim --correct-sites gated,cubic \
		--fixtures-from /fix/final-p2-blocks-gpu/fixtures_final-p2-blocks-gpu --tag cheddar-p2-blocks-h192"
	modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::verify --params bootparam_40_l18_stc_first_h192.json \
		--spec "--layers 0,1,...,41 --stack --attn-decode --compact-weights --model mbdalpha/nemotron-3-nano-4b-fhe \
		--revision 028bf61efe95ac2543b7d01eaa7e7c9d4381da48 --online-repeats 2 --boot-preset slim --correct-sites gated,cubic \
		--cache-gb 0 --fixtures-from /fix/final-p3-42layer-gpu/fixtures_final-p3-42layer-gpu --tag cheddar-hoisted-p3-42layer"
	uvx --with numpy python competition/fhe_nemotron/ckks_verify/cheddar/hoist_summary.py

Layer 12 alone uses `--layers 12 --attn-decode --compact-weights` with `--fixtures-from
/fix/final-p3-attn-gpu/fixtures_final-p3-attn-gpu`. The stack uses `--layers 0,1,2,3 --stack --fixtures-from
/fix/final-p2-stack-gpu/fixtures_final-p2-stack-gpu`. The `--layers` list is not read when `--fixtures-from` is given.
The 42-layer receipt was saved as `receipt_cheddar-hoisted-p3-gpu.json`.

## First port (`c00d8a8d`): submitted P2 circuit on Cheddar

The rest of this page is the first port's report, unchanged except for heading levels. Its 42-layer section calls
hoisting untried because the ModUp helpers were protected. They are public (see "Hoisted rotations" above).


The HEonGPU verifier's Nemotron circuits now run on Cheddar, unchanged. At HEonGPU's own secret setting (sparse
secret, Hamming weight 192, log PQ 1742 vs HEonGPU's 1744), the circuits pass the CKKS check. Layer-0 Mamba-2, layer-1
MLP, layer-12 decode attention and the 4-layer encrypted stack all stay below 1e-4 max abs error against the PyTorch
student. The 42-layer arithmetic sum is **16.2 s/token** online, or **17.4 s** with the SSM state refresh. HEonGPU gives
31.7 / 36.0 s, so Cheddar is 1.96x / 2.07x faster. The circuit is the same: every block does the same bootstraps,
rotations and products as on HEonGPU.

Cheddar's own 128-bit parameters use a dense secret (weight 32768). That is a stronger setting than the HEonGPU
baseline, and it makes every rescale and key switch 13x noisier. Under it, the MLP and attention blocks pass, but
Mamba's max abs error ranged from 3.9e-5 to 1.4e-4 over five runs (one failed). Layer 2 of the 4-layer stack exceeded
1e-4 in both dense runs (1.8e-4 and 2.5e-4). The dense secret costs no time. It only costs precision, and parity at
1e-4 under it would need a circuit with more headroom (see "Precision").

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, circuit
`results/full/p2-fhe-circuit-config.json`. The fixtures are the ones the HEonGPU receipts used, read from the
`ws5-ckks-fixtures` volume (`/fix/final-p2-blocks-gpu`, `/fix/final-p2-stack-gpu`), so both libraries see the same
inputs and references. Pass rule, prompt and decode context are unchanged from `FINAL_MODEL_H100.md`.

### How the port works

Cheddar: `scale-snu/cheddar-fhe` @ `ddca3f3ce0032158dc9067d5a7f5ebb4f73adf4a` (v1.1.0, MIT), built for sm_90 on
`nvidia/cuda:12.8.1-devel-ubuntu24.04`. It builds cleanly (47 s).

`ckks_verify/cheddar/session/heongpu/heongpu.hpp` implements the slice of HEonGPU's session API that
`gpu/ws5_gpu_verify.cpp` calls, on Cheddar. It replaces `<heongpu/heongpu.hpp>` through the include path, as
`gpu/plaintext` does for the CPU stand-in, so the verifier is the same source file. Its only edits are hooks for the
library name, the backend details and the preset's real level count. Its HEonGPU build still compiles (checked
against the stand-in). Notes on the adapter:

- Levels: `levels_left = level - input level`. StC-first bootstrapping takes its input at level 3, as HEonGPU slim
  does. Cheddar keeps one exact scale per level, so mismatched operands meet at the lower level through `LevelDown`.
- `multiply_plain` leaves its product unrescaled, as HEonGPU does, so a matvec rescales once per giant step.
- Encoding runs on the GPU (`session/gpu_encode.cu`: one cuFFT plus a residue kernel, then Cheddar's NTT). Cheddar's
  encoder converts every coefficient through GMP on the host and takes 65 ms per plaintext, against 0.08 ms on the GPU.
  Decryption also runs on the GPU: an INTT, a 3-prime CRT and an inverse FFT, at the ciphertext's own level. Cheddar's
  decoder is O(slots x primes^2) in GMP, and stepping down to level 0 first adds 4e-7 of rescale noise. Both are
  checked against Cheddar's own encoder and decoder at startup (3e-10 and 5e-10 max abs).
- Bootstraps replay one CUDA Graph capture of `Boot` (18.8 ms vs 20.7 ms). It is checked against a plain bootstrap at
  startup. The verifier makes rotation keys on first use, and Cheddar regenerates a bootstrap key at a higher level
  when the circuit asks for it. That frees the buffers the graph reads, so the adapter captures again after any such
  regeneration. The first version did not, and every block decrypted to garbage (errors of 1e12 to 1e17).
- Pre-encoded weight diagonals use exact-size `cudaMalloc`. Cheddar's RMM binning pool rounds every block up to a size
  class and never returns it. The verifier sizes each run's diagonal budget from free device memory, so the pool
  shrank that budget from 26.8 to 17.7 GiB over three blocks, and attention encoded 2,129 diagonals online.
- Cheddar keeps its constant memory (degree, alpha, L) per process, so the bench runs each parameter set in its own
  process.

### Parameter chains

All are N = 2^16 with 32-bit words and scale 2^40. Key generation and encryption use Cheddar's test-only
`UserInterface`; the verifier measures the server side.

| Chain (`ckks_verify/cheddar/params`, or Cheddar's) | Bootstrapping | Usable levels | dnum | log PQ | Secret weight |
| :-- | :-- | --: | --: | --: | --: |
| `bootparam_40_l18_stc_first.json` (default slim) | StC-first, ratio 2^10 | 15 | 6 | 1742.3 | 32768 (dense) |
| `bootparam_40_l18_stc_first_h192.json` | same chain | 15 | 6 | 1742.3 | 192 |
| `bootparam_40_stc_first.json` | StC-first, ratio 2^10 | 13 | 4 | 1745.4 | 32768 |
| Cheddar `bootparam_35_stc_first.json` | StC-first, scale 2^35 | 16 | 4 | 1771.1 | 32768 |
| Cheddar `bootparam_40.json` | CtS-first, ratio 2^5 | 13 | 4 | 1745.4 | 32768 |
| HEonGPU slim(14) (baseline) | StC-first, ratio 2^10 | 14 | 5 special primes | 1744 | 192 |

The l18 chain comes from Cheddar's generator (`tools/generate_parameters.py --log-scale 40 --normal-level 18 --dnum
6`). It is converted to StC-first with `tools/detail/evalmod_coeffs.py continuous --log-message-ratio 10
--max-rounding-int 15 --degree 30`. That procedure reproduces Cheddar's own StC-first preset bit for bit. The circuits
need it: on the 13-level chain the stack ran out of levels at layer 2. The HEonGPU row is from its source at
`62fa9b92` (`slot_to_coeff_first`): Q = 60 + 17 x 40 + 8 x 60 + 4 x 56 = 1444 bits, P = 5 x 60 = 300, weight 192.
HEonGPU's sec128 check compares log PQ with the HE standard's dense ternary bound. The h192 chain matches it in
weight and modulus. Neither has been run through the lattice estimator here. The receipts' `backend.details.
security_basis` calls every chain "Cheddar's 128-bit parameter chain". That label is wrong for the h192 receipts, and
the adapter now writes a neutral one (log PQ and secret weights only).

### Stage 1: primitives

`cheddar_primitives_h100.json` (cheddar_bench.cpp, one H100, medians of 20; bootstrap 10 after 3 warm-ups, input at
level 3, plain `Boot`). Cheddar ops are timed at the top of the chain (level 18 for l18), HEonGPU's at level 12 of its
regular chain (`gpu_primitives_h100.json`). HEonGPU's slim bootstrap figures come from its P2 receipt's self-check.

| ms | Cheddar l18 h192 | Cheddar l18 dense | Cheddar 13-level | HEonGPU |
| :-- | --: | --: | --: | --: |
| Bootstrap | 20.7 (18.8 graph) | 20.7 (18.8) | 16.1 (14.5) | 59.8 slim |
| Rotate | 0.265 | 0.263 | 0.228 | 0.555 |
| Rotate, level 6 | 0.144 | 0.152 | 0.120 | |
| Ct x ct, relinearize, rescale | 0.246 | 0.245 | 0.219 | 0.647 |
| Pt x ct | 0.023 | 0.023 | 0.023 | 0.015 |
| Pt x ct, rescale | 0.091 | 0.089 | 0.083 | 0.105 |
| Encode (GPU) | 0.078 | 0.076 | 0.073 | 0.137 |

| max abs error | l18 h192 | l18 dense | Cheddar 2^35 | HEonGPU slim |
| :-- | --: | --: | --: | --: |
| Bootstrap at abs(m) <= 0.8 | 3.4e-6 | 3.7e-6 | 1.5e-5 | 3.3e-6 |
| After the cubic correction | 1.6e-7 | 6.5e-7 | 1.9e-5 | 1.7e-7 |
| Pt x ct + rescale | 1.1e-8 | 1.4e-7 | 2.8e-6 | |
| Rotate | 1.7e-8 | 2.2e-7 | 7.4e-6 | |

The raw bootstrap error is EvalMod's sine, (r / 2 pi) sin(2 pi m / r) at ratio r = 2^10, the same as HEonGPU's. The
verifier's cubic pre-correction removes it, as on HEonGPU, so no extra correction step is needed. Gate: below 1e-4.
The 2^35 preset fails on noise, and CtS-first at ratio 2^5 fails on its 3.3e-3 sine error (it would need a corrected
refresh at every site). The 15-level chain costs 28% on bootstrap and 15% on rotations against the 13-level one (6 key
switching digits and 2 more levels). Keys: 6.6 GiB after setup (103 keys), 165 MiB per rotation key at level 18.

### Stage 2: blocks

`receipt_cheddar-p2-blocks-h192-gpu.json` (h192) and `receipt_cheddar-p2-blocks-gpu.json` (dense, plus one more pass
with every refresh site corrected), against `receipt_final-p2-blocks-gpu.json`. Online is the last of three passes,
with every diagonal pre-encoded (0 online encodes). The last two passes agree within 1%; each run's first MLP pass is 4
to 10% slower.

| Block | Cheddar h192 max abs (rel L2) | online s | Cheddar dense max abs | HEonGPU max abs | HEonGPU online s |
| :-- | :-- | --: | :-- | :-- | --: |
| Mamba-2 layer 0 | 5.4e-6 (6.6e-5) | 0.483 | 4.5e-5 (6.9e-4) | 1.6e-6 | 1.011 |
| MLP layer 1 | 6.5e-6 (8.4e-5) | 0.264 | 1.4e-5 | 6.2e-6 | 0.428 |
| Attention layer 12 | 1.4e-6 (6.3e-7) | 0.380 | 3.3e-6 | 2.6e-6 | 0.792 |

Per block, Cheddar is 2.09x (Mamba), 1.62x (MLP) and 2.08x (attention) faster. Bootstraps per block are 4/1/1 and
rotations 603/235/635, the same as HEonGPU. Mamba phases (ms, Cheddar vs HEonGPU): norm + in_proj 102 / 151,
activations 155 / 304, scan 131 / 360, out 90 / 191. The MLP gains least because its time is plaintext products,
where Cheddar is no faster (0.023 vs 0.015 ms each). SSM state, layer 0 (h192): max abs 1.3e-3 at rel L2 2.5e-6
(HEonGPU 4.0e-4 / 9.1e-7). It passes on rel L2, as in every earlier receipt. One state refresh event (30 ciphertexts)
takes 0.61 s against 1.87 s, and serves 10 tokens (15 levels) against 9.

### Stack 0-3

`receipt_cheddar-p2-stack-h192-gpu.json`, `receipt_cheddar-p2-stack-gpu.json`, against
`receipt_final-p2-stack-gpu.json`. One encrypted token runs through four layers and is never decrypted between them.
There are 13 bootstraps in each library.

| Layer | Cheddar h192 | Cheddar dense | HEonGPU |
| :-- | --: | --: | --: |
| 0 Mamba | 3.9e-6 | 3.8e-5 | 1.5e-6 |
| 1 MLP | 7.2e-6 | 3.9e-5 | 5.3e-6 |
| 2 Mamba | 2.9e-5 | **1.8e-4** | 1.1e-5 |
| 3 MLP | 2.9e-5 | 9.7e-5 | 1.3e-5 |
| online total | 3.08 s | 3.60 s | 4.70 s |

The h192 stack passed in two runs (final layer 1.6e-5, then 2.9e-5). The dense stack's final layer passed in this run
(9.7e-5) and failed in the previous one (2.0e-4), so the dense receipt's `passed: true` is luck, not parity. Its layer
2 failed both times. The stack's diagonals do not fit in VRAM next to the keys, so each layer after the first encodes
4,096 diagonals online. Those encodes dominate the stack time, and it varied from 3.1 to 5.2 s between containers for
the same work. The 42-layer sum below uses the block latencies, where every diagonal is pre-encoded, as the HEonGPU
sum did.

### 42 layers

`gpu_summary_cheddar.json` is an arithmetic sum of measured per-layer latencies (21 Mamba + 17 MLP + 4 attention),
not a measured 42-layer run:

| Config | Mamba / MLP / attn online, s | 42-layer s/token | + state refresh | Speedup | Bootstraps/token (+ refresh) |
| :-- | :-- | --: | --: | --: | :-- |
| HEonGPU P2 (648e533c) | 1.011 / 0.428 / 0.792 | 31.7 | 36.0 | 1.00x | 105 (175) |
| **Cheddar P2, h192** | 0.483 / 0.264 / 0.380 | **16.2** | **17.4** | **1.96x / 2.07x** | 105 (168) |
| Cheddar P2, dense | 0.492 / 0.268 / 0.383 | 16.4 | 17.7 | 1.93x / 2.04x | 105 (168) |

This misses the 10 to 15 s/token target by 1.2 s. Bootstraps are now 15% of a Mamba block (77 of 483 ms). The rest is
matvecs, rotations and the degree-127 Chebyshev series, where Cheddar's gain is 1.5 to 2.4x. Untried levers:
hoisted baby-step rotations (Cheddar exposes `MultKeyNoModDown`, but the ModUp helpers it needs are protected),
Cheddar's fused BSGS `HoistHandler` for the matvecs (it compiles plaintexts through the host encoder, so its
plaintexts would need the GPU encoder), and the 13-level chain once the stack's level budget fits it. In an earlier
run on this branch, the 13-level chain's blocks took 0.417 / 0.244 / 0.325 s, which sums to 14.2 s/token. That
receipt is not kept because the chain cannot run the stack.

### Precision under the dense secret

Per-op noise is 13x higher with the dense secret (Stage 1: 1.4e-7 vs 1.1e-8). That is the sqrt(32768 / 192) = 13.1
expected from rescale and key-switch rounding against the secret's norm. Correcting every refresh site does not
reduce Mamba's error (3.8e-5 corrected vs 4.5e-5 at rel L2 6.6e-4 vs 6.9e-4), so bootstraps are not the cause. Mamba
amplifies absolute noise most: state values reach 724, and the refreshed scan inputs are scaled up by 2^k after their
bootstrap. Passing at 1e-4 under the dense secret would need that headroom back, from a higher scale (more modulus, so
fewer levels within log PQ 1772) or a circuit that keeps the state at a better-conditioned scale. The h192 runs show
the library itself is not the limit.

### Runs and spend

Strictly one H100 container at a time (`[ledger]` wall times). Primitives: 104, 114 and 175 s (only the last is kept).
Verify: 14 runs of 5 to 118 s. The four kept receipts are the last four. The others failed (the missing torch import,
the graph bug, the 13-level stack out of levels) or came from earlier code (the 13-level chain, the first decryption,
the pooled diagonals). Modal billed **$2.20** for app `ws5-cheddar` (`modal billing report --for today`), image
builds included. A last one-preset bench (42 s of H100, about $0.06, output not kept) checked that the final adapter
sources build and pass their startup checks after the comment and label edits. `modal app list` showed none of these
apps running afterwards.

	modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::bench \
		--params bootparam_40_l18_stc_first.json,bootparam_40_l18_stc_first_h192.json,bootparam_40_stc_first.json,bootparam_35_stc_first.json,bootparam_40.json
	modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::verify --params bootparam_40_l18_stc_first_h192.json \
		--spec "--layers 0,1,12 --attn-decode --model mbdalpha/nemotron-3-nano-4b-fhe \
		--revision 028bf61efe95ac2543b7d01eaa7e7c9d4381da48 --online-repeats 3 --boot-preset slim --correct-sites gated,cubic \
		--fixtures-from /fix/final-p2-blocks-gpu/fixtures_final-p2-blocks-gpu --tag cheddar-p2-blocks-h192-gpu"

The stack runs use `--layers 0,1,2,3 --stack --fixtures-from /fix/final-p2-stack-gpu/fixtures_final-p2-stack-gpu`.
The dense runs drop `--params`, which picks the default slim chain, and the dense blocks use `--correct-sites
"gated,cubic;all"`. Regenerate the summary with

	python verify_ckks_blocks.py summarize-gpu --baseline heongpu_p2 --out results/ckks/gpu_summary_cheddar.json \
		--config heongpu_p2=results/ckks/receipt_final-p2-blocks-gpu.json --commit heongpu_p2=648e533c \
		--config cheddar_p2_h192=results/ckks/receipt_cheddar-p2-blocks-h192-gpu.json \
		--config cheddar_p2_dense=results/ckks/receipt_cheddar-p2-blocks-gpu.json \
		--stack heongpu_p2=results/ckks/receipt_final-p2-stack-gpu.json \
		--stack cheddar_p2_h192=results/ckks/receipt_cheddar-p2-stack-h192-gpu.json \
		--stack cheddar_p2_dense=results/ckks/receipt_cheddar-p2-stack-gpu.json
