# Submitted P2 circuit on Cheddar, one H100, 2026-12-10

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

## How the port works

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

## Parameter chains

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

## Stage 1: primitives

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

## Stage 2: blocks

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

## Stack 0-3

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

## 42 layers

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

## Precision under the dense secret

Per-op noise is 13x higher with the dense secret (Stage 1: 1.4e-7 vs 1.1e-8). That is the sqrt(32768 / 192) = 13.1
expected from rescale and key-switch rounding against the secret's norm. Correcting every refresh site does not
reduce Mamba's error (3.8e-5 corrected vs 4.5e-5 at rel L2 6.6e-4 vs 6.9e-4), so bootstraps are not the cause. Mamba
amplifies absolute noise most: state values reach 724, and the refreshed scan inputs are scaled up by 2^k after their
bootstrap. Passing at 1e-4 under the dense secret would need that headroom back, from a higher scale (more modulus, so
fewer levels within log PQ 1772) or a circuit that keeps the state at a better-conditioned scale. The h192 runs show
the library itself is not the limit.

## Runs and spend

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
