# All 42 layers of the submitted checkpoint, encrypted, on one H100 (HEonGPU), 2026-12-10

One token runs through all 42 layers of `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`
under its P2 circuit (`results/full/p2-fhe-circuit-config.json`, sha256 `4de5848f...`). That is 21 Mamba-2, 17 MLP and
4 decode-attention layers, on CKKS ciphertexts, on one H100 80GB, never decrypted between layers. This is a measured
run, not a sum of per-layer times.

| | measured |
| :-- | --: |
| 42-layer latency, one wall-clock interval | **35.8 s/token (0.028 tok/s)**; first repeat 35.0 s |
| SSM state refresh, all 21 Mamba layers (630 bootstraps) | 39.5 s per event, every 9 tokens: +4.4 s/token |
| Latency with the state refresh amortized | **40.2 s/token (0.025 tok/s)** |
| HEonGPU pool in use, peak (sampled after every product and giant step) | 42.0 GiB |
| Weights resident on the GPU (84 matrices, all bf16) + just-in-time buffers | 5.9 + 0.6 GiB |
| Peak in use, total (pool peak + weights + buffers) | **48.5 GiB** |
| Device memory held at the end (pool reservation with its growth, weights, buffers) | 64.3 of 79.2 GiB |
| Bootstraps per token | 146 (+630 per state refresh event) |
| Diagonals encoded just in time per token | 244,736 |
| Layer-41 output vs PyTorch, rel L2 / max abs (ref max abs 646) | 1.79e-4 / 3.3e-2 |
| Next token, decrypted vs PyTorch | **top-1 equal (`<\|im_end\|>`), top-5 equal in order**, KL 1.4e-8 |

Receipt: `receipt_final-p2-42layer-gpu.json` (267 KB). Exact-arithmetic run of the same code on the same fixtures:
`receipt_final-p2-42layer-plaintext.json`.

## How the weights fit

Pre-encoded diagonals for 42 layers need about 0.95 TiB, so the 4-layer stack before this one encoded 12,855 diagonals
on the host and shipped them to the GPU. Now every weight matrix stays on the GPU as the checkpoint's raw bf16 tensor,
5.9 GiB for all 84. The export checks that every weight round-trips through bf16 exactly. Each matrix carries
per-slot maps that fold its baby-step giant-step layout, its row placement, its refresh scales and the norm gain
(`ws5_jit.hpp`, `diag_value`). A matvec runs one giant step at a time (`ws5_jit.cu`):

1. A kernel gathers the step's 64 (or 32) diagonals from the bf16 weights.
2. HEonGPU's special inverse FFT, a copy of its conversion kernel, and its RNS NTT encode them as one batch, at the
   baby steps' level only. HEonGPU's own encoder fills all 30 limbs of the chain and then drops to 7-9.
3. One fused kernel multiplies and sums them with the baby steps, with HEonGPU's modular multiply and add in the order
   `multiply_plain` and `add` apply them.

No encoded diagonal outlives its giant step, and nothing per diagonal crosses PCIe.

Before the first pass, `jit_check` compares one giant step of layer 0's `in_proj` at two depths with HEonGPU's own
path. It covers 4,194,304 diagonal values against the host formula, 125,829,120 plaintext words against HEonGPU's
encoder, and 3,932,160 ciphertext words against `multiply_plain` and `add`. All were equal. The run aborts on any
mismatch, so the just-in-time path computes HEonGPU's exact words.

Measured per token, from CUDA events: just-in-time encoding takes 4.2 s (17 µs per diagonal) and the fused
multiply-and-sum 1.0 s (4 µs per diagonal).

Carried state is held at the level it is consumed at, and released when the next one replaces it.
- A pass first encrypts every layer's state: Mamba conv and SSM states, and attention's 25-token key/value cache. This
  is the server's state from earlier tokens and is not timed (0.97 s).
- Each state is dropped to the level its consuming product takes. Mod-drop is exact, and that product would drop it
  anyway.
- A Mamba layer releases each old SSM ciphertext once the new one is formed.
- Attention appends the new key and value to its cache in place.

## Explaining 35.8 s

Per token: 146 bootstraps take 8.8 s, just-in-time encoding 4.2 s, the fused products 1.0 s, and rotations,
ciphertext products and the degree-127 series the other 21.7 s. Per layer: Mamba 1.08 s, MLP 0.57 s, attention 0.87 s.
Their sum, 21 x 1.08 + 17 x 0.57 + 4 x 0.87 = 35.78 s, is the wall-clock interval to 0.05 s.

The earlier 31.7 s/token was a sum of per-block latencies with every diagonal pre-encoded and every block starting from
a fresh encryption. Two things separate it from this run:
- **Input refreshes (measured).** Each stack layer after the first refreshes its input for its norm: 41 bootstraps,
  2.5 s.
- **Just-in-time cost (inferred).** Encoding plus fused products costs about 6 µs per diagonal more than the
  pre-encoded unfused products. Mamba's norm + `in_proj` phase is 234 ms here, with its input refresh (60 ms), against
  151 ms pre-encoded in `receipt_final-p2-blocks-gpu.json`. That comes to about 1.4 s per token.

31.7 + 2.5 + 1.4 = 35.6 s.

## Parity across all 42 layers

The PyTorch reference is the stack's (`export_ckks_blocks --stack --student-context`). Each layer's input is the
previous layer's chained output for the encrypted token. The earlier tokens are the circuit's own student's hidden
states (P2, exact ops in plaintext, as `eval_fhe` runs it), and they build the Mamba states and the key/value cache
that are encrypted as carried state. All ops are polynomial. Decode attention refits its shift, exp domain and 1/Z on
the decode row, as in every earlier receipt.

| Layer | Type | eval s | bootstraps | JIT diagonals | JIT encode + MAC ms | max abs | ref max abs | rel L2 (H100) | rel L2 (exact stand-in) | passes |
| --: | :-- | --: | --: | --: | :-- | --: | --: | --: | --: | :-- |
| 0 | mamba | 1.03 | 4 | 5120 | 101 + 26 | 2.32e-06 | 0.37 | 2.40e-05 | 5.89e-06 | yes |
| 1 | mlp | 0.58 | 2 | 6144 | 119 + 30 | 1.00e-05 | 0.379 | 9.34e-05 | 9.11e-05 | yes |
| 2 | mamba | 1.09 | 5 | 5120 | 101 + 26 | 1.26e-05 | 0.849 | 6.43e-05 | 5.94e-05 | yes |
| 3 | mlp | 0.57 | 2 | 6144 | 119 + 30 | 1.38e-05 | 0.8 | 1.18e-04 | 1.16e-04 | yes |
| 4 | mamba | 1.09 | 5 | 5120 | 101 + 26 | 1.71e-05 | 1.39 | 8.59e-05 | 8.20e-05 | yes |
| 5 | mlp | 0.57 | 2 | 6144 | 119 + 30 | 1.93e-05 | 0.927 | 1.01e-04 | 9.63e-05 | yes |
| 6 | mamba | 1.09 | 5 | 5120 | 101 + 26 | 3.21e-05 | 1.55 | 7.13e-05 | 6.53e-05 | yes |
| 7 | mamba | 1.11 | 5 | 5120 | 101 + 26 | 3.15e-05 | 2.98 | 5.49e-05 | 4.91e-05 | yes |
| 8 | mlp | 0.58 | 2 | 6144 | 119 + 30 | 5.31e-05 | 2.4 | 9.84e-05 | 9.48e-05 | yes |
| 9 | mamba | 1.10 | 5 | 5120 | 101 + 26 | 6.55e-05 | 3.83 | 7.90e-05 | 7.60e-05 | yes |
| 10 | mlp | 0.58 | 2 | 6144 | 119 + 30 | 1.10e-04 | 4.7 | 1.26e-04 | 1.25e-04 | no |
| 11 | mamba | 1.10 | 5 | 5120 | 101 + 26 | 1.79e-04 | 13.7 | 7.87e-05 | 7.76e-05 | yes |
| 12 | attention | 0.89 | 2 | 8192 | 147 + 37 | 1.89e-04 | 12.7 | 7.92e-05 | 7.83e-05 | yes |
| 13 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 2.48e-04 | 10.9 | 8.57e-05 | 8.56e-05 | yes |
| 14 | mamba | 1.09 | 5 | 5120 | 84 + 21 | 2.29e-04 | 11.8 | 8.06e-05 | 7.94e-05 | yes |
| 15 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 2.24e-04 | 14.2 | 7.79e-05 | 7.73e-05 | yes |
| 16 | mamba | 1.08 | 5 | 5120 | 84 + 21 | 8.15e-04 | 23.5 | 9.63e-05 | 6.39e-05 | yes |
| 17 | attention | 0.86 | 2 | 8192 | 130 + 32 | 8.06e-04 | 20 | 9.25e-05 | 6.02e-05 | yes |
| 18 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 9.20e-04 | 19.2 | 9.26e-05 | 6.02e-05 | yes |
| 19 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 8.90e-04 | 22.2 | 8.77e-05 | 5.57e-05 | yes |
| 20 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 8.60e-04 | 29.4 | 8.38e-05 | 5.40e-05 | yes |
| 21 | mamba | 1.08 | 5 | 5120 | 84 + 21 | 8.78e-04 | 36.1 | 7.70e-05 | 4.89e-05 | yes |
| 22 | mlp | 0.57 | 2 | 6144 | 102 + 25 | 9.40e-04 | 45.7 | 7.24e-05 | 4.69e-05 | yes |
| 23 | mamba | 1.08 | 5 | 5120 | 84 + 21 | 1.90e-03 | 64.6 | 6.24e-05 | 3.97e-05 | yes |
| 24 | attention | 0.86 | 2 | 8192 | 130 + 32 | 1.13e-03 | 69.8 | 6.55e-05 | 4.23e-05 | yes |
| 25 | mlp | 0.55 | 2 | 6144 | 102 + 25 | 1.15e-03 | 81.6 | 6.39e-05 | 4.24e-05 | yes |
| 26 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 3.41e-03 | 67.1 | 7.15e-05 | 4.31e-05 | yes |
| 27 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 2.78e-03 | 93.6 | 6.85e-05 | 4.35e-05 | yes |
| 28 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 5.38e-03 | 118 | 6.74e-05 | 4.13e-05 | yes |
| 29 | mlp | 0.55 | 2 | 6144 | 102 + 25 | 4.42e-03 | 137 | 7.11e-05 | 4.96e-05 | yes |
| 30 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 7.62e-03 | 224 | 6.33e-05 | 4.25e-05 | yes |
| 31 | mamba | 1.09 | 5 | 5120 | 84 + 21 | 2.25e-02 | 389 | 6.38e-05 | 3.58e-05 | yes |
| 32 | attention | 0.86 | 2 | 8192 | 130 + 32 | 1.86e-02 | 339 | 6.32e-05 | 3.77e-05 | yes |
| 33 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 5.79e-03 | 355 | 5.66e-05 | 4.14e-05 | yes |
| 34 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 2.80e-03 | 399 | 5.26e-05 | 3.88e-05 | yes |
| 35 | mamba | 1.10 | 5 | 5120 | 84 + 21 | 2.84e-03 | 438 | 5.04e-05 | 3.73e-05 | yes |
| 36 | mamba | 1.08 | 5 | 5120 | 84 + 21 | 3.03e-03 | 561 | 4.56e-05 | 3.35e-05 | yes |
| 37 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 2.99e-03 | 556 | 4.82e-05 | 3.68e-05 | yes |
| 38 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 3.27e-03 | 663 | 4.45e-05 | 3.41e-05 | yes |
| 39 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 1.31e-02 | 633 | 2.04e-04 | 2.01e-04 | no |
| 40 | mamba | 1.07 | 5 | 5120 | 84 + 21 | 1.48e-02 | 971 | 1.57e-04 | 1.55e-04 | no |
| 41 | mlp | 0.56 | 2 | 6144 | 102 + 25 | 3.28e-02 | 646 | 1.79e-04 | 1.78e-04 | no |

The error does not grow across the 42 layers. Rel L2 stays between 4e-5 and 2e-4 while the residual stream grows from
0.37 to 971 in max abs.

CKKS noise is not what limits it. From layer 1 on, every layer's H100 error is within 1.8x of the exact-arithmetic
stand-in's (same code, same fixtures, plaintext slots), from layer 33 on within 1.4x, and on layers 39-41 within 1%.
Layer 0, with the smallest error, is the exception: 2.4e-5 against 5.9e-6. The floor is the float32 PyTorch reference
and the circuit's polynomials.

38 of 42 layers pass the per-block rule (max abs or rel L2 < 1e-4). Layers 10, 39, 40 and 41 miss it in exact
arithmetic too (1.25e-4 to 2.0e-4).

Every Mamba layer's new SSM state is within 9.2e-5 rel L2 of PyTorch's, before and after its refresh.

## Next token

The client decrypts the layer-41 output and applies the circuit's polynomial final norm (Chebyshev series and one
Newton step, as the circuit evaluates norms) and `lm_head` in float64. The same head applied to PyTorch's layer-41
output reproduces PyTorch's own logits to 5.5e-6.

| | decrypted | PyTorch (the stack's reference) |
| :-- | :-- | :-- |
| top-1 | `<\|im_end\|>` (11) | `<\|im_end\|>` (11), 0.84 logits ahead of ` This` |
| top-5, in order | 11, 2409, 1531, 5646, 1032 | the same |
| logits vs PyTorch | max abs 2.1e-3 (logit max 15.9), rel L2 1.4e-4, KL 1.4e-8 | |

The stock model's top-1 on this prompt is also `<|im_end|>`.

The P2 student's own forward predicts ` This` (14.58). Its next two tokens are ` The` (14.57) and `<|im_end|>`
(14.20). That forward runs attention exactly in plaintext, which P2 keeps exact. The encrypted circuit runs attention as
polynomials on the 4 decode rows, the same in the PyTorch reference, and that reorders this 0.4-logit near-tie. The
difference comes from the polynomial attention, not from encryption. On the stock-context reference (the semantics of
earlier stacks, run in the exact stand-in) the decrypted top-5 also equals PyTorch's in order.

**Correction (same day, `P3_42LAYER_H100.md`).** The attribution above is wrong. The P3 student, whose attention is
polynomial too, predicts the same ` This` (14.58). The gap came from the fixtures' Mamba carried state: the
single-token step in `poly_ops` dropped the plaintext prefix on its 2-D tensors, so the export stepped through
prompt tokens 0-4 with the polynomial conv SiLU and decay instead of the exact ones, 1-33% rel L2 per Mamba block at
the last token. The encrypted run matched that reference, so its parity numbers hold, but the reference was not the
student. Fixed in `poly_ops` (`_single_step_poly_forward`); judged evaluation was unaffected (its prefill runs the
scan, and its decode steps start past the prefix).

## What changed

- **`ws5_jit.hpp`, `ws5_jit.cu`, `plaintext/ws5_jit.cpp` (new).** The device weight store, gather, batched limb-only
  encode, fused multiply-and-sum, and the bit-exact check against HEonGPU. The plaintext stand-in shares the
  `diag_value` formula.
- **`ws5_gpu_verify.cpp`.**
  - Weights are packings of the raw tensors, not folded float64 matrices. The host diagonal builder, the zero-diagonal
    scan and the separate on-the-fly pass are gone.
  - `setup` pre-encodes on the device within `--cache-gb`; this run uses `0`, so everything is just in time.
  - A pass encrypts all carried state first and times the layers as one interval. The state refresh comes after the
    pass.
  - The prime pass runs the real token. An all-zero token drove layer 2's inputs outside the refresh ranges calibrated
    on the real one, which the exact stand-in caught.
  - Attention joins a stack as a decode row.
  - A refreshed stack input is normalized in refresh units, the norm's series times 2^k. The residual stream reaches
    |x| = 975 by layer 41, and x^2 there would leave the CKKS range.
- **`export_ckks_blocks.py`.**
  - `--compact-weights` stores weights in the narrowest exact dtype, 6.3 GB in place of 25 GB.
  - Attention can join a stack.
  - `--student-context` takes the context from the circuit's own student.
  - A stack through layer 41 writes `head.json`: final norm, `lm_head`, and the chain, circuit-student and stock
    logits.
- **`verify_ckks_blocks.py`.** Reads tensor dtypes. Writes a compact stack receipt, with run-level setup and memory
  once and the per-layer JIT timing. Adds `--cache-gb`, `--compact-weights` and `--student-context`, and the
  next-token comparison.

## Caveats

- **One prompt, one token.** The 26-token prompt of every earlier receipt (`export_ckks_blocks.DEFAULT_PROMPT`); the
  decode step of its last token.
- **Calibration on this token.** Refresh ranges come from the PyTorch reference on this token, as in every receipt.
- **State refresh amortization.** 9 tokens per refresh follows `FINAL_MODEL_H100.md` (the state loses one level per
  token). The refresh itself is measured here: 1.88 s per Mamba layer, matching the 1.87 s measured there.
- **Peak memory is a bracket.** 42.0 GiB is the pool's in-use peak sampled after every product and giant step;
  bootstraps' internal temporaries are not sampled. The pool reserves half the free memory at keygen and grows only
  on demand. It held 56.9 GiB at the end, which bounds its peak from above. Weights and buffers live outside it.
- **The P2 student forward differs from the encrypted circuit.** It keeps attention exact. The encrypted circuit
  makes all four decode rows polynomial (see Next token).

## Runs and spend

Strictly one Modal container at a time, in this order. Another agent's `fhe-ws2-runner` container was running on the
workspace at the same time.

| Run | Container | Wall time |
| :-- | :-- | --: |
| Export, stock context (image build caught a CMake newline first) | CPU | 98 s |
| Exact stand-in: stopped by the all-zero prime pass | CPU | 147 s |
| Exact stand-in, stock context | CPU | 208 s |
| Export, `--student-context` | CPU | 99 s |
| Exact stand-in, student context (`receipt_final-p2-42layer-plaintext.json`) | CPU | 248 s |
| **H100 42-layer run** (`receipt_final-p2-42layer-gpu.json`) | H100 | 228 s |

`modal billing report` for the 11:00 UTC hour: $0.54 for these apps ($0.34 of it the H100 run).

	SPEC="--layers 0,1,...,41 --stack --attn-decode --compact-weights --student-context \
		--model mbdalpha/nemotron-3-nano-4b-fhe --revision 028bf61efe95ac2543b7d01eaa7e7c9d4381da48 \
		--fhe-config /cfg/final-p2-fhe-circuit-config.json --tag final-p2-42layer-gpu --online-repeats 2 \
		--boot-preset slim --correct-sites gated,cubic --cache-gb 0"
	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::export --runs "$SPEC"
	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::plaintext \
		--spec "$SPEC --fixtures-from /fix/final-p2-42layer-gpu/fixtures_final-p2-42layer-gpu"
	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::verify \
		--spec "$SPEC --fixtures-from /fix/final-p2-42layer-gpu/fixtures_final-p2-42layer-gpu"
