# P3 encrypted on one H100: every op polynomial, attention included, 2026-12-10

One token runs through all 42 layers of `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`
under the P3 circuit (`results/final/p3/p3-fhe-circuit-config.json`, sha256 `3d3fbc63...`), on CKKS ciphertexts, on one
H100 80GB, never decrypted between layers. P3 has no exact op: the 4 attention softmaxes run as staged renormalized
squaring with the config's own coefficients. No layer refits anything on the fixture (`exact_op_refit` is null for all
42 layers, `decode_row_fit` is null for the 4 attention layers).

| | measured |
| :-- | --: |
| 42-layer latency, one wall-clock interval | **38.65 s/token**; first repeat 37.85 s |
| SSM state refresh, all 21 Mamba layers (630 bootstraps) | 39.5 s per event, every 9 tokens: +4.4 s/token |
| Latency with the state refresh amortized | **43.0 s/token** |
| Peak in use: HEonGPU pool peak + bf16 weights + just-in-time buffers | **46.6 GiB** (40.0 + 5.9 + 0.6) of 79.2 |
| Bootstraps per token | 170 (P2: 146) |
| Layer 41 vs PyTorch, rel L2 / max abs (ref max abs 635) | 1.92e-4 / 2.8e-2; exact stand-in 1.92e-4 |
| Next token, decrypted | **` This`**, equal to the PyTorch chain and to the P3 student's own forward; top-5 equal to both, in order; KL 1.8e-8 |
| Layer 12 attention alone (stock hidden state in), rel L2 / latency / bootstraps | **4.5e-6** / 1.01 s / 7 |

Receipts: `receipt_final-p3-42layer-gpu.json`, `receipt_final-p3-attn-gpu.json`. The same code in exact arithmetic on the
same fixtures: `receipt_final-p3-42layer-plaintext.json`, `receipt_final-p3-attn-plaintext.json`; the CKKS noise model:
`receipt_final-p3-attn-plaintext-noise.json`.

## Staged attention under CKKS

The circuit is `poly_ops.FHEAttention._staged`. For the decode row, `u = score - score of key 0 - shift_m`, then
`t = g(u) / (a + b n)` with `g ~ exp(u / 32)` (degree 7), then five times `t = t^2`, `z = sum(t)`, `t = t / z`, where `1/z` is a
degree-31 Chebyshev series and two Newton steps. All coefficients, domains and the count scale `a + b n` come from the
config. Key 0's score is subtracted as a ciphertext difference, `q . (k_j - k_0)`, which costs no level.

**One ciphertext per stage.** A ciphertext's 32,768 slots are 4 tiles of 8,192, and each tile holds 64 head blocks of
128 slots. Key `j` of the row sits in tile `j % 4` at slot `j / 4` of each head's block, so the 26 keys of every head fit
in one ciphertext. A stage is one square, one row sum, one series, two Newton steps and one product on that ciphertext,
and one bootstrap. The row sum folds across the 4 tiles (2 rotations) and then over the key slots in both directions
(3 rotations each). The sum is exact on every key slot, because the slots it reaches past the keys are empty. The
key/value cache uses the same grouping, so one product and one 7-rotation fold give 4 keys' scores. Outside the key slots,
the series argument and the Newton constant are fixed to `z = 1`, so no value there leaves a bounded range.

**Levels.** A stage takes 12 of the 14 levels a slim(14) bootstrap gives: square 1, series argument 1, series 5, two
Newton steps 4, the product 1. The cubic pre-correction of the next bootstrap takes the last 2. Every stage ended with
exactly 2 levels left, in the stand-in and on the H100. The weights stay at most 0.5, so they bootstrap with no
pre-scale. The first weights are scaled per head to at most 0.4. Each stage's series argument and coefficients take that
scale back, so the stage computes the config's `t^2 / z` exactly. The last Newton step is left undoubled, which halves
the weights for the bootstrap range at no level. The final weighted sum doubles them back.

**Cost per attention layer in the stack (1.08 s, 8 bootstraps):**

| Phase | ms | bootstraps | what |
| :-- | --: | --: | :-- |
| project | 300 | 2 | input refresh, norm, q, k, v matvec, q, k, v refresh |
| scores | 56 | 0 | 7 key groups: product, fold, mask, move |
| stages | 505 | 5 | 5 squaring stages |
| finalize | 219 | 1 | weights refresh, 7 spreads and value products, o_proj |

P2's polynomial decode row cost 0.87 s with 2 bootstraps, but P2 refit its exp domain and 1/Z on that row. P3's 6
extra bootstraps take 0.38 s, and they are what keeps every divisor in `[1/n, 1]` without a refit.

## Layer 12 alone

Layer 12 runs alone from a fresh encryption of the stock model's hidden state entering it, against the PyTorch P3
student on the same input. On the H100, rel L2 is 4.5e-6 and max abs 1.0e-5 (output max abs 11.7). Exact arithmetic
gives 7.6e-7, and the CKKS noise model 1.1e-5 (8.7e-6 to 9.1e-6 on three other seeds). Latency was 1.01 s in both repeats, with 7 bootstraps of about 61 ms
each (a block run has no input refresh). PyTorch's domain telemetry shows no logit and no stage sum outside its
calibrated domain.

## The 42-layer run

Each layer's input is the previous layer's chained output for the encrypted token. The earlier 25 tokens are the P3
student's own hidden states, and they build the Mamba states and the key/value cache that are encrypted as carried state.

| Layer | Type | eval s | bootstraps | JIT diagonals | JIT encode + MAC ms | max abs | ref max abs | rel L2 (H100) | rel L2 (exact stand-in) | passes |
| --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| 0 | mamba | 1.05 | 4 | 5120 | 101 + 26 | 1.47e-06 | 0.369 | 2.43e-05 | 7.10e-06 | yes |
| 1 | mlp | 0.61 | 2 | 6144 | 119 + 30 | 6.61e-06 | 0.38 | 9.57e-05 | 9.26e-05 | yes |
| 2 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 8.01e-06 | 0.808 | 6.88e-05 | 6.31e-05 | yes |
| 3 | mlp | 0.60 | 2 | 6144 | 119 + 30 | 1.46e-05 | 0.771 | 1.19e-04 | 1.16e-04 | yes |
| 4 | mamba | 1.11 | 5 | 5120 | 101 + 26 | 1.53e-05 | 1.39 | 8.27e-05 | 7.92e-05 | yes |
| 5 | mlp | 0.58 | 2 | 6144 | 119 + 30 | 2.35e-05 | 0.996 | 9.41e-05 | 9.07e-05 | yes |
| 6 | mamba | 1.10 | 5 | 5120 | 101 + 26 | 3.06e-05 | 1.7 | 6.69e-05 | 6.11e-05 | yes |
| 7 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 3.02e-05 | 2.88 | 5.04e-05 | 4.65e-05 | yes |
| 8 | mlp | 0.59 | 2 | 6144 | 119 + 30 | 6.21e-05 | 2.5 | 1.04e-04 | 1.03e-04 | yes |
| 9 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 6.06e-05 | 3.55 | 8.26e-05 | 8.23e-05 | yes |
| 10 | mlp | 0.61 | 2 | 6144 | 119 + 30 | 1.03e-04 | 4.38 | 1.31e-04 | 1.30e-04 | no |
| 11 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 1.24e-04 | 10.7 | 8.70e-05 | 8.57e-05 | yes |
| 12 | attention | 1.08 | 8 | 8192 | 155 + 39 | 1.31e-04 | 10.8 | 8.39e-05 | 8.24e-05 | yes |
| 13 | mlp | 0.60 | 2 | 6144 | 119 + 30 | 1.49e-04 | 10 | 8.85e-05 | 8.79e-05 | yes |
| 14 | mamba | 1.11 | 5 | 5120 | 101 + 26 | 2.06e-04 | 12.1 | 7.82e-05 | 7.56e-05 | yes |
| 15 | mlp | 0.59 | 2 | 6144 | 119 + 30 | 1.94e-04 | 16.7 | 7.29e-05 | 6.96e-05 | yes |
| 16 | mamba | 1.10 | 5 | 5120 | 101 + 26 | 4.66e-04 | 25.8 | 8.67e-05 | 5.79e-05 | yes |
| 17 | attention | 1.08 | 8 | 8192 | 155 + 39 | 4.74e-04 | 22.9 | 8.68e-05 | 5.65e-05 | yes |
| 18 | mlp | 0.58 | 2 | 6144 | 119 + 30 | 4.75e-04 | 21.1 | 8.76e-05 | 5.89e-05 | yes |
| 19 | mamba | 1.11 | 5 | 5120 | 101 + 26 | 9.96e-04 | 21.4 | 8.56e-05 | 5.65e-05 | yes |
| 20 | mlp | 0.59 | 2 | 6144 | 119 + 30 | 5.18e-04 | 29.4 | 7.98e-05 | 5.51e-05 | yes |
| 21 | mamba | 1.43 | 5 | 5120 | 101 + 26 | 8.13e-04 | 36.7 | 7.16e-05 | 4.82e-05 | yes |
| 22 | mlp | 0.60 | 2 | 6144 | 119 + 30 | 9.33e-04 | 48 | 6.68e-05 | 4.60e-05 | yes |
| 23 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 1.50e-03 | 76.3 | 5.33e-05 | 3.59e-05 | yes |
| 24 | attention | 1.08 | 8 | 8192 | 155 + 39 | 1.51e-03 | 68.2 | 5.27e-05 | 3.57e-05 | yes |
| 25 | mlp | 0.60 | 2 | 6144 | 119 + 30 | 8.19e-04 | 85.2 | 4.89e-05 | 3.58e-05 | yes |
| 26 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 1.30e-03 | 81.8 | 4.94e-05 | 3.45e-05 | yes |
| 27 | mlp | 0.60 | 2 | 6144 | 119 + 30 | 1.43e-03 | 104 | 4.97e-05 | 3.84e-05 | yes |
| 28 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 1.66e-03 | 139 | 4.69e-05 | 3.50e-05 | yes |
| 29 | mlp | 0.60 | 2 | 6144 | 119 + 30 | 2.00e-03 | 159 | 5.52e-05 | 4.61e-05 | yes |
| 30 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 3.72e-03 | 257 | 4.66e-05 | 3.78e-05 | yes |
| 31 | mamba | 1.44 | 5 | 5120 | 101 + 26 | 1.97e-02 | 651 | 3.73e-05 | 2.31e-05 | yes |
| 32 | attention | 1.08 | 8 | 8192 | 155 + 39 | 1.40e-02 | 555 | 3.66e-05 | 2.52e-05 | yes |
| 33 | mlp | 0.61 | 2 | 6144 | 119 + 30 | 7.89e-03 | 454 | 4.04e-05 | 3.40e-05 | yes |
| 34 | mamba | 1.13 | 5 | 5120 | 101 + 26 | 6.37e-03 | 469 | 3.86e-05 | 3.33e-05 | yes |
| 35 | mamba | 1.14 | 5 | 5120 | 101 + 26 | 7.15e-03 | 497 | 3.77e-05 | 3.19e-05 | yes |
| 36 | mamba | 1.15 | 5 | 5120 | 101 + 26 | 7.42e-03 | 617 | 3.40e-05 | 2.89e-05 | yes |
| 37 | mlp | 0.62 | 2 | 6144 | 119 + 31 | 7.60e-03 | 616 | 3.92e-05 | 3.48e-05 | yes |
| 38 | mamba | 1.13 | 5 | 5120 | 101 + 26 | 5.65e-03 | 711 | 3.60e-05 | 3.23e-05 | yes |
| 39 | mlp | 0.62 | 2 | 6144 | 119 + 30 | 1.26e-02 | 688 | 2.00e-04 | 1.99e-04 | no |
| 40 | mamba | 1.12 | 5 | 5120 | 101 + 26 | 1.67e-02 | 993 | 1.61e-04 | 1.61e-04 | no |
| 41 | mlp | 0.61 | 2 | 6144 | 119 + 30 | 2.78e-02 | 635 | 1.92e-04 | 1.92e-04 | no |

(`ckks_verify/gpu/stack_table.py` prints this table from the two receipts.)

CKKS noise does not set the error. From layer 1 on, every layer's H100 error is within 1.7x of the exact stand-in's, and
on layers 39-41 within 1%. 38 of 42 layers pass the per-block rule (max abs or rel L2 < 1e-4). Layers 10, 39, 40 and 41
miss it in exact arithmetic too, as in the P2 run, so the floor is the float32 PyTorch reference. Every Mamba layer's new
SSM state is within 3.1e-5 rel L2 of PyTorch's, and within 4.0e-5 after its refresh. The four attention layers are within
1.6x of exact arithmetic.

## Explaining 38.65 s

Per token: 170 bootstraps take 10.6 s, just-in-time encoding 4.8 s, the fused products 1.2 s, and rotations, ciphertext
products and the polynomial series the remaining 22 s. Summed by layer type, 21 Mamba layers take 24.1 s, 17 MLP layers
10.2 s and 4 attention layers 4.3 s, which totals 38.6 s.

The two repeats differ by 0.8 s. In the recorded repeat one bootstrap stalled in each of layers 21 and 31: their five
bootstraps took 527 and 476 ms against 301 ms in every other Mamba layer. In the first repeat those layers took 1.11 s.

Against the P2 run's 35.8 s:
- **Attention: +0.85 s (measured).** The four layers take 4.3 s against P2's 3.5 s.
- **Mamba and MLP: +2.0 s, same code.** The same blocks ran 4-5% slower on this container. A bootstrap took 62.6 ms on
  average here against 60.1 ms in the P2 run.

On P2's container P3 would take about 36.7 s (35.8 + 0.85; inferred).

The first P3 run took 38.16 s with attention at 1.23 s per layer. There, `o_proj` and the weighted sum ran at 12 levels
straight from the last bootstrap. Dropping the weights to the 6 levels the tail needs cut finalize from 364 to 218 ms
in the layer-12 block run, and attention to 1.08 s in the stack.

## Next token

The client decrypts the layer-41 output and applies the circuit's polynomial final norm and `lm_head` in float64.

| | decrypted | PyTorch chain (the stack's reference) | P3 student, own forward | stock model |
| :-- | :-- | :-- | :-- | :-- |
| top-1 | ` This` | ` This` (14.580) | ` This` (14.580) | `<\|im_end\|>` |
| top-5 | ` This`, ` The`, `<\|im_end\|>`, ` That`, ` ` | the same, in order | the same, in order | 4 of 5 overlap |

Logits vs the chain: max abs 2.2e-3, rel L2 1.1e-4, KL 1.8e-8. The chain's top-1 leads ` The` by only 0.0117 logits,
5x the largest logit error. The chain and the student's own forward agree to 1.6e-4 rel L2 in logits.

So the encrypted circuit now predicts what the P3 student predicts. That closes the gap of the P2 run, where the
decrypted `<|im_end|>` disagreed with the student's ` This`. The cause was not attention. It was a Mamba bug in the
fixtures, which the next section covers.

## A Mamba step bug in the fixtures, found and fixed

The first P3 run agreed with its chain: top-1 `<|im_end|>`, and top-5 in order. But the P3 student's own forward
predicts ` This` (14.580), as P2's did (14.581). Polynomial attention moves the student's logits by about 0.001, so
attention was not the gap. `ckks_verify/gpu/chain_vs_student.py` compares, at the last token, each block computed as the
fixtures compute it with the student's own forward on the same input (`chain_vs_student_p3.json`).

| Run | worst Mamba block, rel L2 | MLP, attention | chain vs student at layer 41 |
| :-- | --: | --: | --: |
| circuit as committed | 0.33 | 0 | 0.27 |
| static `dA` forced equal to the scan's | 0.33 | 0 | 0.27 |
| every op exact (`poly_alpha` 0) | 7.1e-7 | 0 | 8.4e-7 |
| no plaintext prefix | 5.0e-6 (non-finite from layer 7) | 0 | non-finite |
| after the fix | 5.1e-6 | 0 | 2.5e-4 |

The fixtures run each Mamba block through `poly_ops`' single-token step, token by token, which is what the encrypted
decode step computes. The student's forward runs the chunked scan. `FHEPolyModule._plain_rows` applies the plaintext-prefix
mask only to a tensor whose first two dimensions are `[batch, seq]`. The step passed its conv output as
`[batch, channels]` and its `dt` as `[batch, heads]`. For prompt tokens 0-4 the step therefore ran the polynomial conv
SiLU and the static decay where the scan runs them exactly. Those tokens' activations are the ones the prefix exists
for. Every carried Mamba state then differed from the student's by up to 33% at the last token.

The fix keeps the sequence axis through both calls (`_single_step_poly_forward`). The `poly_ops` unit tests pass
(15 of 15). Judged evaluation was not affected. `gate_eval` scores circuit arms with `use_cache=False` (the scan only),
and `eval_fhe`'s decode steps start after the prompt, always past position 5. The P2 receipts of
`FULL_42LAYER_H100.md` carry the old state. Their encrypted-vs-chain parity holds, but their chain was not the student.
That report now says so.

## What changed

- **`ws5_gpu_verify.cpp`.** The `Attention` block evaluates `sq_poly` staged attention for a decode row (see above):
  grouped key/value cache, one ciphertext per stage, coefficients read from the fixture. `bounded_poly_exp` (P2) is
  unchanged. An unknown attention mode now stops the run.
- **`export_ckks_blocks.py`.** `sq_poly` attention exports the config's kernel, count scale and stage series, with no
  decode-row refit (`decode_row_fit: null`). Every record carries `exact_op_refit`, null when nothing is refit.
- **`poly_ops.py`.** The Mamba step's prefix fix.
- **`verify_ckks_blocks.py`.** The next-token entry compares the decrypted top-5 with every reference.
- **`modal_gpu.py`.** Ships the P3 config. A `script` entrypoint runs a package script on a CPU container. Without
  `HF_TOKEN` the checkpoint loads offline from the HF cache volume.
- **`ckks_verify/gpu/stack_table.py`, `ckks_verify/gpu/chain_vs_student.py`.** New. The first prints the table above.
  The second is the diagnostic.

## Caveats

- **One prompt, one token.** The 26-token prompt of every earlier receipt, at its last token.
- **Refresh ranges come from this token.** The q, k, v and Mamba refresh scales come from the PyTorch reference on this
  token, as in every receipt. The polynomial coefficients, attention included, are the config's, fitted out of sample.
- **The first-weight scale is not data-driven.** It comes from each head's `g` maximum over its calibrated domain. A
  decode row far outside that domain could exceed the bootstrap range. The stand-in stops on any bootstrap input
  outside [-1, 1]. PyTorch's telemetry shows no logit outside the domain on this prompt.
- **26 keys.** The layout holds up to 256 keys (64 slots per head block across 4 tiles). Longer contexts need more than
  one ciphertext per stage.
- **The top-1 margin is small.** 0.0117 logits, against a largest logit error of 2.2e-3.
- **Peak memory is a bracket.** 40.0 GiB is the pool's in-use peak, sampled after every product and giant step.
  Bootstraps' temporaries are not sampled. The pool held 49.4 GiB at the end, so the device held 64.3 GiB in all.
- **H100 speed varies between containers.** The same Mamba blocks ran at a median of 1.080, 1.113 and 1.120 s in three
  containers.

## Runs and spend

Strictly one GPU container at a time. CPU containers ran beside it.

| Run | Container | Wall time |
| :-- | :-- | --: |
| Export, layer 12 | CPU | 27 s |
| Layer 12 on the H100 (first code) | H100 | 20 s |
| Export, 42 layers | CPU | 101 s |
| Exact stand-in, layer 12, and the noise model | CPU | 33 s + 69 s |
| Exact stand-in, 42 layers | CPU | 332 s |
| 42 layers on the H100 (first code, old Mamba state) | H100 | 241 s |
| Diagnostics, 5 runs, and the `poly_ops` tests | CPU | about 40 s each |
| Layer 12 on the H100 (final code), `receipt_final-p3-attn-gpu.json` | H100 | 15 s |
| Exact stand-in, 42 layers, level drop on old fixtures | CPU | 256 s |
| Export, 42 layers, after the fix | CPU | 81 s |
| Exact stand-in, 42 layers, `receipt_final-p3-42layer-plaintext.json` | CPU | 325 s |
| **42 layers on the H100**, `receipt_final-p3-42layer-gpu.json` | H100 | 254 s |
| Stand-in receipts for layer 12 on the final code | CPU | 37 s + 77 s |

`modal billing report`, app `ws5-gpu`, 14:00 and 15:00 UTC: $0.48 + $0.69 = **$1.17** of the $6 cap, read at 15:24
UTC after the last run.

## Reproduce

	SPEC="--layers 0,1,...,41 --stack --attn-decode --compact-weights --student-context \
		--model mbdalpha/nemotron-3-nano-4b-fhe --revision 028bf61efe95ac2543b7d01eaa7e7c9d4381da48 \
		--fhe-config /cfg/final-p3-fhe-circuit-config.json --tag final-p3-42layer-gpu --online-repeats 2 \
		--boot-preset slim --correct-sites gated,cubic --cache-gb 0"
	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::export --runs "$SPEC"
	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::plaintext \
		--spec "$SPEC --fixtures-from /fix/final-p3-42layer-gpu/fixtures_final-p3-42layer-gpu"
	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::verify \
		--spec "$SPEC --fixtures-from /fix/final-p3-42layer-gpu/fixtures_final-p3-42layer-gpu"

Layer 12 alone: `--layers 12 --attn-decode --compact-weights` with the same model, config and preset flags, tag
`final-p3-attn-gpu`. The diagnostic:

	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::script \
		--path ckks_verify/gpu/chain_vs_student.py --args "--fhe-config /cfg/final-p3-fhe-circuit-config.json"
