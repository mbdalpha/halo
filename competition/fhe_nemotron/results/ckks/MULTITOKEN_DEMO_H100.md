# 22 tokens generated under encryption on 8 H100s, 2026-12-11

A private math question went in encrypted. On 8 H100s, the 42-layer P3 circuit answered it one token at a time and
never decrypted anything between layers or between tokens. The client decrypted only layer 41's output, picked the
next token and fed it back:

> **Prompt:** A rectangle is 8 cm long and 5 cm wide. What are its area and perimeter? Answer in one sentence.
>
> **Decrypted answer:** The rectangle’s area is 40 cm² and its perimeter is 26 cm.

- **22 of 22 decrypted tokens match the PyTorch P3 chain**, with the top 5 in the same order at every step. The
  generation stops on `<|im_end|>` after 22 tokens. The answer is correct (8 x 5 = 40, 2 x (8 + 5) = 26).
- **The encrypted SSM state was refreshed twice during generation**, after steps 9 and 19, when its levels ran out.
  The steps after each refresh still decode the chain's token.
- **Precision:** before the first refresh, layer 41's relative L2 against the chain is at most 1.78e-4 (the fp32
  floor) and the KL at most 6.8e-9. After it, they reach 1.6e-2 and 2.9e-5, which is 10-100x worse. Every token still
  matches, with top-1 margins of 1.4 to 11.6 logits on those steps. The cause is below, with the fix.
- **Speed:** 199.9 s for 22 tokens, **9.09 s per token (0.110 tok/s)**, counting both state refreshes, the client's
  head and lookup and every encryption. Each step's 42 layers took 7.58 s on average (6.79-8.20 s). The single-token
  receipt on the same chain took 5.73 s. Most of the gap is two host-side costs of the new decode mode, both fixable
  (see [Where the time went](#where-the-time-went)).

Chain: `bootparam_40_l18_stc_first_h192_d8.json` (129.7 bits, dnum 8, N = 2^16, Hamming weight 192, slim(15)),
`BootReal`, batched just-in-time encoding, peers encoding ahead (`--primary-giants 0`). Weights:
`mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, the P3 circuit
(`results/final/p3/p3-fhe-circuit-config.json`, sha256 `3d3fbc63…`), with no exact op and no refit. Receipt:
`receipt_cheddar_multitoken_8xh100_d8.json`. Plaintext stand-in receipt: `receipt_plaintext_multitoken.json`. Code:
branch `fhe/ws5-multitoken`.

## Transcript

The client encrypts the prompt's prefill state once: 21 Mamba layers' conv inputs and SSM states (30 ciphertexts
each) and 4 attention layers' key and value caches over the 40 earlier tokens. Then it encrypts the last prompt token's
embedding. At every step the server runs all 42 layers on ciphertexts. Each Mamba layer updates its encrypted conv
inputs and SSM state in place. Each attention layer appends the new token's encrypted key and value to its encrypted
cache. The client decrypts layer 41's output, applies the circuit's polynomial final norm and lm_head in float64,
takes the top-1 token, looks up its embedding and encrypts it. The embedding lookup is client-side, as in FHE LLM
serving. Nothing is teacher-forced: each step's input is the token the previous step decrypted.

"PyTorch P3" is the chain every earlier receipt compares with. Each layer runs as the fixtures compute it (Mamba's
polynomial single-token step from its carried state, attention's decode row over every earlier key), in fp32, on the
chain's own previous tokens. KL is KL(PyTorch || decrypted) over the full 131,072-token vocabulary. "Levels" is the
level count the Mamba gated product, the last consumer of the carried state, had left at its bootstrap. It drops one
per step, and at 0 every SSM state is refreshed before the next step.

| step | decrypted | PyTorch P3 | top-1 | top-5 order | KL | layer-41 rel L2 | PyTorch top-1 margin | levels | state refreshed | step wall s |
| --: | :-- | :-- | :-- | :-- | --: | --: | --: | --: | :-- | --: |
| 0 | `The` | `The` | yes | yes | 9.3e-10 | 1.56e-4 | 4.01 | 9 | | 7.21 |
| 1 | ` rectangle` | ` rectangle` | yes | yes | 6.8e-9 | 1.34e-4 | 0.43 | 8 | | 9.72 |
| 2 | `’s` | `’s` | yes | yes | 1.1e-9 | 1.59e-4 | 0.04 | 7 | | 9.48 |
| 3 | ` area` | ` area` | yes | yes | 7.5e-10 | 1.78e-4 | 4.63 | 6 | | 9.23 |
| 4 | ` is` | ` is` | yes | yes | 3.9e-11 | 1.73e-4 | 7.48 | 5 | | 9.51 |
| 5 | ` ` | ` ` | yes | yes | 2.8e-9 | 1.69e-4 | 2.17 | 4 | | 9.22 |
| 6 | `4` | `4` | yes | yes | 3.9e-9 | 1.17e-4 | 4.69 | 3 | | 9.37 |
| 7 | `0` | `0` | yes | yes | 1.9e-11 | 1.66e-4 | 9.38 | 2 | | 9.43 |
| 8 | U+202F | U+202F | yes | yes | 4.2e-9 | 1.17e-4 | 0.56 | 1 | | 9.46 |
| 9 | `cm` | `cm` | yes | yes | 2.3e-10 | 1.54e-4 | 5.58 | 0 | **yes** (1.65 s) | 10.90 |
| 10 | `²` | `²` | yes | yes | 7.9e-8 | 3.88e-3 | 8.45 | 9 | | 8.60 |
| 11 | ` and` | ` and` | yes | yes | 1.2e-5 | 3.21e-3 | 2.55 | 8 | | 8.62 |
| 12 | ` its` | ` its` | yes | yes | 4.5e-6 | 1.58e-3 | 4.15 | 7 | | 8.74 |
| 13 | ` perimeter` | ` perimeter` | yes | yes | 7.2e-11 | 1.36e-3 | 11.64 | 6 | | 8.64 |
| 14 | ` is` | ` is` | yes | yes | 9.0e-8 | 2.54e-3 | 8.08 | 5 | | 8.80 |
| 15 | ` ` | ` ` | yes | yes | 5.4e-9 | 2.59e-3 | 6.81 | 4 | | 8.81 |
| 16 | `2` | `2` | yes | yes | 4.6e-7 | 2.91e-3 | 5.86 | 3 | | 8.77 |
| 17 | `6` | `6` | yes | yes | 2.9e-5 | 1.21e-2 | 5.41 | 2 | | 8.78 |
| 18 | U+202F | U+202F | yes | yes | 1.5e-9 | 3.51e-3 | 10.27 | 1 | | 8.76 |
| 19 | `cm` | `cm` | yes | yes | 1.5e-8 | 5.23e-3 | 10.71 | 0 | **yes** (1.52 s) | 10.23 |
| 20 | `.` | `.` | yes | yes | 5.2e-6 | 1.59e-2 | 5.72 | 9 | | 8.98 |
| 21 | `<\|im_end\|>` | `<\|im_end\|>` | yes | yes | 5.2e-7 | 6.69e-3 | 7.52 | 8 | | 8.64 |

U+202F is a narrow no-break space (the tokenizer's ` cm` spacing). Step 2's PyTorch margin is 0.036 logits, and the
decrypted run still picked the same token there.

Generated text, the same 22 tokens for every circuit reference:

| Source | Text |
| :-- | :-- |
| Decrypted (CKKS, 8 H100s) | The rectangle’s area is 40 cm² and its perimeter is 26 cm.`<\|im_end\|>` |
| PyTorch P3 chain | The rectangle’s area is 40 cm² and its perimeter is 26 cm.`<\|im_end\|>` |
| P3 circuit student (HF generate, prefill scan + cached decode) | The rectangle’s area is 40 cm² and its perimeter is 26 cm.`<\|im_end\|>` |
| Stock ops, same weights (HF generate) | The rectangle has an area of 40 cm² and a perimeter of 26 cm.`<\|im_end\|>` |

The stock model words it differently and is equally correct. The prompt is the chat template with thinking off, as
`eval_fhe` builds it: 41 tokens (`<|im_start|>system\n<|im_end|>\n<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n<think></think>`).
The receipt lists the token ids.

## Stability across the refresh boundary

| Steps | KL max | layer-41 rel L2 max | mean | top-1 | top-5 order |
| :-- | --: | --: | --: | --: | --: |
| 0-9 (fresh encrypted state) | 6.8e-9 | 1.78e-4 | 1.52e-4 | 10/10 | 10/10 |
| 10-21 (refreshed after step 9 and step 19) | 2.9e-5 | 1.59e-2 | 5.12e-3 | 12/12 | 12/12 |

Steps 0-9 sit at the floor every earlier 42-layer receipt reports. The single-token d8 receipt's layer 41 is 2.05e-4
for the default prompt, and the fp32 reference alone accounts for that (the exact stand-in below lands there too).
After the refresh the error rises 10-100x and stays up. The second refresh does not compound it much: steps 10-19 have
a median of 3.1e-3, steps 20-21 1.6e-2 and 6.7e-3.

**Cause (inferred from the fixtures and the code, not tested with a fix):** `Mamba::refresh_state` bootstraps all 30
SSM-state ciphertexts of a layer at one range, the power of two above 1.25 x the layer's largest state value
(`Ops::refresh_held`, `log2_range(f.bound("ssm_state"))`). The site is not residual-corrected under `gated,cubic`. A
layer's heads differ in state magnitude by 7-8 orders. In this run's fixtures:

| Layer | range 2^k | head max | head RMS | refresh error vs head RMS, median | max |
| :-- | --: | :-- | :-- | --: | --: |
| 0 | 2048 | 3.1e-5 .. 816 | 1.1e-6 .. 32.6 | 7.8e-3 | 380x |
| 21 | 8 | 1.2e-7 .. 2.83 | 4.8e-9 .. 0.069 | 3.4e-3 | 350x |
| 40 | 4 | 3.4e-4 .. 2.01 | 3.0e-5 .. 0.107 | 4.8e-4 | 2.7e-2 |

The refresh error is taken as the bootstrap's fitted residual (1.66e-7 at 0.8, the receipt's self-check) times
2^k / 0.8. Small heads lose most of their state at the refresh, and a state is carried into every later token, so the
error persists instead of washing out. The single-token receipts never fed a refreshed state into another token. They
timed the refresh and compared the refreshed state, so this effect could not show before. The exact plaintext stand-in
also cannot show it: its refresh is exact apart from the sine term, and its post-refresh steps stay at 1.2-1.9e-4.

**Fix (not run):** refresh the SSM state with per-head ranges, as the gated product already does per group
(`refresh_bounds.gated_groups`). That means a per-slot power-of-two pre-scale (one level, which the state still has at
the refresh) and the inverse after. Adding `ssm_state` to the corrected sites would also cut the error, at twice the
refresh bootstraps (630 to 1,260 per refresh, about +1.6 s every 10 tokens). Either one needs a GPU run to confirm.

## Where the time went

| Part | s |
| :-- | --: |
| Setup, untimed: fixtures 13.4, GPU 0 keys and bootstrap preparation 35, peers 38, weights 15.4, blocks and checks; prime pass 20.2 | 150.2 to the first step |
| Initial encryption of the prefill state (client, once) | 7.14 |
| 42 layers per step, mean (min, max) | 7.58 (6.79, 8.20) |
| of which attention, step 0 vs later steps | 1.12 vs 2.2-2.3 |
| Carrying the state into the next step (`Block::advance`), mean | 1.33 |
| SSM state refresh, 21 layers, 630 bootstraps, spread over 8 GPUs | 1.65 and 1.52 |
| Client: decrypt, final norm, lm_head (float64), embedding lookup, encryption, mean | 0.09 |
| **Generation, step 0's layers to step 21's token** | **199.9 (9.09 s/token, 0.110 tok/s)** |

Every step runs 170 bootstraps, the same as the single-token receipt.

Two costs come from this branch's attention `advance`, which rebuilds the staged attention constants for the longer
context at every step:

1. It rebuilds them on the host from the fixture's JSON, slot by slot (`state_ms`, about 1.3 s per step).
2. The rebuilt constants are new, so every device encodes them again at use. Attention takes 2.2 s per step instead of
   step 0's 1.1 s.

Only a few of those constants depend on the context length: the valid-key masks, stage 0's 1/z coefficients through
kappa, and one score scale. Rebuilding just those from parsed coefficients, and keeping the rest cached, should bring the
42 layers back near step 0's 6.8 s and remove most of the 1.3 s advance. That is inferred, not measured. Step 0
itself (6.79 s) is 18% slower than the single-token receipt's 5.73 s. That run used another prompt with a shorter
context (26 tokens, against 41 here) in another container, and the memory notes record 15-33% host-speed spread
between 8-GPU nodes. This run did not isolate which of the two it is.

## Plaintext stand-in first

Before any GPU time, the same decode ran through `ws5_gpu_verify` built against the plaintext stand-in
(`gpu/plaintext`, exact arithmetic, levels tracked, any bootstrap input outside [-1, 1] throws), on the same fixtures
(`receipt_plaintext_multitoken.json`):

- **22/22 tokens and 22/22 top-5 orders match the PyTorch P3 chain**, with the same text.
- KL at most 1.6e-9, layer 41 at most 1.90e-4 against the fp32 chain, at every step, with no rise after its refreshes
  (after steps 8 and 17).
- **Step 0 of the decode is bit-identical to the existing single-token stack path** on the same fixtures (max abs
  difference 0.0), so `--decode-steps` does not change a single-token pass.

The brief asked for agreement within 1e-12 with PyTorch. That cannot hold against this reference: `poly_ops` runs the
student in fp32, and the exact stand-in's distance from it at layer 41 (1.0-1.9e-4) is that floor. The bit-identity
check above is the 1e-12-level guarantee the stand-in can give. The stand-in counts the state's levels one lower than
Cheddar (8 left after step 0, against 9), so it refreshed one step earlier.

## Method

- **Fixtures and trajectory** (`ckks_verify/multitoken.py export`, CPU): the 42-layer P3 stack fixtures of the prompt's
  last token, exported as `export_ckks_blocks --stack --attn-decode --student-context --compact-weights` writes them.
  The prompt's earlier positions carry the circuit student's own hidden states. Then the chain's own greedy trajectory
  from that point: step t runs each layer's fixture computation on the prompt context plus the chain's outputs for the
  tokens it generated. Each refresh site's range is the largest value over the chain's 22 steps
  (`refresh_bounds`; `refresh_bounds_step0` keeps step 0's own). Step 0 alone would leave later tokens out of range,
  for example layer 21's SSM state bound grows from 2.87 to 4.86. These ranges are calibrated on this prompt's own
  trajectory, as every single-token receipt's are on its own token.
- **Verifier** (`ws5_gpu_verify --decode-steps N`): after the setup and the untimed prime pass, step 0 encrypts the
  fixtures' state. Every later step carries the state the step before left (`Block::advance`): Mamba keeps the new SSM
  state (or its refresh) on the GPUs holding it, and drops the oldest conv input for this step's `in_proj` output. A
  step whose gated product reached its bootstrap with 0 levels left refreshes every SSM state before the next step.
  The client talks to the verifier over stdin and stdout (`[decode] step N <path>`, then `next <path>` or `stop`).
  Without `--decode-steps` nothing changes.
- **Client** (`multitoken.py drive`): float64 `_head_norm` + lm_head, the same function as `verify_ckks_blocks`'
  next-token check (`head_vs_torch_logits_max_abs` at most 2.0e-5 against PyTorch's own logits), and the embedding
  table from the export.

Reproduce:

```bash
modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::multitoken --stage export \
  --args "--steps 24 --out-dir /fix/mt/rect --prompt 'A rectangle is 8 cm long and 5 cm wide. What are its area and perimeter? Answer in one sentence.'"
modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::multitoken --stage plaintext --fixtures-dir /fix/mt/rect
modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::multitoken --stage gpu --fixtures-dir /fix/mt/rect
```

## Spend

Modal, from `modal billing report` for app `ws5-multitoken`: **$4.54** in total. The 8 x H100 container cost $3.52
($3.34 GPU), and the CPU containers (two prompt probes, the export, the stand-in) cost $1.02. One GPU container ran,
next to one other agent's single-GPU container.
