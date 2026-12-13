# Post-training Nemotron-3-Nano-4B in Halo to run under CKKS encryption

**Track:** `ft-nemotron`. **Partner tracks:** Modal, Nebius Token Factory (see [Platforms used](#platforms-used)).
**Team lead:** @mbdalpha
**Base model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`.
**Trained model:** `mbdalpha/nemotron-3-nano-4b-fhe`, `main` (weights promoted at `3d9fb7e8`, identical to branch
`halo-native` @ `261af3bc`; weights commit `1a9985b6`).
**Distillation corpus:** `mbdalpha/nemotron-4b-fhe-distill` (data at `b55c8ee8b92937ddf5533fd90e77efc7f3699095`).
**Halo base commit:** `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1).
**Paper (HTML):** `writeup/index.html`, rebuilt from the receipts by `python3 competition/fhe_nemotron/writeup/build_dashboard.py`;
`--fragment PATH` writes the self-contained `<article class="journal-paper">` alone for a blog post. This file is the
Markdown version of the same paper.
Public URL: TBD at final publish.

Every number here comes from a receipt under `competition/fhe_nemotron/results/`, named next to it.

## Summary

CKKS computes additions and multiplications on encrypted vectors. A model runs under it only if every nonlinear op is a
fixed polynomial. Swap Nemotron-3-Nano-4B's norms, activations, Mamba-2 decays and attention softmaxes for polynomials
and the stock weights lose about half their accuracy. We post-trained the model inside Halo to run as that polynomial
circuit, then ran the circuit encrypted on H100s.

- **Accuracy with all 42 layers polynomial.** Trained with Halo's `DistributedTeacherDistillationTrainer` in the stock
  Halo 1.3.1 image, the model scores composite **67.5 ± 0.8** over 3 seeds under P3, the circuit with no exact op
  left. The base model under the same P3 circuit scores 38.9 ± 1.1 over the same 3 seeds, so training adds **+28.6 ± 1.6** points. With stock ops it scores
  70.6 ± 1.9 against the base model's 72.7 ± 1.3. (`results/halo_native/eval_3seed_halo_native.json`)
- **Encrypted, on 8× H100, at an estimated ≤129.7 bits.** One token through all 42 encrypted layers takes **6.32 s**
  (6.49 s with the Mamba state refresh amortized). The decrypted next token and its top-5 order equal the PyTorch
  reference, at KL 2.0e-8. Day 1 took 129.3 s on one H100 for a smaller circuit, so that is 19.9× on the same basis.
  (`results/ckks/halo_native_ckks_summary.json`)
- **A live encrypted answer.** 52 encrypted prefill steps and 40 generated tokens: **92/92 top-1 and 92/92 top-5** match
  the PyTorch run of the same circuit, across 9 encrypted SSM-state refreshes, at 6.617 s/token. The decrypted answer
  is "The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours. In total, it travels 260 km."
  (`results/ckks/receipt_cheddar_halo_demo2_8xh100_d8.json.gz`)
- **What still fails.** Halo check #4 asks that stock ops stay within 3 points of base on every benchmark. It holds on
  GSM8K, ARC-Challenge and fresh_eval_v1. It **fails on IFEval, at −5.3 ± 3.8** over seeds 0-2 (p = 0.017). Over all
  510 gradable IFEval items the gap is −2.5 (p = 0.07).

## Why a stock LLM breaks under CKKS

A CKKS circuit has a fixed depth budget. Each ciphertext multiplication uses one level. When the levels run out, a
bootstrap (17.3 ms on Cheddar on an H100) refreshes the ciphertext. So every nonlinear op must become a polynomial of
bounded degree on a bounded interval. Two failures follow.

1. **A polynomial blows up outside its interval.** A degree-7 Chebyshev fit of `1/sqrt(v)` is accurate on its range and
   grows like `T_7` past it, to 1e8 and beyond. Judged with no clamp, a gate pilot with 0.03% of norm inputs out of
   range produced non-finite outputs that wiped the SSM state for the rest of the sequence.
   (`results/gate/reports/gate-v2/SUMMARY.md`)
2. **Calibration on stock activations does not transfer.** Fitting layer *i*'s interval on stock activations ignores
   that layers 0..*i*−1 are already polynomial, so later layers see inputs far outside the ranges they were fitted on.

The base model shows the cost. Under the trained model's circuits it scores composite 39.9 ± 1.1 (P1), 40.5 ± 1.2
(P2) and 38.9 ± 1.1 (P3), and 1 to 6 of its 64 WikiText windows overflow on every seed. Calibrated on itself it
stays finite but scores no higher (36.8 / 38.4 at seed 0 for P1 / P2), so the loss is in the weights.
(`results/final/SUMMARY.md`)

## Why Nemotron-3-Nano-4B

- **21 Mamba-2 layers.** Decode is a linear recurrence, `h_t = a_t h_{t-1} + b_t x_t`. With the decay and gates
  polynomial, a step is rotations, products and additions on a fixed-size state: no growing cache, no softmax.
- **17 ReLU² MLP layers.** One elementwise activation, no gate projection.
- **4 attention layers without positional embeddings** (layers 12, 17, 24, 32). No rotary embedding to evaluate
  encrypted, and only 4 softmaxes per token.
- **Hidden size 3,136**, which pads to 4,096 slots: one token's hidden state fits one ciphertext at N = 2^16.

## Method

### 1. A circuit the model can be trained into

- **Soft norms.** Each RMSNorm and Mamba group norm replaces `1/sqrt(v)` with a degree-15 polynomial fitted by weighted
  least squares so that `sqrt(v) p(v) ≈ 1` across the domain, then one Newton step. 8 levels per norm.
- **Downstream calibration.** Each layer's intervals are fitted on the activations it sees with every earlier layer
  already polynomial (`seq_calibrate.py`).
- **The lowest lossless activation degree.** A pre-registered sweep (finite, ppl within 1%, chat KL within 10%) found
  degree 127 the lowest that passes for both ReLU² and SiLU on these weights. (`results/full/SUMMARY.md`)
- **Polynomial attention (P3).** A degree-7 exp kernel on first-key-shifted scores, squared 5 times with a division by
  the row sum after each squaring (degree-31 1/z plus 2 Newton steps). (`results/final/P3_FULL_POLY_PROBE.md`)

| Circuit | Polynomial ops | Held exact | CKKS levels | Refreshes / token |
| :-- | :-- | :-- | --: | --: |
| P1 | 43 block/final norms, 21 Mamba gated norms, 21 Mamba decays | ReLU², SiLU, attention | 689 | 63 |
| P2 | P1 + ReLU² and SiLU at degree 127 | attention | 955 | 87 |
| P3 | P2 + the 4 attention softmaxes | none | 1191 | 109 |

### 2. Post-training inside Halo (`halo_fhe_distill.py`, `configs/halo_fhe_nemotron4b.yaml`)

`FHECircuitDistillationTrainer` subclasses Halo's `DistributedTeacherDistillationTrainer`, and `train()` is Halo's.
Halo parses the recipe, loads the student and the frozen teacher (the base model itself), builds AdamW and the cosine
schedule, and writes the checkpoint. The FHE parts are a `TrainerCallback` (alpha, anchor micro-batches,
recalibration) and three loss terms added to Halo's forward KL (variance, range and stability penalties).

- **Train as judged.** Alpha 1 from step 0, no clamps, on the P1 circuit. Every second micro-batch runs stock ops
  against the same teacher instead, which keeps the plaintext model close to base.
- **Run.** Stock image `public.ecr.aws/whitecircle/halo:hopper-1.3.1`, one H200 on HF Jobs. 2,000 steps × 16
  conversations, lr 1.5e-5, seed 0, recalibrating at steps 501, 1001 and 1501. 10,330 s, peak 66.24 GiB.
  (`results/halo_native/FULL_RUN_REPORT.md`)
- **Parity with the earlier loop.** The same recipe ran earlier in a custom loop (weights `028bf61e`, kept on the Hub
  as tag `v1-custom-loop`). Halo's step 1 reproduces its circuit statistics to every logged digit. Its training curves
  track within 2%, and every eval mode agrees within noise (composite deltas −0.5 to +0.3, smallest per-item p 0.13).
  One difference: 143 of 16,000 circuit rows went non-finite in Halo against 4, almost all before step 1000.
- P1, P2 and P3 were then recalibrated downstream of themselves on the final weights (`circuits/p1.json`, `p2.json`,
  `p3.json` on the Hub; sha256 `63f330c2`, `970ac916`, `381d9933`).

### 3. A CKKS verifier fast enough for all 42 layers

The verifier (`ckks_verify/`) checks every block against the PyTorch student. It started on HEonGPU (`62fa9b92`) and
moved to Cheddar (`ddca3f3c`, MIT), on which every headline receipt runs.

- **State-major Mamba-2 packing.** One group's 960 channels × 128 state indices fill 30 ciphertexts instead of 128. A
  Mamba step went from 3,116 rotations to 657. (`results/ckks/P1C_H100.md`)
- **Pre-compensated slim bootstrapping.** The slim bootstrap's error is a deterministic gain and cubic term. The
  verifier fits it per input level on public data and corrects each refresh. Bootstraps per token fell from 765 to
  175. (`results/ckks/FINAL_MODEL_H100.md`)
- **Weights resident as bf16.** Pre-encoding every weight diagonal for 42 layers would take about 0.95 TiB. Each
  matrix stays on the GPU as its bf16 tensor, and a matvec encodes one giant step of diagonals at a time. A check
  compares this path word for word with the library's encoder before every run. (`results/ckks/FULL_42LAYER_H100.md`)
- **Cheddar port.** A header implements the slice of HEonGPU's API the verifier calls, so the same source runs on
  Cheddar. Hoisted rotations and fused giant steps followed. (`results/ckks/CHEDDAR_H100.md`)
- **Eight GPUs.** Matvec giant steps, the Mamba scan, the SSM-state refresh and long Chebyshev subtrees are sharded;
  bootstraps, activations, norms and attention stay on GPU 0. Constants are encoded once per device and level, and
  peers encode ahead. (`MULTIGPU_H100.md`, `TURBO_H100.md`, `OVERNIGHT_SPEED_H100.md`)
- **A 129.7-bit chain.** The h = 192 chain of the early Cheddar receipts (log PQ 1742.3) estimates at only 125.5 bits.
  Regenerated with `dnum 8` (log PQ 1680.4, the same levels), it estimates at ≤129.7 bits, at about +5% time.
  (`results/ckks/OVERNIGHT_SPEED_H100.md`, `security_estimate_*.json`)
- **Multi-token decode.** `--decode-steps N` carries the encrypted SSM, conv and KV state across steps and refreshes
  the SSM state under encryption when its levels run out. Refresh ranges come from 12 calibration prompts, never from
  the test prompt. (`results/ckks/MULTITOKEN_DEMO_H100.md`, `HALO_NATIVE_CKKS_H100.md`)

### 4. A clean corpus (`results/data/`)

86,974 rows: 85,036 train and 1,938 calibration. 33,306 are Nebius-generated teacher answers (gpt-oss-120b 16,179,
Nemotron-3-Super-120B 9,414, Nemotron-3-Nano-30B 7,713, prompts written by Qwen3-30B-A3B-Instruct-2507). The rest are
replayed from the train splits of SmolTalk2, FineWeb-Edu, FineWeb-2, Wikipedia and WikiText-103. `dedup_verify.py`
audited the corpus against GSM8K, ARC-Challenge, IFEval, WikiText-103 test and the pre-registered fresh_eval_v1. It
removed 10 rows on 13-gram matches. The final re-audit finds 0 exact, 0 13-gram and 0 Jaccard overlaps.

## Results

### Accuracy (`results/halo_native/eval_3seed_halo_native.json`)

`eval_fhe.py`, seeds 0-2: per seed, GSM8K 200, ARC-Challenge 250 and IFEval 100 items and 64 WikiText-103 windows,
plus the fixed fresh_eval_v1 (250 graded items, so its std is 0). Greedy, reasoning off. Circuit rows: alpha 1, no
clamps. Composite is the mean of the four accuracies. Mean ± sample std over seeds.

| Model / mode | Seeds | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite | Levels |
| :-- | :-: | --: | --: | --: | --: | --: | --: |
| Base, stock ops | 0-2 | 90.2 ± 1.3 | 84.0 ± 3.2 | 87.0 ± 1.0 | 29.6 | 72.7 ± 1.3 | - |
| **Halo-native, stock ops** | 0-2 | 88.7 ± 3.3 | 83.1 ± 3.2 | 81.7 ± 4.0 | 29.2 | 70.6 ± 1.9 | - |
| **Halo-native, P1** | 0-2 | 84.5 ± 1.8 | 79.6 ± 2.8 | 80.3 ± 2.1 | 24.8 | 67.3 ± 1.4 | 689 |
| **Halo-native, P2** | 0-2 | 84.2 ± 1.0 | 79.6 ± 3.4 | 79.3 ± 3.5 | 25.6 | 67.2 ± 1.4 | 955 |
| **Halo-native, P3** | 0-2 | 85.2 ± 0.3 | 79.5 ± 3.6 | 79.3 ± 0.6 | 26.0 | **67.5 ± 0.8** | 1191 |
| Base, P1 | 0-2 | 54.3 ± 5.5 | 50.8 ± 0.7 | 35.3 ± 5.5 | 19.2 | 39.9 ± 1.1 | 689 |
| Base, P2 | 0-2 | 53.5 ± 4.1 | 51.3 ± 1.4 | 36.7 ± 3.1 | 20.4 | 40.5 ± 1.2 | 955 |
| Base, P3 | 0-2 | 54.0 ± 2.2 | 51.1 ± 1.0 | 34.0 ± 3.6 | 16.4 | 38.9 ± 1.1 | 1191 |
| 028bf61e (custom loop), P3 | 0-2 | 84.8 ± 2.4 | 79.9 ± 2.8 | 78.3 ± 5.9 | 25.6 | 67.2 ± 1.5 | 1191 |

WikiText-103 ppl: base 13.52 ± 0.17, Halo-native stock 13.88 ± 0.16, P1 14.34 ± 0.19. Under P2 and P3, 1 of 64 windows
at seed 2 is non-finite, so those means are undefined. P3's finite seeds give 14.14 and 14.51. The base rows ran
028bf61e's circuit files of the same recipes. Each circuit costs Halo-native 3.2 to 3.5 composite points against its
own stock ops.

### Halo check #4 (stock ops within 3 points of base)

| Task | Halo-native − base (seeds 0-2) | Passes |
| :-- | --: | :-: |
| GSM8K | −1.5 ± 2.2 (16 gained / 25 lost, p = 0.21) | yes |
| ARC-Challenge | −0.9 ± 0.2 (8 / 15, p = 0.21) | yes |
| IFEval | **−5.3 ± 3.8 (5 / 17, p = 0.017)** | **no** |
| fresh_eval_v1 | −0.4 (6 / 7, p = 1) | yes |

Screened on all 510 gradable IFEval items, Halo-native is −2.5 against base (16 / 29, p = 0.072), and 028bf61e −1.8
(p = 0.23). Three recovery rounds on 028bf61e (checkpoint soups, a 200-step instruction-following run, on-policy
distillation) did not pass the pre-registered bar either. (`results/final/IFEVAL_RECOVERY.md`)

### Encrypted latency (`results/ckks/`)

One token through all 42 layers, Mamba state refresh amortized (every 9 tokens on HEonGPU, every 10 on Cheddar).
"vs Day 1" compares the refresh-included column.

| Configuration | GPUs | Weights | Chain | Online s/token | + refresh | vs Day 1 | Receipt |
| :-- | --: | :-- | :-- | --: | --: | --: | :-- |
| Day 1: P1c pilot, per-layer sum, HEonGPU | 1 | P1c pilot | HEonGPU sec128 preset | 68.6 | 129.3 | 1.0× | `gpu_summary_final.json` |
| HEonGPU, P3, measured 42-layer run | 1 | 028bf61e | HEonGPU sec128 preset | 38.65 | 43.04 | 3.0× | `receipt_final-p3-42layer-gpu.json` |
| Cheddar, hoisted rotations | 1 | 028bf61e | 125.5 bits | 23.17 | 24.44 | 5.3× | `overnight_summary_h100.json` |
| Turbo: constants encoded once | 1 | 028bf61e | 125.5 bits | 18.57 | 19.83 | 6.5× | same |
| BootReal + batched encode | 1 | 028bf61e | ≤129.7 bits | 13.42 | 14.57 | 8.9× | same |
| L3: drop unused levels early | 1 | 028bf61e | ≤129.7 bits | 12.94 | 14.10 | 9.2× | `receipt_cheddar_l23_l3_1xh100_d8.json.gz` |
| 8 GPUs | 8 | 028bf61e | ≤129.7 bits | 5.73 | 5.89 | 21.9× | `overnight_summary_h100.json` |
| **8 GPUs, submitted weights** | 8 | **Halo-native** | ≤129.7 bits | **6.32** | **6.49** | **19.9×** | `receipt_cheddar_halo_8xh100_42l_d8.json.gz` |
| 8 GPUs, 8 users per ciphertext (per user) | 8 | 028bf61e | ≤129.7 bits | 1.906 | 2.053 | 63.0× | `overnight_summary_h100.json` |

The 8-user row runs one batch of 8 users in 15.25 s (0.525 tok/s aggregate) and every lane decrypts its own top-1 with
the top-5 in order. The Halo-native 8× token is 0.59 s slower online than 028bf61e's: the bootstraps are identical to the
hundredth of a millisecond, and the extra time sits in the phases GPU 0 shares with its peers. Different 8× nodes ran
the two receipts, so the cause is inferred, not isolated. Day 1 is a different, smaller circuit (P1c) summed per layer,
so the "vs Day 1" column mixes circuits, weights and chains.

### All 42 layers encrypted, Halo-native (`receipt_cheddar_halo_8xh100_42l_d8.json.gz`)

| | measured |
| :-- | --: |
| One warm token, 42 layers, 8× H100 | 6.318 s (cold 10.726 s) |
| SSM state refresh (630 bootstraps over 8 GPUs), every 10 tokens | 1.771 s |
| Bootstraps per token | 170 × 17.26 ms = 2.935 s, all on GPU 0 |
| Layers passing the per-block rule (max abs or rel L2 below 1e-4) | 29 of 42 |
| Layer-41 rel L2 | 1.95e-4 (028bf61e's exact-arithmetic stand-in on the same prompt: 1.92e-4) |
| Next token | ` The`, top-5 in the same order as PyTorch |
| KL, PyTorch to decrypted | 2.0e-8 |

The error does not compound: rel L2 stays between 6.1e-5 and 2.0e-4 across all 42 layers while the residual stream
grows to a max abs of 631. On 028bf61e's fixtures the exact-arithmetic stand-in meets the encrypted run on layers 39-41,
so the final error is set by the float32 reference and the polynomials, not by CKKS noise. No Halo-native single-token
stand-in was run.

### Demo v2: 92 encrypted decode steps (`receipt_cheddar_halo_demo2_8xh100_d8.json.gz`)

Prompt: "A train travels at 60 km per hour for 3 hours and then at 40 km per hour for 2 hours. How far does it travel
in total? Answer in two short sentences." It was picked by a rule fixed before the run and is not in the calibration
set. Of the 58 chat tokens, the client encrypts the state of the 5 public chat-template tokens; the other 53 go through
the circuit encrypted. The client decrypts only layer 41's output and applies the final norm and `lm_head`.

| | measured |
| :-- | --: |
| Top-1 match: prefill / generated / total | 52/52 / 40/40 / **92/92** |
| Top-5 in the same order | **92/92** |
| SSM-state refreshes under encryption | 9, 1.55 s each on 8 GPUs |
| Mean step, refreshes included | 6.617 s/token (0.151 tok/s) |
| KL, median / max | 9.7e-9 / 1.81e-6 (step 49, chat-template tail) |
| Smallest PyTorch top-1 margin | 0.104 (step 40), decrypted correctly |

The plaintext stand-in of the same verifier matched 92/92 first, with max KL 4.8e-8. The decrypted text equals the
PyTorch P3 chain's and the HF-generate P3 student's word for word.

## Ablations and what comes next

- **Where the 170 bootstraps go.** 149 refresh sites plus 21 corrections. 41 are block-input refreshes, because a soft
  norm needs more levels than the residual stream arrives with; 42 refresh and correct the gated product before each
  Mamba group norm; the rest serve activations and attention. By block: Mamba 104, MLP 34, attention 32. They take 2.93 of the 6.32 s, all on GPU 0.
  (`results/final/NORMFREE_CODESIGN.md`, `receipt_cheddar_halo_8xh100_42l_d8.json.gz`)
- **Which op costs P3 its accuracy** (leave-one-exact, 028bf61e, seed 0). Holding only the Mamba-2 decay exact closes
  71% of the P3-to-stock GSM8K+ARC gap and 72% of the ppl gap. Every other family closes at most 8% of the GSM8K+ARC
  gap.
  (`results/final/P3_GAP_ABLATION.md`)
- **A selective decay polynomial.** An unclamped degree-15 `poly_selective` decay (per-head polynomial in the
  input-dependent step) recovers 74% of the ppl gap but only 45% of GSM8K+ARC, below its pre-registered 50% gate. The
  pre-registered degree 7 was numerically unstable. (`results/final/P3_SELECTIVE.md`)
- **Lower activation degrees.** A per-neuron power-of-two rescale of `up_proj` rows and `down_proj` columns leaves
  stock logits bit-identical and makes degree-31 ReLU² lossless zero-shot on all 17 MLPs, and degree-31 SiLU on 13 of
  21 Mamba layers. It saves ciphertext products (a projected 1.16×) but no bootstraps. (`results/final/LOWDEG_ACT_PROBE.md`)
- **Removing norms to remove bootstraps.** A static (degree-0) norm costs no level, so its refresh disappears. Static
  pre-block norms fail: zero-shot, every pre-norm family breaks the model, and 300 training steps did not save the MLP
  pre-norms. A static norm passes a token's amplitude r through unchanged. ReLU² then grows it with r² into the residual
  stream, which compounds layer to layer; Mamba's `y = C(Bx)` grows with r³ until its group norm. A group norm instead
  feeds `out_proj`, which is linear in r (inferred in the report). Static Mamba group norms survive on 20 of 21 Mamba
  layers (layer 0 stays soft), modeled at 170 → 130 bootstraps and 5.73 → 4.86 s/token on 8× H100, at −3.0 GSM8K and
  −3.6 ARC-C against 028bf61e under P3 (one seed). Not yet run encrypted. (`results/final/NORMFREE_CODESIGN.md`)
- **The memory wall.** Theodosian (Choi et al., ISPASS 2026, [arXiv:2512.18345](https://arxiv.org/abs/2512.18345))
  finds every CKKS bootstrapping kernel bound by GPU global-memory bandwidth even with a large L2 cache. Our bootstraps
  run at 17.26 ms each and already take 46% of the token, so the bigger lever is fewer bootstraps through co-design
  (static norms, cheaper decays) rather than faster ones.
- **A `log Δ = 35` chain** estimates at 139.5 bits on the main key, but its precision was not measured, so every
  receipt stays on `log Δ = 40`. (`results/ckks/log35_probe_summary.json`)

## Where this sits

Encrypted LLM inference so far takes the model as given and speeds up the cryptography:

- **Cheddar** (Choi, Kim and Ahn, [arXiv:2407.13055](https://arxiv.org/abs/2407.13055)) is a CUDA CKKS library. Our
  verifier runs on it.
- **Cerium** (Jayashankar et al., SOSP 2026, [arXiv:2512.11269](https://arxiv.org/abs/2512.11269)) is a multi-GPU CKKS
  compiler and runtime. It reports BERT-Base and the first Llama-3-8B prefill under FHE.
- **Odin** ([arXiv:2609.12378](https://arxiv.org/abs/2609.12378)) is an open-source GPU CKKS pipeline for Llama-3-8B.
- **Cachemir** (Yu et al., IEEE S&P 2027, [arXiv:2602.11470](https://arxiv.org/abs/2602.11470)) packs a growing KV cache
  for encrypted decoding.

Those systems evaluate a frozen model's nonlinearities with whatever approximations it tolerates. We change the
weights so that a cheap, fixed polynomial circuit stays accurate, on a hybrid architecture whose recurrence suits CKKS.
The closest model-side work, fine-tuning a Transformer under HE ([Rho et al., ICLR 2025,
arXiv:2410.02486](https://arxiv.org/abs/2410.02486)), works on a BERT-style model and replaces softmax attention with a
Gaussian kernel. We keep the stock Nemotron architecture and its state-dict keys. Numbers across these papers are not
comparable to ours (models, phases, GPUs and parameters differ), and the approaches compose.

## Disclosures

- **Security.** Estimated ≤129.7 bits (lattice-estimator, MATZOV; MITM hybrids not run on main key; h=32
  encapsulation key estimated 166.0 bits; Cheddar test-only randomness; secret key in-process for verification).
- **Client side.** The 5-token public chat-template prefix (`<|im_start|>system\n<|im_end|>\n`) is encrypted by the
  client from public state. Token embedding, and the final norm and `lm_head` after decryption, run on the client.
  Weights are plaintext to the server.
- **Per-layer parity.** 29 of 42 layers pass the per-block rule (max abs or rel L2 below 1e-4). Layer 41 is at 1.95e-4,
  against a 1.92e-4 float32 floor measured on 028bf61e's fixtures. The decision-level checks are the headline:
  92/92 top-1 and 92/92 top-5 in Demo v2, and KL 2.0e-8 on the single token.
- **IFEval** is a reimplementation without the language-detection check. Check #4 fails on it over seeds 0-2 (above);
  the 510-item screen gives −2.5 (p = 0.07) for Halo-native and −1.8 (p = 0.23) for 028bf61e.
- **Non-finite window.** Under P2 and P3, 1 of 64 WikiText windows at seed 2 is non-finite (0 under P1).
- **Base circuits.** Base under P3 ran the Halo-native `circuits/p3.json`; base under P1 and P2 ran 028bf61e's circuit files.
- **Scope of the encrypted receipts.** One 26-token prompt for the single token, one 58-token prompt for Demo v2. The
  8-user and 1-GPU rows ran the earlier 028bf61e weights.
- **Spend figures** are list price; Modal job costs come from client wall time and are upper bounds.

## Platforms used

| Platform | What ran there | Spend | Source |
| :-- | :-- | --: | :-- |
| **Modal** | Gate experiments, the first full training run (028bf61e), every 3-seed eval of 028bf61e and base, IFEval recovery, ablations (one GPU container at a time) | $99.15 over 144 job launches, estimated from client wall time | `results/gate/modal_ledger.jsonl` |
| **Modal** | Every CKKS verifier receipt: HEonGPU and Cheddar on 1× H100, the 8× H100 receipts, the 8-user batch, Demo v2 and the Halo-native receipts | Itemized per report from `modal billing report`, e.g. Halo-native $13.78, overnight $22.70, Turbo $19.60, Lever 1 $8.74, Demo v2 $7.61, multi-token $4.54, final push $4.35 | `results/ckks/*.md` |
| **Nebius Token Factory** | Teacher answers for the corpus: 54,479 requests to gpt-oss-120b, Nemotron-3-Super-120B, Nemotron-3-Nano-30B, DeepSeek-V4.1-Flash (24 test requests, no rows kept) and Qwen3-30B-A3B (prompt authoring) | $39.39 of a $42 cap (cached input billed at full price, an upper bound) | `results/data/nebius_receipt.json` |
| **Hugging Face (Hub, Jobs)** | The Halo-native run in the stock Halo 1.3.1 image on 1× H200: smoke ($1.18), 2,000-step training ($14.67), calibration + 3-seed eval + IFEval screen ($8.53), two failed starts ($0.18). Private model and dataset repos until release | $24.56 | `results/halo_native/SUMMARY.md`, `FULL_RUN_REPORT.md` |
| **NVIDIA Brev** | Backup GPU platform. An 8× H100 run kit (build, fixture export, teardown watchdog) was written but not used; no receipt in this writeup ran on Brev | $0 | branch `fhe/ws5-brev-scale` |
| Baseten, Daytona | Probed as training backends: Baseten training returned 403, Daytona had no GPU credits. Nothing ran | $0 | `results/final/normfree/compute_probe.json` |

## Reproduce

Inside the Halo 1.3.1 image (`whitehalo shell -- <command>`), from a checkout of this branch:

```bash
G=competition/fhe_nemotron
REV=3d9fb7e8e820020c27c9c151d4630aab616914b6   # mbdalpha/nemotron-3-nano-4b-fhe, Halo-native weights + circuits

# The headline eval: P3 at seed 0 (repeat with --seed 1 and 2; --mode both adds stock ops)
P3=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('mbdalpha/nemotron-3-nano-4b-fhe', 'circuits/p3.json', revision='$REV'))")
FHE_FUSED_CHEBYSHEV=1 python $G/eval_fhe.py --model mbdalpha/nemotron-3-nano-4b-fhe --revision $REV \
  --seed 0 --mode fhe --fhe-config "$P3" --out /tmp/fhe_nemotron_eval/p3_s0.json

# The training run (1x H200, about 2.9 h)
python -m competition.fhe_nemotron.halo_fhe_distill $G/configs/halo_fhe_nemotron4b.yaml

# Encrypted receipts (Modal, 8x H100): plans and commands in results/ckks/HALO_NATIVE_CKKS_H100.md
# This paper
python3 $G/writeup/build_dashboard.py                              # index.html
python3 $G/writeup/build_dashboard.py --fragment /tmp/paper.html   # the <article> only, for a blog
```

## Third-party models, datasets and code

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de` (NVIDIA Nemotron Open Model License).
- Teacher-answer models on Nebius: `openai/gpt-oss-120b`, `nvidia/nemotron-3-super-120b-a12b`,
  `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`; prompt authoring `Qwen/Qwen3-30B-A3B-Instruct-2507`.
- Replay data: `HuggingFaceTB/smoltalk2` (SFT `*_no_think` splits), `HuggingFaceFW/fineweb-edu` (`sample-10BT`),
  `HuggingFaceFW/fineweb-2`, `wikimedia/wikipedia` (`20231101.en`), `Salesforce/wikitext` (`wikitext-103-raw-v1`, train).
- Eval data: `openai/gsm8k` @ `740312ad`, `allenai/ai2_arc` (ARC-Challenge) @ `210d026f`, IFEval, `Salesforce/wikitext`
  test @ `b08601e0`, and our pre-registered `fresh_eval_v1` (`eval_data_prereg/`).
- Code: Cheddar `ddca3f3c` (MIT) with our verifier adapter, HEonGPU `62fa9b92`, lattice-estimator `67e4e7d7`.
