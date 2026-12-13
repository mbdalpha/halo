# Post-training Nemotron-3-Nano-4B in Halo to run under CKKS encryption

**Track:** `ft-nemotron`. **Partner tracks:** Modal, Nebius Token Factory (see [Platforms used](#platforms-used)).
**Team lead:** @mbdalpha
**Base model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`.
**Post-trained model:** `mbdalpha/nemotron-3-nano-4b-fhe`, `main` (weights promoted at `3d9fb7e8`, identical to branch
`halo-native` @ `261af3bc`; weights commit `1a9985b6`).
**Distillation corpus:** `mbdalpha/nemotron-4b-fhe-distill` (data at `b55c8ee8b92937ddf5533fd90e77efc7f3699095`).
**Halo base commit:** `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1).
**Writeup (HTML):** `writeup/index.html`, rebuilt from the receipts by `python3 competition/fhe_nemotron/writeup/build_dashboard.py`;
`--fragment PATH` writes the self-contained `<article class="journal-paper">` alone for a blog post. This file is the
Markdown version of the same writeup. Model and dataset are hosted on Hugging Face Hub.

Every number here comes from a receipt under `competition/fhe_nemotron/results/`, or from Halo's model docs under
`agent-docs/models/`, named next to it.

## Summary

I post-trained Nemotron-3-Nano-4B inside Halo so that all 42 of its layers run end to end under CKKS homomorphic
encryption: one training run lifts composite accuracy under the all-polynomial circuit from 38.9 to 67.5 (+28.6
points), one token through all 42 layers takes 6.32 s on 8× H100 (6.49 s with the Mamba state refresh), and a live
92-step encrypted decode matches the plaintext run of the same circuit at 92/92 on top-1. A stock language model cannot
do this, because CKKS evaluates only additions and multiplications, so every nonlinear op must become a fixed
polynomial. Substituting polynomials for Nemotron-3-Nano-4B's norms, activations, Mamba-2 decays and attention
softmaxes drops its composite accuracy from 72.7 ± 1.3 to 38.9 ± 1.1. I extended Halo's distillation trainer so that
the model stays accurate as that polynomial circuit, then ran the circuit encrypted on H100s.

One training run, scored on three evaluation subsamples, reaches composite **67.5 ± 0.8** with all 42 layers
polynomial, **+28.6 ± 1.6** points over the base model on the same items, and keeps 70.6 ± 1.9 with stock ops.
(`results/halo_native/eval_3seed_halo_native.json`)

The +28.6-point benchmark gain measures plaintext execution of the fixed full-polynomial circuit, calibrated on the
post-trained model and applied identically to both models (base self-calibration was tested on the partial-polynomial
stages only). The encrypted verifier establishes 92/92 decision-level parity on one 92-step trajectory (52 prefill + 40
generated tokens); benchmark-wide encrypted accuracy remains unmeasured.

Encrypted on 8× H100 at an estimated ≤129.7-bit security, one token through all 42 layers takes **6.32 s** (6.49 s
with the Mamba state refresh amortized), and the decrypted next token and its top-5 order equal the PyTorch reference
at KL 2.0e-8. On one H100 the same full circuit takes 14.1 s/token, measured on the v1 prototype's weights.
(`results/ckks/halo_native_ckks_summary.json`)

A live encrypted decode runs 92 encrypted steps, 52 prefill steps and 40 generation steps, and matches the PyTorch run
of the same circuit on **92/92 top-1 and 92/92 top-5 order**, across 9 encrypted SSM-state refreshes, at 6.617
s/token. The decrypted answer is "The train travels 180 km in the first 3 hours. It travels 80 km in the next 2 hours.
In total, it travels 260 km." (`results/ckks/receipt_cheddar_halo_demo2_8xh100_d8.json.gz`)

## Introduction

Most encrypted-inference work takes the model as given and makes the cryptography faster. This project changes the
weights instead. I post-train Nemotron-3-Nano-4B inside Halo so that it stays accurate when every one of its 42 layers
runs as the polynomial circuit CKKS evaluates, then run that circuit encrypted on H100s and check each decrypted output
against the PyTorch run of the same circuit. The method section builds the circuit, trains the model into it by
extending Halo's distillation trainer, and describes the verifier that runs all 42 layers encrypted.
[What I achieved and what comes next](#what-i-achieved-and-what-comes-next) sums up the result and the next steps,
including the experiments that fell short: a failed attempt to remove norms and a decay polynomial that missed its
pre-registered gate.

### Threat model

The client holds the secret key. It embeds and encrypts the prompt, sends ciphertexts, and receives the encrypted
output of the last layer, which it decrypts before applying the final norm and `lm_head`. The server holds the weights
in plaintext and evaluates all 42 layers on ciphertexts; it is assumed honest-but-curious and learns the prompt's
length and the timing, not its content or the answer. The weights are not hidden from the server, and the client
encrypts a short public chat-template prefix from public state. The receipts are verification runs: the secret key sits
in the same process so every step can be checked against PyTorch, and Cheddar draws test-only randomness. Security is a
lattice-estimator figure for the parameter set (≤129.7 bits), not a deployment audit.

## Why a stock LLM breaks under CKKS

A CKKS circuit has a fixed depth budget. Each ciphertext multiplication uses one level, and when the levels run out a
bootstrap (17.3 ms on Cheddar on an H100) refreshes the ciphertext. Every nonlinear op must therefore become a
polynomial of bounded degree on a bounded interval, and two failures follow from that.

The first is that a polynomial blows up outside its interval. A degree-7 Chebyshev fit of `1/sqrt(v)` is accurate on
its range and grows like `T_7` past it, to 1e8 and beyond. Judged with no clamp, a gate pilot with 0.03% of norm inputs
out of range produced non-finite outputs that wiped the SSM state for the rest of the sequence.
(`results/gate/reports/gate-v2/SUMMARY.md`)

The second is that calibration on stock activations does not transfer. Fitting layer *i*'s interval on stock
activations ignores that layers 0..*i*−1 are already polynomial, so later layers see inputs far outside the ranges they
were fitted on.

The base model shows the cost. Under the post-trained model's circuits it scores composite 39.9 ± 1.1 with polynomial
norms and decays, 40.5 ± 1.2 with polynomial activations added, and 38.9 ± 1.1 with every op polynomial, and 1 to 6 of
its 64 WikiText windows per evaluation subsample overflow under the full polynomial circuit. Calibrated on itself it
stays finite but scores no higher (36.8 / 38.4 at seed 0 for the first two circuits), so the loss is in the weights.
(`results/final/SUMMARY.md`)

## Why Nemotron-3-Nano-4B (and not the other Halo competition models)

Three properties decide whether a model can run as a CKKS circuit at all: whether its computation depends on data in a
way the server cannot see, how many softmaxes it evaluates per token and over how much context, and whether one
token's hidden state fits one ciphertext. The table sets the other models Halo supports against Nemotron-3-Nano-4B,
using only what Halo's model pages state; `build_dashboard.py` fails if a number in a row is missing from the page it
cites. The last column counts the expert FFNs a token evaluates in plaintext and under CKKS, where routing cannot
branch.

| Model | Source | Token mixing | MLP | Expert FFNs per token: plaintext → oblivious |
| :-- | :-- | :-- | :-- | :-- |
| **Nemotron-3-Nano-4B (this project)** | receipts | 42 layers: 21 Mamba-2, 17 MLP, 4 NoPE attention | ungated ReLU², hidden 3,136 | dense |
| Nemotron 3.5 Lightning 30B-A3B | `nemotron-h.md` | 52 layers: 23 Mamba-2, 23 MoE, 6 attention | gateless experts + 1 shared, hidden 2688 | 6 of 128 → all 128 (21×) |
| Nemotron 3.5 Super VL 120B-A12B | `nemotron-h.md` | 88 layers: 40 Mamba-2, 40 MoE, 8 attention | gateless experts + 1 shared, hidden 4096 | 22 of 512 → all 512 (23×) |
| GPT-OSS-20B | `gpt-oss.md` | attention with sinks, RoPE | clamped SwiGLU experts (2 per rank at EP=16) | top-k of 32 → all 32 |
| Gemma 4 26B-A4B | `gemma4.md` | sliding and global attention, RoPE; 30 MoE layers | tanh-GeGLU experts + a dense GeGLU MLP per layer | top-k → all experts |
| Mistral Small 4 119B | `mistral4.md` | MLA attention, YaRN RoPE | SwiGLU experts + 1 shared | 4 of 128 → all 128 (32×) |
| Muse Spark Open 816B-A42B | `muse-spark.md` | 62 MoE layers | experts, no shared, hidden 8192 | 8 of 256 → all 256 (32×) |
| Ministral 3 8B | `ministral3.md` | GQA attention in every layer, YaRN RoPE | SwiGLU | dense |
| Gemma 4 E2B / E4B | `gemma4.md` | sliding and global attention, RoPE | tanh-GeGLU | dense |
| Muse Glimmer 30B | `muse-glimmer.md` | 52 attention layers: 3 of every 4 sliding-window with RoPE, 13 NoPE | SwiGLU | dense |

A mixture-of-experts layer computes y = Σ_{e ∈ TopK(r(x))} g_e(x) E_e(x), where the set of experts depends on the router
logits r(x). Under CKKS those logits are encrypted, and the server cannot branch on a ciphertext without revealing which
experts a token chose. The oblivious equivalent is y = Σ_e m_e(x) g_e(x) E_e(x) over all E experts, with m_e a
polynomial approximation of the indicator that r_e(x) is among the k largest. Every expert FFN then runs for every
token, E/k times the plaintext expert work, and the indicator needs encrypted comparisons on top: k successive maxima
over E logits take k(E − 1) of them, each a high-degree sign polynomial that spends levels before any expert output can
be combined. That rules out GPT-OSS-20B, Gemma 4 26B-A4B, Mistral Small 4, Muse Spark Open and the larger Nemotron 3.5
models, whose Mamba-2 layers would otherwise suit CKKS.

The dense models avoid routing but attend in every layer. Ministral 3 8B, Gemma 4 E2B / E4B and Muse Glimmer 30B
evaluate a softmax in each decoder layer over a key-value cache that grows with the context, so the encrypted work per
token grows with its position, and most of their layers rotate queries and keys by position-dependent RoPE angles. Muse
Glimmer, for instance, has 52 attention layers. In this project's circuit, making just the 4 attention softmaxes
polynomial costs 236 more levels and 22 more refreshes per token (`results/final/SUMMARY.md`). Their gated MLPs
(SwiGLU, GeGLU) also need a second up-projection and one more ciphertext product per layer than an ungated activation.

Nemotron-3-Nano-4B avoids all three costs. Its 21 Mamba-2 layers decode by a linear recurrence,
`h_t = a_t h_{t-1} + b_t x_t`: with the decay and gates polynomial, a step is rotations, products and additions on a
fixed-size state, with no growing cache and no softmax. Its 17 MLP layers apply one ungated ReLU², and only 4 layers
(12, 17, 24 and 32) attend, all without positional embeddings, so there is no rotary embedding to evaluate encrypted.

The hidden state also fits one ciphertext. The ring degree N = 2^16 gives N/2 = 32,768 complex slots. The verifier pads
the 3,136-wide hidden state to the next power of two, 4,096, so the residual stream repeats with period 4,096 and a
slot rotation acts as a cyclic shift of the hidden vector, which the diagonal matrix-vector product relies on. That
leaves 8 periods per ciphertext, which the batched latency row fills with 8 users. A model wider than 4,096, such as
Muse Spark Open, would need a longer period, fewer users per ciphertext and proportionally more diagonals per
matrix-vector product. (`results/ckks/receipt_p1c-baseline-rerun-gpu.json`, `results/ckks/OVERNIGHT_SPEED_H100.md`)

## Method

### 1. Adjusting the framework to fit CKKS

Each RMSNorm and Mamba group norm becomes a soft norm: `1/sqrt(v)` is replaced by a degree-15 polynomial fitted by
weighted least squares so that `sqrt(v) p(v) ≈ 1` across the domain, followed by one Newton step, 8 levels per norm.
Each layer's intervals are then fitted on the activations it sees with every earlier layer already polynomial
(`seq_calibrate.py`). For the activations, a pre-registered sweep (finite outputs, perplexity within 1%, chat KL within
10%) found degree 127 the lowest that passes for both ReLU² and SiLU on these weights (`results/full/SUMMARY.md`).
Attention becomes a degree-7 exp kernel on first-key-shifted scores, squared 5 times with a division by the row sum
after each squaring (a degree-31 1/z plus 2 Newton steps) (`results/final/P3_FULL_POLY_PROBE.md`).

These pieces nest into three circuits. The headline results use the full polynomial circuit, which leaves no exact
op; the other two are partial-polynomial intermediate checks. The refresh column is a schema estimate at 11 usable levels per refresh;
[Where the bootstraps go](#deeper-software-and-co-design-optimizations) reconciles it with the verifier's bootstraps.

| Circuit | Polynomial ops | Held exact | CKKS levels | Est. refreshes / token |
| :-- | :-- | :-- | --: | --: |
| Partial: norms + decays | 43 block/final norms, 21 Mamba gated norms, 21 Mamba decays | ReLU², SiLU, attention | 689 | 63 |
| Partial: + activations | the above + ReLU² and SiLU at degree 127 | attention | 955 | 87 |
| **Full polynomial** | the above + the 4 attention softmaxes | none | 1191 | 109 |

### 2. Post-training inside Halo (`halo_fhe_distill.py`, `configs/halo_fhe_nemotron4b.yaml`)

I extended Halo in two places and left the rest stock. `FHECircuitDistillationTrainer` subclasses
`DistributedTeacherDistillationTrainer` and adds variance, range and stability regularizers to its forward-KL loss
against the frozen base model. A `TrainerCallback` runs the student on the norms-and-decays partial-polynomial circuit as judged (alpha 1 from step 0,
no clamps), alternates those micro-batches with stock-op anchor micro-batches against the same teacher to keep the
plaintext model close to base, and recalibrates the circuit at steps 501, 1001 and 1501. The run used the stock
`public.ecr.aws/whitecircle/halo:hopper-1.3.1` image on one H200 through HF Jobs: 2,000 steps × 16 conversations, lr
1.5e-5, training seed 0, 10,330 s, peak 66.24 GiB. (`results/halo_native/FULL_RUN_REPORT.md`)

A v1 custom-loop prototype of the same recipe ran before this one and is kept on the Hub as tag `v1-custom-loop`. The
Halo run's step 1 reproduces its circuit statistics to every logged digit, and its training curves track within 2%. The
one difference is that 143 of 16,000 circuit rows went non-finite in the Halo run against 4, almost all before step
1000. All three circuits were then recalibrated downstream of themselves on the final weights (`circuits/p1.json`,
`p2.json`, `p3.json` on the Hub; sha256 `63f330c2`, `970ac916`, `381d9933`).

### 3. A CKKS verifier for all 42 layers

The verifier (`ckks_verify/`) runs every block under real CKKS encryption on H100s and checks each decrypted output
against the PyTorch student. It runs on Cheddar (`ddca3f3c`, MIT), whose h = 192 modulus chain estimates at 125.5 bits
under MATZOV; regenerated with `dnum 8` at the same levels, the main key estimates at ≤129.7 bits. Five changes made the
full circuit tractable: state-major Mamba-2 packing, slim bootstrapping pre-compensated for its deterministic error,
weights kept on the GPU in bf16 and encoded on the fly, hoisted rotations, and sharding over 8 GPUs, with the SSM state
refreshed under encryption across decode steps from ranges set on calibration prompts.

Together they bring one token through all 42 full-polynomial layers to 14.1 s on one H100 (measured on the v1
prototype's weights) and 6.32 s on 8× H100 (6.49 s with the state refresh amortized). An early single-H100 pilot on
HEonGPU (`62fa9b92`) took 129.3 s for a smaller circuit. A live 92-step encrypted decode matches PyTorch on top-1 and on
top-5 order at every step. The receipt for each optimization is under `results/ckks/`.

### 4. A clean distillation corpus (`results/data/`)

The corpus holds 86,974 rows: 33,306 synthetic teacher answers generated through Nebius Token Factory, and replayed
train splits of public instruction and pretraining data. `dedup_verify.py` audited it against every evaluation set,
including the pre-registered `fresh_eval_v1`, and removed 10 rows on 13-gram matches before release. The final re-audit
finds 0 exact, 0 13-gram and 0 Jaccard overlaps.

## Results

### Accuracy (`results/halo_native/eval_3seed_halo_native.json`)

There is one training run (training seed 0). `eval_fhe.py` scores it, and the base model, on three evaluation
subsamples drawn with seeds 0, 1 and 2: each subsample has 200 GSM8K, 250 ARC-Challenge and 100 IFEval items and 64
WikiText-103 windows, plus the fixed fresh_eval_v1 (250 graded items, so its std is 0). Decoding is greedy with
reasoning off, and circuit rows run at alpha 1 with no clamps. Composite is the mean of the four accuracies. A ± is the
sample standard deviation over the three subsamples, so it measures item-sampling variance, not training variance.
Paired deltas compare the two models on the same items in each subsample, and each p is a two-sided exact sign test on
the items one model gained and the other lost, pooled over subsamples with each item counted once.

| Model | Composite | GSM8K | ARC-C | IFEval strict | fresh_eval_v1 | WikiText-103 ppl |
| :-- | --: | --: | --: | --: | --: | --: |
| **Full polynomial CKKS circuit (42/42 layers, 1,191 levels)** | | | | | | |
| Base | 38.9 ± 1.1 | 54.0 ± 2.2 | 51.1 ± 1.0 | 34.0 ± 3.6 | 16.4 | undefined |
| **Post-trained** | **67.5 ± 0.8** | 85.2 ± 0.3 | 79.5 ± 3.6 | 79.3 ± 0.6 | 26.0 | 14.33 ± 0.26 (seeds 0,1) |
| paired Δ | +28.6 ± 1.6 | +31.2 ± 2.4 | +28.4 ± 4.1 | +45.3 ± 4.0 | +9.6 | - |
| **Standard PyTorch ops (plaintext ceiling)** | | | | | | |
| Base | 72.7 ± 1.3 | 90.2 ± 1.3 | 84.0 ± 3.2 | 87.0 ± 1.0 | 29.6 | 13.52 ± 0.17 |
| Post-trained | 70.6 ± 1.9 | 88.7 ± 3.3 | 83.1 ± 3.2 | 81.7 ± 4.0 | 29.2 | 13.88 ± 0.16 |
| paired Δ | −2.0 ± 0.9 | −1.5 ± 2.2 | −0.9 ± 0.2 | −5.3 ± 3.8 | −0.4 | +0.36 ± 0.01 |

Base is `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`; post-trained is `mbdalpha/nemotron-3-nano-4b-fhe` on Hub `main`. The
intermediate partial-polynomial circuits score 67.3 (polynomial norms and decays only) and 67.2 (plus polynomial
activations) for the post-trained model. The full JSON receipts, including the v1 custom-loop parity check, are under
`results/`.

Under standard PyTorch ops, the post-trained model stays within 1.5 points of base on GSM8K, ARC-Challenge and
fresh_eval_v1, while IFEval differs by −2.5 across all 510 gradable items (p = 0.072, two-sided exact sign test) and
−5.3 ± 3.8 across the three 100-item evaluation subsamples (p = 0.017).

Each circuit costs the post-trained model 3.2 to 3.5 composite points against its own stock ops. Under the
activations partial-polynomial and full polynomial circuits, 1 of 64 WikiText windows at seed 2 is non-finite, so those
perplexity means are undefined over all three subsamples; the full polynomial circuit's finite seeds give 14.14 and
14.51. The base rows under the partial-polynomial circuits ran the v1 prototype's circuit files of the same recipe;
base under the full polynomial circuit ran the post-trained model's `circuits/p3.json`.

### Encrypted latency (`results/ckks/`)

The table keeps four endpoints: the first pilot, the final configuration on one H100, and the final configuration on
eight H100s serving one user and serving 8 users from one ciphertext. Each row times one token through all 42
encrypted layers, online and with the Mamba state refresh amortized at the measured cadence. Per-user latency is how
long each user waits for a token; aggregate throughput counts every user's tokens, so the two differ only when users
share a ciphertext. Each cell gives the online figure, then the figure with the refresh amortized.

| Configuration | Circuit | Weights | Security | Per-user latency (s) | Per-user tok/s | Aggregate tok/s |
| :-- | :-- | :-- | :-- | --: | --: | --: |
| Initial naive baseline, 1× H100 | smaller pilot circuit, summed per layer | pilot circuit | HEonGPU sec128 preset | 68.55 / 129.32 | 0.015 / 0.008 | 0.015 / 0.008 |
| Final optimized, 1× H100 | full polynomial, 42 layers | v1 prototype | ≤129.7 bits | 12.94 / 14.10 | 0.077 / 0.071 | 0.077 / 0.071 |
| **Final 8× H100, single user** | full polynomial, 42 layers | **Post-trained** | ≤129.7 bits | **6.32 / 6.49** | **0.158 / 0.154** | **0.158 / 0.154** |
| Final 8× H100, 8 users per ciphertext | full polynomial, 42 layers | v1 prototype | ≤129.7 bits | 15.25 / 16.43 | 0.066 / 0.061 | **0.525 / 0.487** |

Receipts: `gpu_summary_final.json` (pilot), `receipt_cheddar_l23_l3_1xh100_d8.json.gz` (1× H100),
`halo_native_ckks_summary.json` (8× H100, single user), `overnight_summary_h100.json` (8 users), all under
`results/ckks/`. Each optimization between the pilot and the final configurations has its own report in the same
directory.

On one H100 the full 42-layer circuit takes 14.10 s/token (12.94 s online), measured on the v1 prototype's weights.
The post-trained weights ran on 8× H100 only: 6.32 s online and 6.49 s with the state refresh amortized. The pilot's
129.3 s is a smaller circuit on HEonGPU, summed per layer, a starting point rather than a like-for-like baseline. With
8 users in one ciphertext, each user waits 15.25 s for a token (0.066 tok/s per user), while the batch delivers 0.525
tok/s across all 8 users, 1.91 s per token amortized (2.05 s with the refresh); every lane decrypts its own top-1 with
the top-5 in order. The post-trained 8× token is 0.59 s slower online than the v1 prototype's 5.73 s on the same chain:
the bootstraps are identical to the hundredth of a millisecond, and the extra time sits in the phases GPU 0 shares with
its peers. Different 8× nodes ran the two receipts, so the cause is inferred, not isolated.

### All 42 layers encrypted (`receipt_cheddar_halo_8xh100_42l_d8.json.gz`)

| | measured |
| :-- | --: |
| One warm token, 42 layers, 8× H100 | 6.318 s (cold 10.726 s) |
| SSM state refresh (630 bootstraps over 8 GPUs), every 10 tokens | 1.771 s |
| Bootstraps per token | 170 × 17.26 ms = 2.935 s, all on GPU 0 |
| Layers passing the per-block rule (max abs or rel L2 below 1e-4) | 29 of 42 |
| Layer-41 rel L2 | 1.95e-4 (the v1 prototype's exact-arithmetic stand-in, same prompt: 1.92e-4) |
| Next token | ` The`, top-5 in the same order as PyTorch |
| KL, PyTorch to decrypted | 2.0e-8 |

The error does not compound: rel L2 stays between 6.1e-5 and 2.0e-4 across all 42 layers while the residual stream
grows to a max abs of 631. On the v1 prototype's fixtures the exact-arithmetic stand-in meets the encrypted run on
layers 39-41, so the final error is set by the float32 reference and the polynomials, not by CKKS noise. No
exact-arithmetic stand-in was run for the post-trained weights.

### A live encrypted answer (`receipt_cheddar_halo_demo2_8xh100_d8.json.gz`)

Prompt: "A train travels at 60 km per hour for 3 hours and then at 40 km per hour for 2 hours. How far does it travel
in total? Answer in two short sentences." It was picked by a rule fixed before the run and is not in the calibration
set. Of the 58 chat tokens, the client encrypts the state of the 5 public chat-template tokens, and the other 53 enter
the circuit encrypted: 52 teacher-forced prefill steps, then a generation step that takes the last prompt token and
emits the first answer token, then 39 more generation steps, for 92 encrypted steps and 40 generated tokens. The client
decrypts only layer 41's output and applies the final norm and `lm_head`.

| | measured |
| :-- | --: |
| Top-1 match: prefill / generated / total | 52/52 / 40/40 / **92/92** |
| Top-5 in the same order | **92/92** |
| SSM-state refreshes under encryption | 9, 1.55 s each on 8 GPUs |
| Mean step, refreshes included | 6.617 s/token (0.151 tok/s) |
| KL, median / max | 9.7e-9 / 1.81e-6 (step 49, chat-template tail) |
| Smallest PyTorch top-1 margin | 0.104 (step 40), decrypted correctly |

The plaintext stand-in of the same verifier matched 92/92 first, with max KL 4.8e-8. The decrypted text equals the
PyTorch full-polynomial chain's and the HF-generate full-polynomial student's word for word.

## What I achieved and what comes next

The method and results above show a post-trained 4B model whose every layer runs as one polynomial CKKS circuit,
verified encrypted end to end. The experiments below measure where that circuit still loses accuracy and time; each
points at a next step.

### Deeper software and co-design optimizations

**Where the bootstraps go.** Each token runs 170 bootstraps: Mamba blocks 104, MLP blocks 34 and attention blocks 32.
They take 2.93 of the 6.32 s, all on GPU 0. The circuit table's 109 refreshes per token is a schema estimate that
spends all 11 usable levels of every refresh. The verifier refreshes at fixed sites instead, so it needs 149 refresh
sites, and 21 of them take a second, correcting bootstrap, for 170 in all. 41 sites are block inputs, because a soft
norm needs more levels than the residual stream arrives with; 21 (42 bootstraps) are the gated product before each
Mamba group norm; the rest serve activations and attention. (`results/final/NORMFREE_CODESIGN.md`,
`results/final/P3_FULL_POLY_PROBE.md`)

**Closing the remaining accuracy gap.** The full polynomial circuit costs the post-trained model 3.2 composite points
against its own stock ops. A leave-one-exact ablation on the v1 prototype (seed 0) holds one op family exact under the
full polynomial circuit. Holding only the Mamba-2 decay exact closes 71% of its GSM8K+ARC gap to stock ops and 72% of the ppl gap; every other
family closes at most 8% of the GSM8K+ARC gap. (`results/final/P3_GAP_ABLATION.md`) An unclamped degree-15
`poly_selective` decay (a per-head polynomial in the input-dependent step) fitted to the trained weights recovers 74%
of the ppl gap but only 45% of GSM8K+ARC, below its pre-registered 50% gate; the pre-registered degree 7 was
numerically unstable. (`results/final/P3_SELECTIVE.md`) The decay is where the gap lives, so the next step with more
time and compute is to train a selective decay polynomial jointly with the model inside Halo, rather than fit one to
fixed weights.

**Fewer levels and fewer bootstraps.** A per-neuron power-of-two rescale of `up_proj` rows and `down_proj` columns
leaves stock logits bit-identical and makes degree-31 ReLU² lossless zero-shot on all 17 MLPs, and degree-31 SiLU on 13
of 21 Mamba layers. It saves ciphertext products (a projected 1.16×) but no bootstraps on its own.
(`results/final/LOWDEG_ACT_PROBE.md`) A static (degree-0) norm costs no level, so its refresh disappears. Static
pre-block norms fail: zero-shot, every pre-norm family breaks the model, and 300 training steps did not save the MLP
pre-norms. A static norm passes a token's amplitude r through unchanged. ReLU² then grows it with r² into the residual
stream, which compounds layer to layer, and Mamba's `y = C(Bx)` grows with r³ until its group norm. A group norm instead
feeds `out_proj`, which is linear in r (inferred in the report). Static Mamba group norms survive on 20 of 21 Mamba
layers (layer 0 stays soft), modeled at 170 → 130 bootstraps and 5.73 → 4.86 s/token on 8× H100, at −3.0 GSM8K and
−3.6 ARC-C against the v1 prototype under the full polynomial circuit (one evaluation subsample). Not yet run encrypted.
(`results/final/NORMFREE_CODESIGN.md`) Both results point the same way: a longer norm-free co-design run, trained with
the lower-degree activations in the circuit from the start, would cut multiplicative depth and remove bootstraps
directly instead of making each one cheaper.

**Packing and parallelism.** Two engineering steps need no change to the model. Tighter slot packing would put more of
each ciphertext's 32,768 slots to work per user, and distributing the bootstraps across GPUs would relieve GPU 0, which
today runs every one of them. A `log Δ = 35` chain would also free levels; it estimates at 139.5 bits on the main key,
but its precision was not measured, so every receipt stays on `log Δ = 40`. (`results/ckks/log35_probe_summary.json`)

### Newer GPUs and custom FHE hardware

Theodosian (Choi et al., ISPASS 2026, [arXiv:2512.18345](https://arxiv.org/abs/2512.18345)) finds every CKKS
bootstrapping kernel bound by GPU high-bandwidth-memory bandwidth, even with a large L2 cache. Here the 170 bootstraps of
one token take 2.93 s on GPU 0, 17.26 ms each and 46% of the token. Bootstraps are therefore the part of this workload
that newer hardware speeds up most directly. GPUs with faster HBM3e memory, such as Blackwell-class parts, raise the
bandwidth those kernels wait on with no change to the circuit. Custom FHE accelerators go further: with enough on-chip
SRAM to keep evaluation keys and twiddle factors on the die, a bootstrap no longer streams them from off-chip memory,
which removes the memory wall rather than raising it. No receipt here measures either, so I make no speedup claim.

### Scaling to larger models and architectural implications

Nothing in the recipe is specific to 4B parameters: calibrate each layer downstream of the polynomial layers before it,
distill the model into the circuit inside Halo, and verify the circuit layer by layer under encryption. What changes
with scale is cost. More layers mean more levels and more bootstraps per token, and a wider hidden state means more
diagonals per matrix-vector product and fewer users per ciphertext once it outgrows 4,096 slots. How far the recipe goes
from 7B to 70B and beyond depends mostly on the architecture.

- **Dense hybrid SSM with sparse NoPE attention**, like Nemotron-3-Nano-4B, scales cleanly. Each Mamba layer carries a
  constant-size recurrent state, so encrypted work per token does not grow with context, and a few attention layers
  without positional embeddings keep the softmax count, and the depth it costs, small.
- **Pure dense Transformers** hit two walls. The key-value cache grows with the context, so encrypted work per token
  grows with position, and every layer evaluates a softmax, whose polynomial depth and bootstraps multiply by the layer
  count.
- **Sparse mixture-of-experts models** hit a cryptographic wall. The server cannot branch on an encrypted routing
  decision without revealing which experts a token chose, and with it something about the prompt, so an encrypted layer
  must evaluate every expert and combine them obliviously (see the model table above). The sparsity that makes them
  cheap in plaintext does not survive encryption.

## Related work

Changing a network so that encryption can evaluate it is an old idea. CryptoNets (Gilad-Bachrach et al., ICML 2016)
trained a small CNN with square activations to run under leveled HE. THE-X (Chen et al., Findings of ACL 2022) replaced
BERT's softmax, GELU and LayerNorm with HE-friendly approximations and fine-tuned the model around them, and MPCFormer
(Li et al., ICLR 2023) distilled BERT into a student with MPC-friendly quadratic approximations of GELU and softmax.
Fine-tuning a Transformer under HE ([Rho et al., ICLR 2025, arXiv:2410.02486](https://arxiv.org/abs/2410.02486)) works
on a BERT-style model and replaces softmax attention with a Gaussian kernel. Those works target encoders or small CNNs,
and most keep some nonlinearity outside the encrypted circuit or change the architecture.

Encrypted LLM inference so far takes the model as given and speeds up the cryptography. Cheddar (Choi, Kim and Ahn,
[arXiv:2407.13055](https://arxiv.org/abs/2407.13055)) is a CUDA CKKS library, and the verifier here runs on it. Cerium
(Jayashankar et al., SOSP 2026, [arXiv:2512.11269](https://arxiv.org/abs/2512.11269)) is a multi-GPU CKKS compiler and
runtime that reports BERT-Base and the first Llama-3-8B prefill under FHE. Odin
([arXiv:2609.12378](https://arxiv.org/abs/2609.12378)) is an open-source GPU CKKS pipeline for Llama-3-8B, and Cachemir
(Yu et al., IEEE S&P 2027, [arXiv:2602.11470](https://arxiv.org/abs/2602.11470)) packs a growing KV cache for encrypted
decoding. They evaluate a frozen model's nonlinearities with whatever approximations it tolerates.

This project's contribution is narrower than either line: it post-trains a 4B hybrid Mamba-2/attention decoder so that
all 42 of its 42 layers run as one all-polynomial CKKS circuit, keeps the stock Nemotron architecture and state-dict
keys, and verifies that circuit end to end under encryption. Numbers across these papers are not comparable to these
(models, phases, GPUs and parameters differ), and the approaches compose.

## Limitations and disclosures

- **Security.** Estimated ≤129.7 bits (lattice-estimator, MATZOV; MITM hybrids not run on main key; h=32
  encapsulation key estimated 166.0 bits; Cheddar test-only randomness; secret key in-process for verification).
- **Client side.** The 5-token public chat-template prefix (`<|im_start|>system\n<|im_end|>\n`) is encrypted by the
  client from public state. Token embedding, and the final norm and `lm_head` after decryption, run on the client.
  Weights are plaintext to the server.
- **Per-layer parity.** 29 of 42 layers pass the per-block rule (max abs or rel L2 below 1e-4). Layer 41 is at 1.95e-4,
  against a 1.92e-4 float32 floor measured on the v1 prototype's fixtures. The decision-level checks lead: 92/92 top-1
  and 92/92 top-5 in the encrypted decode, and KL 2.0e-8 on the single token.
- **IFEval.** IFEval is a reimplementation without the language-detection check. With stock ops the post-trained model
  trails base on IFEval by −5.3 ± 3.8 points on the three evaluation subsamples (5 items gained, 17 lost, two-sided
  exact sign test p = 0.017), more than my internal 3-point threshold for the general regression check. Over all 510 gradable items the gap is −2.5
  (p = 0.07); the v1 prototype's is −1.8 (p = 0.23).
- **Non-finite window.** Under the activations partial-polynomial and full polynomial circuits, 1 of 64 WikiText
  windows at seed 2 is non-finite for the post-trained model (0 under the norms-and-decays circuit).
- **Base circuits.** Base under the full polynomial circuit ran the post-trained model's `circuits/p3.json`; base
  under the partial-polynomial circuits ran the v1 prototype's circuit files.
- **Scope of the encrypted receipts.** One 26-token prompt for the single token, one 58-token prompt for the encrypted
  decode. The 8-user and 1-GPU rows ran the v1 prototype's weights.
- **Spend figures** are list price; Modal job costs come from client wall time and are upper bounds.

## Platforms used

| Platform | What ran there | Why there | Spend | Source |
| :-- | :-- | :-- | --: | :-- |
| **Modal** | Training and evaluation: gate experiments, the v1 custom-loop prototype's training run, the prototype's 3-subsample evals and the base model's stock-ops and partial-polynomial evals, IFEval recovery and ablations, one GPU container at a time. Encrypted verification: every CKKS receipt in this project, from the 1× H100 pilot to the 8× H100 single-user, 8-user and encrypted-decode runs | Fast on-demand 1× and 8× H100 containers for CKKS verification and ablations, billed per second | About $172 in all: training and evaluation $99.15 over 144 job launches, estimated from client wall time; encrypted verification $72.58, itemized per report from `modal billing report`: post-trained receipts $13.78, verifier speed rounds $22.70 and $19.60, encrypted decode $7.61, multi-token decode $4.54, closing verification $4.35 | `results/gate/modal_ledger.jsonl`, `results/ckks/*.md` |
| **Nebius Token Factory** | Teacher answers for the corpus: 54,479 requests to gpt-oss-120b, Nemotron-3-Super-120B, Nemotron-3-Nano-30B, DeepSeek-V4.1-Flash (24 test requests, no rows kept) and Qwen3-30B-A3B (prompt authoring) | High-throughput open-weight teacher synthesis | $39.39 of a $42 cap (cached input billed at full price, an upper bound) | `results/data/nebius_receipt.json` |
| **Hugging Face (Hub, Jobs)** | The post-training run, its calibration and 3-subsample evals, the base model's full-polynomial 3-subsample eval and the clean-clone audit, in the stock Halo 1.3.1 image on 1× H200: smoke ($1.18), 2,000-step training ($14.67), calibration + 3-subsample eval + IFEval screen ($8.53), two failed starts ($0.18), base full-polynomial 3-seed eval ($2.43), clean-clone Halo 1.3.1 audit ($1.37). Model and dataset hosted on Hugging Face Hub | Native Halo 1.3.1 H200 training jobs, and public model and dataset hosting | $28.36 | `results/halo_native/SUMMARY.md`, `FULL_RUN_REPORT.md`, `results/final/AUDIT_PREFLIGHT.md` |

## Reproduce

Inside the Halo 1.3.1 image (`whitehalo shell -- <command>`), from a checkout of this branch:

```bash
G=competition/fhe_nemotron
REV=3d9fb7e8e820020c27c9c151d4630aab616914b6   # mbdalpha/nemotron-3-nano-4b-fhe, post-trained weights + circuits

# The headline eval: the full polynomial circuit at seed 0 (repeat with --seed 1 and 2; --mode both adds stock ops)
CIRCUIT=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('mbdalpha/nemotron-3-nano-4b-fhe', 'circuits/p3.json', revision='$REV'))")
FHE_FUSED_CHEBYSHEV=1 python $G/eval_fhe.py --model mbdalpha/nemotron-3-nano-4b-fhe --revision $REV \
  --seed 0 --mode fhe --fhe-config "$CIRCUIT" --out /tmp/fhe_nemotron_eval/p3_s0.json

# The training run (1x H200, about 2.9 h)
python -m competition.fhe_nemotron.halo_fhe_distill $G/configs/halo_fhe_nemotron4b.yaml

# Encrypted receipts (Modal, 8x H100): plans and commands in results/ckks/HALO_NATIVE_CKKS_H100.md
# This writeup
python3 $G/writeup/build_dashboard.py                                # index.html
python3 $G/writeup/build_dashboard.py --fragment /tmp/writeup.html   # the <article> only, for a blog
```

## Third-party models, datasets and code

- Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de` (NVIDIA Nemotron Open Model License).
- Teacher-answer models on Nebius: `openai/gpt-oss-120b`, `nvidia/nemotron-3-super-120b-a12b`,
  `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`; prompt authoring `Qwen/Qwen3-30B-A3B-Instruct-2507`.
- Replay data: `HuggingFaceTB/smoltalk2` (SFT `*_no_think` splits), `HuggingFaceFW/fineweb-edu` (`sample-10BT`),
  `HuggingFaceFW/fineweb-2`, `wikimedia/wikipedia` (`20231101.en`), `Salesforce/wikitext` (`wikitext-103-raw-v1`, train).
- Eval data: `openai/gsm8k` @ `740312ad`, `allenai/ai2_arc` (ARC-Challenge) @ `210d026f`, IFEval, `Salesforce/wikitext`
  test @ `b08601e0`, and my pre-registered `fresh_eval_v1` (`eval_data_prereg/`). IFEval is `google/IFEval` @
  `966cd895`, with the strict checks reimplemented without language detection.
- Pilot, calibration and held-out chat data: `HuggingFaceH4/ultrachat_200k` (MIT), also the source of the encrypted
  prompts; `openai/gsm8k` and `allenai/ai2_arc` train splits for pilots and calibration.
- Code: Cheddar `ddca3f3c` (MIT) with my verifier adapter, HEonGPU `62fa9b92`, lattice-estimator `67e4e7d7`, Halo
  `f46dfdbb` (Halo 1.3.1).
