# Post-training Nemotron-3-Nano-4B to run under CKKS

**Track:** `ft-nemotron`. **Partner tracks:** see [Platforms used](#platforms-used).
**Base model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`.
**Trained model:** `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48` (private until release).
**Distillation corpus:** `mbdalpha/nemotron-4b-fhe-distill` @ `b55c8ee8b92937ddf5533fd90e77efc7f3699095` (private until release).
**Halo base commit:** `f46dfdbb0bd1217101ed308fd449485d0602d01e`.
**Dashboard:** `writeup/index.html`, rebuilt from the receipts by `python3 competition/fhe_nemotron/writeup/build_dashboard.py`. Public URL: `[PLACEHOLDER: HF Space / Lovable URL]`.

Every number here comes from a receipt under `competition/fhe_nemotron/results/`, named next to it.

## Summary

CKKS can evaluate additions and multiplications on encrypted vectors, so a model runs under it only if every nonlinear op
becomes a polynomial. Swap Nemotron-3-Nano-4B's norms, activations and Mamba-2 decays for polynomials and the stock
weights keep about half their accuracy. We post-trained the model to run as that polynomial circuit and then ran the
circuit encrypted on one H100.

- **Accuracy under the circuit.** Under the submitted P2 circuit (everything polynomial except the 4 attention layers),
  the trained model scores composite **67.3 ± 1.4** over 3 seeds. The base model under the same circuit scores **40.5 ±
  1.2**. With stock ops it scores 72.7 ± 1.3. (`results/final/eval_3seed_summary.json`)
- **All 42 layers encrypted.** One token runs through all 21 Mamba-2, 17 MLP and 4 attention layers on CKKS ciphertexts
  on one H100 and is never decrypted between layers. That takes **35.8 s**, or **40.2 s/token** with the Mamba state
  refresh amortized. Peak memory in use is **48.5 GiB**. The decrypted logits give the same **top-1 and top-5, in order**,
  as the PyTorch reference, at **KL 1.4e-8**. (`results/ckks/receipt_final-p2-42layer-gpu.json`)
- **Encrypted latency.** The per-layer sum fell from **129.3 s/token** for the first H100 circuit to **36.0 s** on
  HEonGPU. On a Cheddar port it is **17.4 s**. Bootstraps per token fell from 765 to 175 (168 on Cheddar).
  (`results/ckks/gpu_summary_final.json`, `gpu_summary_cheddar.json`)
- **What still fails.** Halo check #4 asks that the trained model with stock ops stay within 3 points of base on every
  benchmark. It holds on GSM8K, ARC-Challenge and fresh_eval_v1. It **fails on IFEval at −5.0 ± 4.0** (p = 0.019).
  [PLACEHOLDER: Option A2 result. If `eval_3seed_summary.json` changes, rebuild the dashboard and update this bullet,
  the results table and the IFEval caveat.]

## Why a stock LLM breaks under CKKS

A CKKS circuit has a fixed depth budget. Each ciphertext multiplication consumes one level. When the levels run out, a
bootstrap (60 ms on HEonGPU's slim preset, 19 ms on Cheddar) refreshes the ciphertext. So every nonlinear op must
become a polynomial of bounded degree on a bounded interval. Two failures follow.

1. **A polynomial blows up outside its interval.** A degree-7 Chebyshev approximation of `1/sqrt(v)` is accurate on its
   fitted range. Past that range it grows like `T_7`, to 1e8 and beyond. In judged mode there is no clamp. The gate
   pilot trained to chat KL 0.066 with 0.03% of norm inputs out of range. At eval those few tokens produced
   non-finite outputs and wiped out the SSM state for the rest of the sequence. (`results/gate/reports/gate-v2/SUMMARY.md`)
2. **Calibration on stock activations does not transfer.** Fitting layer *i*'s interval on stock activations ignores
   the shift from layers 0..*i*−1 already being polynomial. On layer 0's Mamba group norm the variance reached 1.7e6
   against a fitted range of 12k.

The base model shows the cost directly. Under the trained model's P1 and P2 circuits it scores composite 39.9 ± 1.1 and
40.5 ± 1.2. IFEval drops from 87.0 to 35-37. On every seed, 1 to 4 of its 64 WikiText windows overflow. As a control we
calibrated the same recipes on the base model itself. It then stays finite on WikiText (ppl 18.56 / 17.61) but scores no
higher: composite 36.8 / 38.4 at seed 0. The loss is in the weights.
(`results/final/SUMMARY.md`)

## Why Nemotron-3-Nano-4B

Its layer mix suits CKKS better than a dense Transformer's:

- **21 Mamba-2 layers.** Decode is a linear recurrence, `h_t = a_t h_{t-1} + b_t x_t`. Once the decay `a_t` and the
  gates are polynomials, a step is rotations, multiplications and additions on a fixed-size state. Per token there is no
  attention over a growing cache and no softmax.
- **17 MLP layers with ReLU².** One elementwise activation and no gate projection, so one polynomial per layer.
- **Only 4 attention layers, without positional embeddings** (layers 12, 17, 24, 32). No rotary embedding needs
  evaluating under encryption, and only 4 softmaxes per token stay hard.
- **Dense, 3.97B parameters, hidden size 3,136.** It pads to 4,096 slots, so one token's hidden state fits in one
  ciphertext at N = 2^16 with 32,768 slots.

## What we built

### 1. A circuit the model can be trained into (`results/gate/reports/gate-v2/SUMMARY.md`, `results/full/SUMMARY.md`)

- **Soft norms.** Each RMSNorm and Mamba group norm replaces `1/sqrt(v)` with a degree-15 polynomial `p`. It is fitted
  by weighted least squares so that `sqrt(v) p(v) ≈ 1` across the whole domain, inside a bounded envelope, then
  refined with one Newton step. Inside the domain an outlier gets squashed. Each norm costs 8 levels.
- **Downstream calibration.** Each layer's intervals are fitted on the activations it sees with every earlier layer
  already polynomial (`seq_calibrate.py`).
- **Headroom where it was needed.** Mamba group norms get 16× the calibrated variance maximum, block norms 4×. A probe
  traced every remaining overflow to the layer-35 group norm on rare tokens, 1.03-1.9× past its range. Without the
  margin it sent the layer-36 norm 1e11× past its own.
- **Train as judged.** Alpha 1 from step 0, no clamps. Every second micro-batch is anchored to the model's own stock
  ops, which keeps the plaintext model close to base. lr 1.5e-5, 2,000 steps × 16 conversations on one H200,
  recalibrating the circuit at steps 500, 1000 and 1500.
- **The lowest lossless degrees.** A recalibration sweep fixed its pass rule in advance: finite, ppl within 1% and chat
  KL within 10% of the reference. Degree 127 is the lowest degree that passes for both ReLU² and SiLU. Degree 31 fails
  outright (ppl 148,717 and 95.7). The norms need their Newton step: dropping it saves 192 levels and costs 1.8% ppl.

### 2. A CKKS verifier fast enough to run all 42 layers (`results/ckks/P1C_H100.md`, `FINAL_MODEL_H100.md`)

The verifier runs on HEonGPU (`62fa9b92`). It checks every block against the PyTorch student with a pass rule of max abs
or relative L2 below 1e-4.

- **State-major Mamba-2 packing.** The first circuit kept the SSM state as 128 ciphertexts, one per state index, and
  built B and C for each with 20 rotations. Now one group's 960 channels × 128 state indices fill 30 ciphertexts. B and C
  take 9 rotations each, shared by all 30. A Mamba step went from **3,116 rotations to 657** (603 after the next round),
  and the state from **128 ciphertexts to 30**. Mamba layer 0 fell from 2.76 s to 1.16 s.
- **Slim bootstrapping with per-level pre-compensation.** HEonGPU's slim preset bootstraps in 60 ms against 102 ms.
  Its error is a deterministic gain and cubic term that grows at low input levels, up to 5e-4 from levels 0-7. That is
  enough to fail an MLP block. The verifier fits gain and cubic per input level on public data and pre-compensates each
  refresh. A second, correcting bootstrap runs only at the Mamba gated refresh. Bootstraps per block fell from 6/2/2 to
  4/1/1, and per token from **765 (channel-major) to 308 (state-major) to 175**.
- **All 42 layers on the GPU, weights as bf16.** Pre-encoding every weight diagonal for 42 layers would take about 0.95
  TiB. Instead each weight matrix stays on the GPU as its raw bf16 tensor, 5.9 GiB for all 84. A matvec gathers, encodes
  and multiplies one giant step of diagonals at a time, then discards them. Before the run, a check compares the
  just-in-time path against HEonGPU's own encoder and `multiply_plain` word for word: 125.8M plaintext words and 3.9M
  ciphertext words, all equal. (`FULL_42LAYER_H100.md`)
- **A Cheddar port.** A header that implements the slice of HEonGPU's API the verifier calls lets the same verifier
  source run on Cheddar (`ddca3f3c`, v1.1.0, MIT). Encoding and decoding moved to the GPU. Bootstraps replay a CUDA
  Graph (18.8 ms). The circuit is unchanged: same bootstraps, rotations and products per block. Per-layer sums: **16.2
  s/token online, 17.4 s with state refresh**, 1.96× / 2.07× HEonGPU. (`CHEDDAR_H100.md`)

### 3. A clean corpus (`results/data/`)

86,974 rows: 85,036 train and 1,938 calibration. 33,306 are Nebius-generated teacher answers. The rest are replayed from
SmolTalk2, FineWeb-Edu, FineWeb-2, Wikipedia and WikiText-103 train. `dedup_verify.py` audited it against GSM8K,
ARC-Challenge, IFEval, WikiText-103 test and our pre-registered fresh_eval_v1. It removed 10 rows on 13-gram matches (8
WikiText-103, 2 IFEval). The final re-audit of both splits finds 0 exact, 0 13-gram and 0 Jaccard overlaps, and no row
shared between train and calibration.

## Results

### Accuracy (`results/final/eval_3seed_summary.json`, `SUMMARY.md`)

Mean ± sample std over seeds 0-2. Each seed draws different GSM8K (200), ARC-Challenge (250) and IFEval (100) items and
different WikiText windows. fresh_eval_v1 is a fixed set of 250 graded items, so its std is 0. Composite is the mean of
the four accuracies. Circuit rows: alpha 1, no clamps, attention exact, greedy decoding with reasoning off. CKKS levels
count only the polynomial ops a circuit keeps.

| Model / mode | Seeds | GSM8K | ARC-C | IFEval | fresh_eval_v1 | Composite | WikiText ppl | Levels | Refreshes/token |
| :-- | :-: | --: | --: | --: | --: | --: | --: | --: | --: |
| Base, stock ops | 0,1,2 | 90.2 ± 1.3 | 84.0 ± 3.2 | 87.0 ± 1.0 | 29.6 | 72.7 ± 1.3 | 13.52 ± 0.17 | - | - |
| Base, P1 | 0,1,2 | 54.3 ± 5.5 | 50.8 ± 0.7 | 35.3 ± 5.5 | 19.2 | 39.9 ± 1.1 | overflows | 689 | 63 |
| Base, P2 | 0,1,2 | 53.5 ± 4.1 | 51.3 ± 1.4 | 36.7 ± 3.1 | 20.4 | 40.5 ± 1.2 | overflows | 955 | 87 |
| Trained, stock ops (check #4) | 0,1,2 | 89.8 ± 1.5 | 83.2 ± 2.6 | 82.0 ± 4.6 | 28.4 | 70.9 ± 1.7 | 13.86 ± 0.16 | - | - |
| **Trained, P1** | 0,1,2 | 85.5 ± 2.3 | 79.7 ± 2.7 | 80.3 ± 5.1 | 25.6 | 67.8 ± 1.1 | 14.31 ± 0.19 | 689 | 63 |
| Trained, P1.5 | 0 | 87.5 | 82.0 | 76.0 | 25.2 | 67.7 | 14.12 | 808 | 74 |
| **Trained, P2 (submitted)** | 0,1,2 | 86.2 ± 0.3 | 79.3 ± 3.1 | 78.0 ± 4.4 | 25.6 | 67.3 ± 1.4 | 14.34 ± 0.19 | 955 | 87 |
| Trained, P2 without Newton steps | 0,1,2 | 85.8 ± 1.8 | 78.7 ± 2.4 | 76.7 ± 1.5 | 21.6 | 65.7 ± 0.6 | 14.63 ± 0.18 | 763 | 70 |
| Base, P1 recipe calibrated on base | 0 | 51.0 | 49.2 | 31.0 | 16.0 | 36.8 | 18.56 | 689 | 63 |
| Base, P2 recipe calibrated on base | 0 | 56.5 | 48.8 | 33.0 | 15.2 | 38.4 | 17.61 | 955 | 87 |

Paired against base under the same circuit, training gains **+27.9 ± 2.2** composite points under P1 and **+26.8 ± 2.6**
under P2. On IFEval the trained model under P1 gains 109 items and loses 0. Against its own stock ops, the trained
model under P1 is 3.1 ± 1.1 composite points lower. P1 dominates the frontier: P2 makes ReLU² and SiLU polynomial too, at
266 more levels, for the same accuracy within noise. P2 is the submitted circuit because it is the one the encrypted
run evaluates: every op except attention is already polynomial.

The seed-0 trained rows were scored on the training volume's checkpoint. Rerun from the Hub revision, all 800 items
match pass for pass (`seed0_hub_reproduction`).

### Encrypted latency on one H100 (`results/ckks/gpu_summary_final.json`, `gpu_summary_cheddar.json`)

Rows other than "measured" are sums of measured per-layer latencies (21 Mamba + 17 MLP + 4 attention) with every weight
diagonal pre-encoded. State refresh is amortized over the 9 tokens one refresh serves (10 on Cheddar).

| Configuration | Library | Online s/token | + state refresh | Bootstraps/token | vs first row |
| :-- | :-- | --: | --: | --: | --: |
| P1c pilot, channel-major Mamba | HEonGPU | 68.6 | 129.3 | 765 | 1.00× |
| P1c pilot, state-major Mamba | HEonGPU | 35.2 | 49.7 | 308 | 2.60× |
| P1c pilot, slim boot + pre-compensation | HEonGPU | 26.7 | 31.1 | 175 | 4.16× |
| P2, submitted weights | HEonGPU | 31.7 | 36.0 | 175 | 3.59× |
| **P2, submitted, measured 42-layer run** | HEonGPU | **35.8** | **40.2** | 146 + 630 per refresh | 3.22× |
| **P2, submitted, Cheddar h=192** | Cheddar | **16.2** | **17.4** | 168 | 7.42× |

P2 is slower than the P1c rows because it is a bigger circuit: degree-127 ReLU² and SiLU. The measured run is 4.1 s
slower than its per-layer sum. 2.5 s comes from the 41 input refreshes a stack needs (measured). About 1.4 s comes from
just-in-time encoding (inferred). The "vs first row" column compares different circuits and weights. The like-for-like
library gain is Cheddar over HEonGPU on the same P2 circuit: 2.07×.

### All 42 layers, encrypted (`results/ckks/receipt_final-p2-42layer-gpu.json`, `FULL_42LAYER_H100.md`)

| | measured |
| :-- | --: |
| One token, 42 layers, one wall-clock interval | 35.8 s |
| State refresh (21 layers, 630 bootstraps), every 9 tokens | 39.5 s per event |
| Per-token latency with refresh amortized | 40.2 s (0.025 tok/s) |
| Peak in use: HEonGPU pool + bf16 weights + just-in-time buffers | 42.0 + 5.9 + 0.6 = 48.5 GiB |
| Bootstraps per token / diagonals encoded just in time | 146 / 244,736 |
| Layer-41 output vs PyTorch, rel L2 | 1.79e-4 |
| Next token: top-1, top-5 | equal, same order |
| Logits vs PyTorch | rel L2 1.4e-4, KL 1.4e-8 |

The error does not compound. Relative L2 stays between 4e-5 and 2e-4 across all 42 layers, while the residual stream
grows from 0.37 to 971 in max abs. The same code run in exact arithmetic on the same fixtures tracks the H100 within
1.8× from layer 1 on, and within 1% on layers 39-41. So the floor is the float32 reference and the polynomials, not
CKKS noise. 38 of 42 layers pass the per-block 1e-4 gate. Layers 10, 39, 40 and 41 miss it in exact arithmetic too
(1.25e-4 to 2.0e-4).

## Where this sits

Encrypted LLM inference so far takes the model as given and speeds up the cryptography:

- **Cheddar** (Choi, Kim and Ahn, [arXiv:2407.13055](https://arxiv.org/abs/2407.13055)) is a CUDA CKKS library. We ported our
  verifier to it.
- **Cerium** (Jayashankar et al., SOSP 2026, [arXiv:2512.11269](https://arxiv.org/abs/2512.11269)) is a multi-GPU CKKS
  compiler and runtime. It reports BERT-Base and the first Llama-3-8B prefill under FHE (43 s to first token).
- **Odin** ([arXiv:2609.12378](https://arxiv.org/abs/2609.12378)) is an open-source GPU CKKS pipeline for Llama-3-8B
  built around a new packing scheme.
- **Cachemir** (Yu et al., IEEE S&P 2027, [arXiv:2602.11470](https://arxiv.org/abs/2602.11470)) packs a growing KV cache
  for encrypted decoding. It reports about 97 s per Llama-3-8B token on an A100.

Those systems evaluate a frozen model's nonlinearities with whatever approximations the model tolerates. Our work sits
on the other side of that boundary. We change the weights so that a cheap, fixed polynomial circuit stays accurate, and
we pick a hybrid architecture whose recurrence suits CKKS. The closest prior work on the model side, fine-tuning a
Transformer under HE ([Rho et al., ICLR 2025, arXiv:2410.02486](https://arxiv.org/abs/2410.02486)), works on a
BERT-style model and replaces softmax attention with a Gaussian kernel. We keep the stock Nemotron architecture and its
state-dict keys.

Numbers across these papers are not comparable to ours: different models (8B vs 4B), phases (prefill vs one decode
token), GPUs and security parameters. The two approaches compose. Our post-trained weights and circuit could run on
any of those runtimes.

## Platforms used

| Platform | What ran on it | Spend | Source |
| :-- | :-- | --: | :-- |
| **Modal** | Every GPU job. Training and eval ledger, $66.01: gate experiments and pilots ($30.38), full training on one H200 ($20.33), 3-seed evals ($10.83), IFEval recovery screen ($4.49). All CKKS verifier runs on one H100: P1c through Tier 1+2 ($1.65, from `STATUS.md`), final-weight blocks (~$0.35), 42-layer run ($0.54), Cheddar port ($2.20). One container at a time, ephemeral apps only. | ≈ $70.8 | `results/gate/modal_ledger.jsonl` (list price from client wall time, an upper bound); CKKS spend from the `[ledger]` lines and `modal billing report` cited in each `results/ckks/*.md` |
| **Nebius Token Factory** | Teacher answers for the distillation corpus: 54,479 requests to gpt-oss-120b, Nemotron-3-Super-120B, Nemotron-3-Nano-30B, Qwen3-30B (prompt authoring) and DeepSeek-V4.1-Flash. 34,277 rows kept. | $39.39 (cap $42) | `results/data/nebius_receipt.json` (cached input billed at full price, an upper bound) |
| **NVIDIA Brev** | Clean-clone reproduction of the eval from the public repo on stock Halo 1.3.1. | `[PLACEHOLDER: Brev spend]` | `[PLACEHOLDER: Brev receipt]` |
| **Lovable** | `[PLACEHOLDER: dashboard port, if made]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |
| **OpenRouter** | `[PLACEHOLDER: no measured result uses OpenRouter yet. The White Circle safety stage that would have used it was cut. Remove `openrouter` from `partner_tracks` unless a real use lands.]` | `[PLACEHOLDER]` | |
| Hugging Face | Private model and dataset repos, pinned by revision above. | - | |

## Limitations and caveats

- **Halo check #4 fails on IFEval.** With stock ops the trained model is −5.0 ± 4.0 points below base (20 items lost, 7
  gained, p = 0.019). The loss comes from training: under P1 the trained model is within 1.7 points of
  its own stock ops on IFEval. A zero-training and 200-step recovery round got the implied 3-seed drop to −3.7, still
  over 3 (`results/final/IFEVAL_RECOVERY.md`). [PLACEHOLDER: Option A2 outcome.]
- **Attention is exact in the accuracy numbers.** P2 keeps the 4 attention softmaxes exact in `eval_fhe.py`. The
  encrypted run makes those 4 decode rows polynomial, refitting shift, exp domain and 1/Z on the decode row. That
  reorders a 0.4-logit near-tie on our test prompt: the exact-attention student predicts ` This`, the encrypted circuit
  and its PyTorch chain predict `<|im_end|>`. A fully polynomial attention circuit has not been scored on the benchmarks.
- **The 42-layer run is one prompt and one token.** 26-token prompt, decode of its last token, refresh ranges calibrated
  on that token as in every receipt. It shows the circuit runs and stays accurate end to end. It is not a throughput
  benchmark over many prompts.
- **Most latency rows are sums.** Only the 40.2 s row is a single measured 42-layer run. The per-layer sums assume
  pre-encoded diagonals that do not fit in memory for 42 layers.
- **Cheddar's fast row uses HEonGPU's secret setting.** The h = 192 sparse secret matches the HEonGPU baseline. Under
  Cheddar's own dense-secret 128-bit chain, latency is the same (17.7 s) but noise is 13× higher. The 4-layer stack then
  fails the 1e-4 gate at layer 2 (1.8e-4 max abs). Neither chain was run through the lattice estimator; the security
  claim rests on each library's sec128 parameter check.
- **Weights are plaintext to the server.** The threat model hides the user's tokens. The model is public to the server. Keys are generated
  and decryption runs in the same process for verification; nothing is decrypted before the end.
- **Single-seed rows.** P1.5 and the base self-calibration controls ran seed 0 only.
- **Spend figures are upper bounds.** Modal ledger costs are list price from client wall time. Nebius bills cached
  input at the full prompt price.

## Reproduce

```bash
G=competition/fhe_nemotron
# 3-seed eval (Modal, one H100), then the summary and frontier
modal run $G/modal_runner.py --gpu H100 --name final-base3 --cmd "env MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  TAG=base SEEDS='0 1 2' STOCK=1 CIRCUITS='p1=$G/results/full/p1-fhe-circuit-config.json \
  p2=$G/results/full/p2-fhe-circuit-config.json' bash $G/results/final/scripts/eval_seeds.sh"
python $G/results/final/scripts/summarize_3seed.py
# 42-layer encrypted run (export, exact stand-in, H100)
# see results/ckks/FULL_42LAYER_H100.md, "Runs and spend", for the full SPEC
# Dashboard
python3 $G/writeup/build_dashboard.py
```

[PLACEHOLDER: Brev clean-clone command and its output once the run finishes.]
