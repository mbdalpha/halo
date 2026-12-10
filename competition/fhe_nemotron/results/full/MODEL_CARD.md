---
library_name: transformers
license: other
license_name: nvidia-nemotron-open-model-license
license_link: >-
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
pipeline_tag: text-generation
base_model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
tags:
- nemotron-h
- fhe
- ckks
- homomorphic-encryption
---

# Nemotron-3-Nano-4B, FHE-adapted

`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (revision `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`), post-trained so that its
norms, Mamba decays, ReLU^2 MLP activations and Mamba SiLUs can run as polynomials, the form a CKKS homomorphic
encryption circuit evaluates, with no clamping at inference. The weights are a standard `NemotronHForCausalLM`
checkpoint: with stock ops it loads and runs in `transformers` like the base model.

Use of this model is governed by the
[NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).

## Circuits

Each JSON names, per layer, the polynomial that replaces an op (Chebyshev coefficients and domain), the op families
held exact, and the 5-token plaintext prefix. All were calibrated downstream of themselves on the trained weights.

| File | Polynomial ops | Held exact | CKKS levels | Refreshes per token |
| :-- | :-- | :-- | --: | --: |
| `circuits/p1.json` | 43 block/final norms, 21 Mamba gated norms (soft norm: degree 15 + one Newton step), 21 Mamba decays (static) | ReLU^2, Mamba SiLU, attention | 689 | 63 |
| `circuits/p15.json` | P1 + ReLU^2 (degree 127) | Mamba SiLU, attention | 808 | 74 |
| `circuits/p2.json` | P1.5 + Mamba SiLU (degree 127) | attention | 955 | 87 |
| `circuits/p2n0.json` | P2 with no Newton step in the norms (5 levels per norm instead of 8) | attention | 763 | 70 |
| `circuits/p1n0.json` | P1 with no Newton step | ReLU^2, Mamba SiLU, attention | 497 | 46 |

Levels count the polynomial ops kept in the circuit, 11 usable levels per bootstrap refresh. `p2n0` and `p1n0` are
cheaper Pareto points that stay finite but lose quality (below); `p1`, `p15` and `p2` are lossless relative to each
other.

`fhe_circuit_config.json` at the repository root is the P1 circuit. Attention softmax stays exact in every circuit.

## Results (seed 0)

`eval_fhe.py` seed 0: GSM8K 200, ARC-Challenge 250 and IFEval 100 items drawn with seed 0, all 300 `fresh_eval_v1`
items, and 64 WikiText-103 test windows of 1024 tokens; greedy decoding, reasoning off. Circuit rows run every
polynomial at alpha 1 with no clamp.

| Model / mode | GSM8K | ARC-C | IFEval (strict) | fresh_eval_v1 | WikiText-103 ppl |
| :-- | --: | --: | --: | --: | --: |
| Base model, stock ops | 91.5 | 87.2 | 88.0 | 29.6 | 13.33 |
| This model, stock ops | 91.5 | 86.0 | 83.0 | 28.4 | 13.68 |
| This model, P1 circuit | 88.0 | 82.0 | 76.0 | 25.6 | 14.10 |
| This model, P2 circuit | 86.5 | 82.0 | 75.0 | 25.6 | 14.12 |
| This model, P2 without Newton steps | 87.5 | 81.2 | 75.0 | 21.6 | 14.42 |

No WikiText window went non-finite under any circuit. One IFEval generation (of 550 generated items) overflowed
mid-answer under each P2 circuit and is scored as failed; none did under P1.

With stock ops, IFEval is 5 points below the base model (7 items lost, 2 gained; a two-sided sign test gives
p = 0.18 at 100 items) and the other tasks are within 1.2 points. One seed; sampling error is about 2-4 points per
task.

## Training

Distilled from the frozen base model (forward KL on every position) for 2,000 steps of 16 conversations (32,000 rows,
18.3M tokens) of a private 85,036-row distillation corpus with 0 exact, 13-gram or near-duplicate overlaps with the
evaluation sets, on one H200 in 2.8 h. The student ran the P1 circuit exactly as judged (alpha 1, no clamps) on half
the micro-batches and stock ops against the same teacher on the other half (the plaintext anchor), with a small
penalty keeping norm variances inside their domains; AdamW, lr 1.5e-5 with cosine decay, 5% warmup. The circuit was
calibrated downstream of itself on the corpus's held-out calib split and recalibrated at 25/50/75% of the run.
4 of 16,000 circuit rows went non-finite and were skipped. Circuit KL to the teacher fell from 0.160 to 0.066 (means
over the first and last 250 steps), stock-ops KL ended at 0.027.
