# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius
- Team lead: @mbdalpha
- Branch of the public fork that holds the final code: work

## What changed and why

CKKS homomorphic encryption evaluates only additions and multiplications, so a model runs encrypted only if every
nonlinear op is a fixed polynomial. Swapping Nemotron-3-Nano-4B's norms, activations, Mamba-2 decays and attention
softmaxes for polynomials costs the base model about half its accuracy. I post-trained the model inside Halo 1.3.1:
`competition/fhe_nemotron/halo_fhe_distill.py` subclasses Halo's `DistributedTeacherDistillationTrainer`, distills the
frozen base model into a student that runs its polynomial circuit exactly as judged (no clamps) on half the
micro-batches and stock ops on the other half, and recalibrates the circuit during training. The recipe is
`competition/fhe_nemotron/configs/halo_fhe_nemotron4b.yaml`. The same weights then run encrypted end to end on GPUs:
all 42 layers on 8× H100, with a 92-step encrypted prefill-and-generate run whose decrypted tokens match the plaintext
circuit 92/92.

## Result

Composite accuracy (mean of GSM8K, ARC-Challenge, IFEval strict and fresh_eval_v1) under P3, the circuit with all 42
layers polynomial: **38.87 for the base model → 67.49 trained**, in %. Both over 3 seeds (0, 1, 2) with the same
`circuits/p3.json` on the same items per seed; paired delta +28.6 ± 1.6. `eval_fhe.py` judged (alpha 1, no clamp),
greedy, reasoning off; 1× H200; training seed 0.

| Point | Base | Trained |
| :-- | --: | --: |
| P3 composite (1191 CKKS levels) | 38.87 | 67.49 |
| P2 composite (attention exact, 955 levels) | 40.48 | 67.17 |
| P1 composite (689 levels) | 39.92 | 67.30 |
| Stock-ops composite (Halo check #4) | 72.70 | 70.65 |
| Stock-ops GSM8K / ARC-Challenge | 90.17 / 84.0 | 88.66 / 83.06 |
| Stock-ops IFEval strict (slowdown, check #4 fails) | 87.0 | 81.66 |
| Stock-ops fresh_eval_v1 | 29.6 | 29.2 |
| Stock-ops WikiText-103 ppl (lower is better) | 13.52 | 13.89 |
| P3 GSM8K / ARC-Challenge / IFEval / fresh_eval_v1 | 54.0 / 51.07 / 34.0 / 16.4 | 85.16 / 79.46 / 79.33 / 26.0 |
| Encrypted s/token, 42 layers (early HEonGPU pilot, smaller circuit, on 1× H100 vs post-trained P3 on 8× H100) | 129.31 | 6.495 |

## How to reproduce

```bash
FHE_FUSED_CHEBYSHEV=1 python competition/fhe_nemotron/eval_fhe.py --model mbdalpha/nemotron-3-nano-4b-fhe --revision 261af3bcdc864ccadc7076594977da6d3dc779a9 --fhe-config circuits/p3.json --mode both --seed 0 --limit 64 --out /tmp/repro_out/eval_s0.json
```

1 GPU, measured on H200: 7.7 minutes from a clean clone in the stock Halo 1.3.1 image with an empty HF cache (HF Jobs
`6b1d628e`, `results/final/AUDIT_PREFLIGHT.md`). It scores stock ops and P3 on a 64-item-per-task slice of seed 0 and
reproduces the full seed-0 run's WikiText-103 perplexity to the last digit. `eval_command` in the manifest scores the
base model or ours at any seed with the same P3 circuit, without `--limit`; the headline numbers come from it.

## What it builds on

- Halo 1.3.1, PyTorch, Hugging Face Transformers, Datasets, Tokenizers, Hub and NumPy. Nemotron-3-Nano-4B-BF16
  initialized the student and supplied the tokenizer and frozen teacher. On Nebius, Qwen3-30B-A3B wrote prompts
  and GPT-OSS-120B, Nemotron-3-Super-120B and Nemotron-3-Nano-30B answered them.
- Replay used SmolTalk2, FineWeb-Edu, FineWeb-2, English Wikipedia and WikiText-103, with MinHash deduplication.
  Pilots and calibration also used UltraChat, GSM8K and ARC-Challenge. I scored GSM8K, ARC-Challenge and
  WikiText-103 on test data and reimplemented Zhou et al.'s strict checks for Google's IFEval.
- I adapted the Mamba-2 scan and used variance regularization as in Zimerman et al. P3 softmax uses the identity in
  Cho et al. I tested TaperNorm only in an ablation. Chebyshev evaluation used Clenshaw in PyTorch
  and Paterson-Stockmeyer in Lattigo.
- CKKS verification used Lattigo, HEonGPU and Cheddar with my adapter and patches, Halevi-Shoup matrix products
  and hoisted rotations, CUDA, cuFFT, RAPIDS RMM and nlohmann/json. Parameter checks used the HE Standard,
  OpenFHE tables and lattice-estimator with SageMath. [The manifest](submission.yaml) lists sources and revisions.
- Coding agents were Claude Code (`claude-opus-5-5`), Antigravity (`gemini-4-neon`) and Codex (`gpt-6.3-astra`).

## Limits

- Halo check #4 fails on IFEval: stock ops −5.3 ± 3.8 points against base over seeds 0-2 (p = 0.017), and −2.5
  (p = 0.07) over all 510 gradable items. IFEval is a reimplementation without language detection.
- Under P2 and P3, 1 of 64 WikiText windows at seed 2 is non-finite for the trained model (base under P3: 5/1/6 at
  seeds 0/1/2).
- Encrypted security is estimated ≤129.7 bits (lattice-estimator, MATZOV; MITM hybrids not run on main key; h=32
  encapsulation key estimated 166.0 bits; Cheddar test-only randomness; secret key in-process for verification).
- The client handles the 5-token public chat-template prefix, embedding, final norm and `lm_head`; weights are
  plaintext to the server. Each encrypted receipt covers one prompt.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mbdalpha, 2026-12-09
