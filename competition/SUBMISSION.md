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
nonlinear op is a fixed polynomial. Making Nemotron-3-Nano-4B's norms, activations, Mamba-2 decays and attention
softmaxes polynomial costs the base model about half its accuracy. I post-trained it inside Halo 1.3.1:
`competition/fhe_nemotron/halo_fhe_distill.py` subclasses Halo's `DistributedTeacherDistillationTrainer` and distills
the frozen base model into a student that runs its polynomial circuit as judged (no clamps) on half the micro-batches
and stock ops on the other half, recalibrating the circuit during training (recipe
`competition/fhe_nemotron/configs/halo_fhe_nemotron4b.yaml`). The same weights then run encrypted on 8× H100 through
all 42 layers; a 92-step encrypted prefill-and-generate run matches the plaintext circuit 92/92.

## Result

Composite accuracy (mean of GSM8K, ARC-Challenge, IFEval strict and fresh_eval_v1) under the full polynomial circuit,
all 42 layers polynomial: **38.87 for the base model → 67.49 trained**, in %, over 3 seeds with the same
`circuits/p3.json` on the same items; paired delta +28.6 ± 1.6. Judged (alpha 1, no clamp), greedy;
1× H200; training seed 0. fresh_eval_v1 includes 15 deliberately adversarial embedded-instruction items that test PII
handling.

| Point | Base | Trained |
| :-- | --: | --: |
| Full polynomial composite (1191 CKKS levels) | 38.87 | 67.49 |
| Partial-polynomial composite, + activations (955 levels) | 40.48 | 67.17 |
| Partial-polynomial composite, norms + decays (689 levels) | 39.92 | 67.30 |
| Stock-ops composite | 72.70 | 70.65 |
| Stock-ops GSM8K / ARC-Challenge | 90.17 / 84.0 | 88.66 / 83.06 |
| Stock-ops IFEval strict (regression, see Limits) | 87.0 | 81.66 |
| Stock-ops fresh_eval_v1 / WikiText-103 ppl | 29.6 / 13.52 | 29.2 / 13.89 |
| Full polynomial GSM8K / ARC-C / IFEval / fresh_eval_v1 | 54.0 / 51.07 / 34.0 / 16.4 | 85.16 / 79.46 / 79.33 / 26.0 |
| Encrypted s/token, 42 layers (HEonGPU pilot, smaller circuit, 1× H100 vs post-trained, 8× H100) | 129.31 | 6.495 |

The accuracy gain is plaintext execution of the fixed circuit; encrypted parity is shown on one 92-step trajectory.

## How to reproduce

```bash
FHE_FUSED_CHEBYSHEV=1 python competition/fhe_nemotron/eval_fhe.py --model mbdalpha/nemotron-3-nano-4b-fhe --revision 261af3bcdc864ccadc7076594977da6d3dc779a9 --fhe-config circuits/p3.json --mode both --seed 0 --limit 64 --out /tmp/repro_out/eval_s0.json
```

1 GPU, H200: 7.7 minutes from a clean clone in the stock Halo 1.3.1 image (`results/final/AUDIT_PREFLIGHT.md`), on a
64-item slice of seed 0. The manifest's `eval_command` scores either model at any seed; the headline numbers come
from it.

## What it builds on

- Halo 1.3.1, PyTorch, Hugging Face libraries; Nemotron-3-Nano-4B-BF16 as student and frozen teacher. On Nebius,
  Qwen3-30B-A3B wrote prompts; GPT-OSS-120B, Nemotron-3-Super-120B and Nemotron-3-Nano-30B answered.
- Replay: SmolTalk2, FineWeb-Edu, FineWeb-2, Wikipedia, WikiText-103, MinHash dedup. UltraChat 200k, GSM8K and
  ARC-Challenge for pilots and calibration. IFEval checks reimplemented.
- Mamba-2 scan, Zimerman et al.'s variance regularization, Cho et al.'s softmax identity; CKKS via Lattigo, HEonGPU
  and Cheddar; lattice-estimator. [The manifest](submission.yaml) lists sources and revisions.
- Coding agents: Claude Code (`claude-opus-5-5`), Antigravity (`gemini-4-neon`), Codex (`gpt-6.3-astra`).

## Limits

- General regression check (my internal 3-point threshold) fails on IFEval: stock ops −5.3 ± 3.8 points against base
  over seeds 0-2 (p = 0.017), −2.5 (p = 0.07) over all 510 gradable items. IFEval lacks language detection.
- Under the + activations and full polynomial circuits, 1 of 64 WikiText windows at seed 2 is non-finite for the
  trained model (base, full polynomial: 5/1/6 at seeds 0/1/2).
- Security is estimated ≤129.7 bits (lattice-estimator); verification runs keep the secret key in-process.
- The client handles the 5-token public prefix, embedding, final norm and `lm_head`; the server sees plaintext weights.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mbdalpha, 2026-12-09
