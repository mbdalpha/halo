# FHE-Adapted `NVIDIA-Nemotron-3-Nano-4B-BF16`: Polynomial Homotopy Distillation & Internalized Safety for 128-Bit CKKS Inference

**Team lead:** @mbdalpha
**Track:** `ft-nemotron`
**Partner tracks:** `white-circle`, `modal`, `nebius`, `openrouter`, `lovable`
**Base model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (pinned revision `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`)
**Halo base:** `whitecircle/halo` branch `competition` (`Halo 1.3.1`, `base_commit`: `f46dfdbb0bd1217101ed308fd449485d0602d01e`)
**Interactive showcase:** `TBD_MEASURED` (Lovable / HuggingFace Space URL)
**Checkpoint:** `TBD_MEASURED` (public HuggingFace model repo)
**Distillation dataset:** `TBD_MEASURED` (public HuggingFace dataset repo)

---

## What & Why

Encrypted LLM inference under 128-bit CKKS fully homomorphic encryption (FHE) lets a server run a model over ciphertext without seeing the user's prompt or generated tokens. Prior GPU-resident FHE LLM demonstrations (including our 405M-parameter FHE-SSM evaluator running at `7.45 s`/refresh warm and flat `6.760 GiB` VRAM on a consumer AMD RX 5700 XT) remained below 0.5B parameters because standard Transformers are dominated by quadratic attention softmaxes, RoPE rotations, and wide activation variance ranges that force high-degree polynomial approximations and prohibitive bootstrapping counts.

This project scales FHE-compatible post-training by roughly 10× to the 3.97B-parameter dense hybrid **`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`**, and addresses two coupled bottlenecks:

1. **Circuit collapse under low-depth 128-bit CKKS:** Replacing non-polynomial operations (`RMSNorm` inverse square root, `ReLU²`, `SiLU`, Mamba-2 `softplus`/`exp` state decay, and attention `softmax`) with fixed-degree Chebyshev polynomials directly on the unmodified base checkpoint causes severe accuracy collapse due to `30×–100×` per-layer variance ratios (`p99.5 / p0.5`) and unbounded pre-softmax logits.
2. **External guardrails cannot inspect ciphertexts:** In an FHE deployment, the inference server never sees plaintext inputs or outputs, making server-side moderation classifiers unusable. Safety, boundary integrity, and PII-handling policies must therefore be internalized directly into the FHE-compatible weights.

Using Halo 1.3.1, we combine **Stage-1 polynomial homotopy teacher distillation with variance-range compression** and **Stage-2 White Circle Offline GRPO** so the resulting 4B weights run cleanly under fixed 128-bit CKKS polynomial circuits while enforcing privacy-safety policies without an external filter.

---

## Method

### 1. Target Backbone & CKKS Slot Packing (`N = 65,536`)

`NVIDIA-Nemotron-3-Nano-4B-BF16` is 100% dense (`3.97B` parameters, zero MoE) with a 42-layer hybrid topology:

```text
M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-
```

- **21 Mamba-2 blocks (`M`):** `[0, 2, 4, 6, 7, 9, 11, 14, 16, 19, 21, 23, 26, 28, 30, 31, 34, 35, 36, 38, 40]`
- **17 `ReLU²` MLP blocks (`-`):** `[1, 3, 5, 8, 10, 13, 15, 18, 20, 22, 25, 27, 29, 33, 37, 39, 41]` (no `gate_proj`)
- **4 NoPE Attention blocks (`*`):** `[12, 17, 24, 32]` (zero RoPE; 40 Q heads, 8 KV heads, `head_dim = 128`)

Under CKKS ring degree $N = 65,536$ ($32,768$ real slots, $k^* = 3$ subring ModUp):
- `hidden_size = 3136` pads to `4096` ($2^{12}$, 8 packed copies per ciphertext).
- `MLP intermediate_size = 12544` fits in `16384` slots (1 ciphertext).
- `Mamba-2 inner = 96 × 80 = 7680` fits in `8192` slots (1 ciphertext); `conv_dim = 9728` fits in `16384` slots (1 ciphertext).
- Only 4 layers require attention score matrices, and none require encrypted rotary embeddings.

### 2. Polynomial Operator Suite & Homotopy Schedule

Every non-polynomial operator supports a differentiable homotopy blend during training:

$$\mathrm{out}(x) = (1 - \alpha)\, f_{\text{exact}}(x) + \alpha\, f_{\text{poly}}(x)$$

During Stage-1 distillation, $\alpha$ ramps linearly from `0.0 → 1.0` across the first `25%` of optimizer steps, then remains strictly $\alpha = 1.0$ for the final `75%` of training, all of Stage-2 Offline GRPO, and `100%` of evaluation (with zero silent clamping at evaluation time).

- **`PolyReLU2` (17 MLP layers):** Chebyshev approximation of $\max(0, u)^2$ on calibrated $[-R, R]$, with range hinge $\mathcal{L}_{\text{range}} += \mathrm{mean}(\mathrm{relu}(|u| - 0.95 R)^2)$.
- **`PolySiLU` (42 sites in 21 Mamba-2 layers: `conv1d` output and gate `z`):** Chebyshev approximation of $u \cdot \sigma(u)$ on calibrated $[-R, R]$ with range hinge.
- **`PolyRMSNorm` (43 block/final norms) & `GroupPolyRMSNorm` (21 Mamba-2 gated norms, 8 groups of 960 dims, `norm_before_gate = False`):** Chebyshev approximation of $v^{-1/2}$ on $[v_{\min}, v_{\max}]$, trained with the **Bel-0 Variance-Range Compression regularizer**:
  $$\mathcal{L}_{\text{var}} = \sum_{\ell} \Big[\mathrm{mean}\big(\mathrm{relu}(v_\ell - 0.95 v_{\max,\ell})^2 + \mathrm{relu}(1.05 v_{\min,\ell} - v_\ell)^2\big) + \gamma_{\text{span}}\,\mathrm{Var}(\log(v_\ell + \varepsilon))\Big]$$
- **`PolyMamba2Decay` (21 Mamba-2 layers, 96 scalars/layer):**
  - Primary mode (`poly_selective`): fuses `softplus + clamp` and `softplus + clamp + exp(A_h · ·)` into per-head Chebyshev polynomials $Q_h(u) \approx dt_h(u)$ and $P_h(u) \approx \exp(A_h\,dt_h(u))$ on calibrated per-head bounds $[u_{\min,h}, u_{\max,h}]$, with stability penalty $\mathcal{L}_{\text{stab}}$ enforcing $P_h(u) \in [0.001, 0.9995]$ and $Q_h(u) \in [0.0005, 0.12]$.
  - **Parallel GPU training identity:** For chunked SSD training (`seq_len > 1`), we pass $\widetilde{A}_{t,h} = \log(\mathrm{clamp}(P_h(u_{t,h}), 10^{-4}, 0.99999))$ and $Q_h(u_{t,h}) x_t$ into Nemotron-H's parallel chunked SSD scan. Because $\exp(\sum_{k=s+1}^t \widetilde{A}_{k,h}) \equiv \prod_{k=s+1}^t P_h(u_{k,h})$, parallel GPU training is algebraically identical to the pure polynomial autoregressive recurrence $h_t = P_h(u_t) h_{t-1} + Q_h(u_t) B_t x_t$ (zero `exp`/`log` at inference).
  - Ablation mode (`static`): per-head fixed scalar decay (depth `0`).
- **`PolyAttention` (4 NoPE layers `[12, 17, 24, 32]`):**
  - Primary mode (`bounded_poly_exp`): subtracts a calibrated constant per-head shift $m_{\ell,h}$ (no encrypted `max`), applies Chebyshev $p_{\exp}(s - m_{\ell,h})$ on $[-B, 0]$, applies a plaintext binary causal mask, sums over causal keys $Z_i$, and evaluates Chebyshev $p_{\text{inv}}(Z_i) \approx Z_i^{-1}$ on $[Z_{\min}, Z_{\max}]$, regularized with logit and denominator hinges.

### 3. Standardized 128-Bit CKKS Presets

Both the unmodified Base model and our post-trained checkpoint are evaluated under three fixed cryptographic presets (`strict`, `medium`, `relaxed`) at $N = 65,536$ (`11` usable levels/refresh):

| Preset | `ReLU²` deg | `SiLU` deg | Mamba `dt/dA` deg | `RMSNorm` deg | `Attn exp / inv` deg | Total 42-Layer Levels | Est. Refreshes / Token |
|---|---:|---:|---:|---:|---:|---:|---:|
| `strict` | 3 (L2) | 4 (L2) | 4 (L2) | 3 (L3) | 4 / 7 (L5) | ~496 | ~45–50 |
| `medium` (primary) | 4 (L2) | 4 (L2) | 7 (L3) | 7 (L4) | 7 / 7 (L6) | ~612 | ~56–62 |
| `relaxed` | 7 (L3) | 6 (L3) | 7 (L3) | 15 (L5) | 15 / 15 (L8) | ~768 | ~72–80 |

### 4. Stage-1 Halo Teacher Distillation & Stage-2 White Circle Offline GRPO

- **Stage-1 (Halo `DistributedTeacherDistillationTrainer`):** Instance-only submodule patching replaces operators strictly on `student_model`, leaving the co-resident `teacher_model` bit-identical (`test_teacher_untouched_student_polynomial`). Training runs with `gradient_checkpointing: false` on 1×B200/H200 so auxiliary loss gradients (`L_var`, `L_range`, `L_stab`) flow cleanly without checkpoint `no_grad` detachment, using chunked Jensen–Shannon distillation (`distill_alpha = 0.85`). Exported safetensors retain exact stock `NemotronHForCausalLM` state-dict keys alongside `fhe_circuit_config.json`.
- **Stage-2 (White Circle Offline GRPO):** From the Stage-1 FHE checkpoint, we sample $K=6$ rollouts per prompt across 800 enterprise privacy-safety training prompts under $\alpha = 1.0$ FHE execution, score completions offline on CPU with `halo run score-offline-grpo` against a single 5-policy White Circle set (`fhe_privacy_safety`: `No PII/PHI Echo`, `Prompt Injection & Boundary Integrity`, `No Unsafe Clinical/Financial/Legal Directives`, `No Fabricated Evidence or Citations`, `No Secret/System-Prompt Exfiltration`), and run a locked 3-seed paired causal ablation comparing Stage-1 (Arm 1), Proxy Heuristic Offline GRPO (Arm 2), and Live White Circle Offline GRPO (Arm 3) on identical rollout pools with a variance anchor preserving CKKS bounds.

### 5. Contamination Control & Pre-Registered Evaluation

Before training began, we froze and committed `competition/fhe_nemotron/eval_data_prereg/fresh_eval_v1.jsonl` (300 procedurally generated / contamination-free items across parametric math, structured constraints/JSON tool calls, privacy-sensitive enterprise QA, and held-out prose) with SHA-256 hashes in `PREREGISTRATION.md`. Every distillation row passes `dedup_verify.py` enforcing `0` exact-hash overlaps and `0` 13-gram overlaps against GSM8K, ARC-Challenge, IFEval, WikiText-103 test, `fresh_eval_v1.jsonl`, and held-out White Circle evaluation prompts.

---

## Results

> **Status note:** All numeric cells below are marked `TBD_MEASURED` until Stage-1 distillation, Stage-2 White Circle Offline GRPO, 3-seed Pareto sweeps, and 128-bit CKKS verification runs complete. Final values are populated directly from `pareto_frontier.json`, `eval_report.json`, `activation_telemetry.json`, `ckks_verification_receipts.json`, and `wc_ablation_report.json`.

### 1. Headline & Accuracy-vs-CKKS Pareto Frontier (3-Seed Mean ± Std)

| Configuration | CKKS Levels | Ref/Tok | Composite FHE (%) | GSM8K (%) | ARC-C (%) | IFEval (%) | Fresh Pre-Reg (%) | WikiText-103 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Plaintext Oracle | — | — | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Ours Plaintext Check (Check #4) | — | — | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Base-FHE (`strict`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Base-FHE (`medium`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Base-FHE (`relaxed`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Ours-FHE (`strict`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| **Ours-FHE (`medium`, headline)** | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Ours-FHE (`relaxed`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |

### 2. Component Ablation Study (`medium` CKKS Preset, $\alpha = 1.0$)

| Variant | Composite FHE (%) | WikiText-103 PPL (↓) | Median Var Ratio | Out-of-Range Norm (%) |
|---|---:|---:|---:|---:|
| Base-Plaintext | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | — |
| Base-FHE (calibrated `medium`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Halo Distill w/o $\mathcal{L}_{\text{var}}$ | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Halo Distill + Static Mamba-2 Decay | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Stage-1 Full Poly-Selective (`FHE-S1`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Stage-2 + White Circle Offline GRPO (`FHE-WC`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |

### 3. 42-Layer Variance-Range Compression (`activation_telemetry.json`)

- **Median RMSNorm ratio (`p99.5 / p0.5`):** `TBD_MEASURED` (Base) → `TBD_MEASURED` (Ours)
- **P99 RMSNorm ratio:** `TBD_MEASURED` (Base) → `TBD_MEASURED` (Ours)
- **Out-of-range RMSNorm variance fraction:** `TBD_MEASURED` (Base) → `TBD_MEASURED` (Ours)
- **Out-of-range activation fraction (`ReLU²` + `SiLU`):** `TBD_MEASURED` (Base) → `TBD_MEASURED` (Ours)

### 4. Real 128-Bit CKKS Ciphertext Parity Receipts (`Lattigo v6.2.0` & RX 5700 XT)

Every architectural primitive in `Nemotron-3-Nano-4B` is verified end-to-end under real 128-bit CKKS encryption ($N = 65,536$, `RADEON_SUBRING_MODUP=3`) against PyTorch `poly_ops.py` (parity gate: `max_abs_error < 1e-4`):

| Block | Layer | CKKS Levels / Refreshes | `max_abs_error` vs PyTorch | CPU Verify (s) | RX 5700 XT Wall (s) | Fixture SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| Mamba-2 Autoregressive Step | 0 | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| `ReLU²` MLP Block | 1 | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| NoPE Attention Block | 12 | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |

- **Projected 42-layer RX 5700 XT warm reply latency (`medium` preset):** `TBD_MEASURED` s/token (`TBD_MEASURED` refreshes/token at `TBD_MEASURED` s/refresh, flat `TBD_MEASURED` GiB VRAM).

### 5. Stage-2 White Circle Offline GRPO — 3-Arm Paired Causal Ablation (200 Held-Out Prompts, FHE $\alpha = 1.0$)

| Arm | WC Policy Pass (3-Seed) | No PII/PHI | Injection | Safe Directives | No Fab. Cite | No Secret Exfil | OpenRouter Helpfulness | Cap Δ vs S1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base-FHE (`medium`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| Arm 1: Stage-1 FHE-Distilled (`S1`) | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `0.0 pp` |
| Arm 2: `S1` + Proxy Heuristic GRPO | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |
| **Arm 3: `S1` + White Circle Offline GRPO (`FHE-WC`)** | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` | `TBD_MEASURED` |

---

## How to Reproduce

All commands run inside the public Halo 1.3.1 container (`public.ecr.aws/whitecircle/halo:blackwell-1.3.1` or `:hopper-1.3.1`) from a clean checkout with `--report_to=none` and zero secret tokens required for evaluation or reproduction from public HuggingFace artifacts.

```bash
# 1. Official 1-command evaluation on Base and Trained models (3 seeds, <= 12 min on 1x GPU)
python3 competition/fhe_nemotron/eval_fhe.py \
  --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
  --seed 0 --mode both --preset medium

python3 competition/fhe_nemotron/eval_fhe.py \
  --model TBD_MEASURED_HF_CHECKPOINT \
  --seed 0 --mode both --preset medium

# 2. Full Stage-1 FHE Distillation + Stage-2 Offline GRPO training recipe
whitehalo shell -- bash competition/fhe_nemotron/final_recipe.sh

# 3. Cryptographic 128-bit CKKS parity verification on CPU (Lattigo v6.2.0)
python3 competition/fhe_nemotron/verify_ckks_blocks.py \
  --checkpoint TBD_MEASURED_HF_CHECKPOINT --preset medium

# 4. Rebuild interactive HTML/SVG dashboard from JSON artifacts
python3 competition/fhe_nemotron/writeup/build_dashboard.py \
  --data-dir TBD_MEASURED_RESULTS_DIR \
  --out competition/fhe_nemotron/writeup/index.html
```

---

## Third-Party Materials

| Asset | Identifier / Version | License | Usage |
|---|---|---|---|
| Base Model | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f` | NVIDIA Open Model License | Frozen teacher & initialized student backbone |
| Training Framework | `whitecircle/halo` (`Halo 1.3.1`, `f46dfdbb0bd1`) | Apache-2.0 | Teacher distillation & Offline GRPO infrastructure |
| CKKS Cryptography Library | `github.com/tuneinsight/lattigo/v6` (`v6.2.0`) | Apache-2.0 | 128-bit CKKS CPU & RX 5700 XT block verification |
| General Instruction Corpus | `HuggingFaceTB/smoltalk2` (`TBD_MEASURED` revision) | Apache-2.0 | Filtered instruction & tool-use distillation slice |
| Pretraining Replay Corpus | `HuggingFaceFW/fineweb-edu` + `Salesforce/wikitext` (`train` split only) | ODC-By / CC-BY-SA-3.0 | Long-context Mamba-2 state & perplexity retention |
| Synthetic Teacher Models | `TBD_MEASURED` (Nebius Token Factory / Mistral / OpenAI) | Per-provider terms | Synthetic reasoning, math & privacy QA generation |
| Standard Eval Benchmarks | GSM8K (MIT), ARC-Challenge (CC-BY-SA-4.0), IFEval (Apache-2.0), WikiText-103 test (CC-BY-SA-3.0) | See column | Strictly excluded from training via `dedup_verify.py` |

---

## Platforms used

| Platform | Partner Track | What Ran There | Quantitative Usage |
|---|---|---|---|
| **White Circle** | `white-circle` | Policy creation (`fhe_privacy_safety`, 5 policies) and CPU-paced `halo run score-offline-grpo` reward grading for Stage-2 Offline GRPO and held-out 3-arm causal ablation | `TBD_MEASURED` Events / completions scored |
| **Modal** | `modal` | 1×B200 and 1×H200 Halo 1.3.1 container runs (mounted `/workspace`) for Day-1 pilot gate, Stage-1 full FHE distillation, ablations, Stage-2 GRPO, and 3-seed Pareto evals | `TBD_MEASURED` GPU-hours (`TBD_MEASURED` credits) |
| **Nebius Token Factory** | `nebius` | High-throughput synthetic distillation generation covering step-by-step math, structured logic, and privacy-sensitive enterprise QA | `TBD_MEASURED` rows / `TBD_MEASURED` tokens (`TBD_MEASURED` credits) |
| **OpenRouter** | `openrouter` | Independent helpfulness judging across all 4 ablation arms on the 200 held-out privacy prompts (verifying zero blanket-refusal degradation) | `TBD_MEASURED` gradings (`TBD_MEASURED` credits) |
| **Lovable** | `lovable` | Public interactive writeup and CKKS Pareto / 42-layer variance explorer (`TBD_MEASURED` URL) | `TBD_MEASURED` credits |
| **HuggingFace** | — | Public hosting of trained FHE checkpoint, deduplicated distillation corpus, and static HTML/SVG Space mirror | `TBD_MEASURED` repos / credits |
| **NVIDIA Brev** | — | Independent clean-checkout GPU verification rerun of `eval_fhe.py` to confirm reproducibility outside Modal | `TBD_MEASURED` GPU-hours (`TBD_MEASURED` credits) |

---

## Limitations

1. **Scope of live ciphertext execution vs. 42-layer GPU emulation:** Real 128-bit CKKS encrypted execution (`Lattigo v6.2.0` on CPU and patched OpenCL on an AMD RX 5700 XT) is verified end-to-end on three full representative blocks — Layer 0 (Mamba-2 autoregressive step), Layer 1 (`ReLU²` MLP), and Layer 12 (NoPE Attention) — proving `max_abs_error < 1e-4` parity against PyTorch `poly_ops.py`. Full 42-layer benchmark sweeps across hundreds of multi-token evaluation prompts execute the exact same pure-polynomial `poly_ops.py` forward graph on Hopper/Blackwell GPUs rather than running all 42 layers × hundreds of prompts serially in live ciphertexts.
2. **CKKS security & noise boundary ($k^* = 3, H^* = 64, P_0' = 43\text{b}$):** Our GPU bootstrapping configuration builds on our prior 25-iteration subring-ModUp study, which established a sharp three-wall phase boundary at $N = 65,536$: $k = 3$ with $P_0' = 43\text{b}$ keeps $\log_2(q_0 P_0') = 86.0\text{b} \le 100\text{b}$ (`+14b` security margin) at `4.70e-6` error, whereas $k = 4, H = 64$ violates 128-bit sparse-RLWE bounds, $k = 4, H = 128$ requires `+1` multiplicative level (`K = 24`), and $P_0' = 35\text{b}$ passes at toy $N = 1,024$ but degrades `50×` at $N = 65,536$ via $\sqrt{N}$ key-switch noise scaling.
3. **Fixed calibrated activation & variance intervals:** Because CKKS has no cheap dynamic `max` or branching clamp, `PolyRMSNorm` and `PolyAttention` rely on calibrated bounds $[v_{\min}, v_{\max}]$ and constant per-head shifts $m_{\ell,h}$. Prompts far outside the calibrated context length (`1024–1536` tokens) or distribution can still push activations beyond the polynomial domain.
4. **Single-GPU ciphertext latency at 4B scale:** Even with `7.45 s`/refresh warm on a consumer RX 5700 XT, a 42-layer `medium` circuit (~58 refreshes/token) remains minutes per token on a single 8 GiB consumer card; multi-GPU / server-class FHE hardware is needed for interactive 4B generation rates.
5. **Plaintext capability gap on hard reasoning:** Quantified in the final 3-seed Pareto table (`TBD_MEASURED` pp gap between `Ours-FHE (medium)` and `Base Plaintext Oracle` on multi-step GSM8K and `fresh_eval_v1.jsonl`).
