# FHE-Adapted Nemotron-3-Nano-4B — Status & Agent Handoff

> **Last Updated:** 2026-12-10 00:49 UTC  
> **Competition:** White Circle Halo Competition (`ft-nemotron` track + stackable Best-Use & Overall Top 3)  
> **Hard Cutoff:** **2026-12-13 23:59 PT (2026-12-14 07:59 UTC)**  
> **Target Model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (pinned rev `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`, 3.97B dense, 42 layers: 21 Mamba-2 + 17 `ReLU^2` MLP + 4 NoPE Attention)  
> **Framework:** Halo 1.3.1 (`base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`)

---

## 1. Mission & Non-Negotiable Directives

1. **Stay on Nemotron + FHE:** Post-train `NVIDIA-Nemotron-3-Nano-4B-BF16` into a 128-bit CKKS polynomial-circuit LLM with real CUDA-native GPU encrypted verification (**HEonGPU on NVIDIA H100**). Do **not** pivot models or drop FHE. If a full 42-layer polynomial circuit cannot pass the Day-1 gate cleanly, fall back to a **partial polynomial circuit on Nemotron** and report measured numbers to the user before launching full training.
2. **No Unapproved Publishing or Full-Budget Runs:** Never push to the `public` remote (`mbdalpha/halo`), flip Hugging Face repos public, post on X, or launch the full-budget training run without explicit user approval after the gate report.
3. **Honest Measurement Only:** Every headline number must come from real runs with no eval-time clamping cheats (`alpha=1.0`, judging mode). Always check stock-plaintext regression (`<3%` target for Halo Check #4).
4. **Cloud Hygiene & Budgets:**
   - **Modal (`$200` total, ~`$175–180` remaining):** Ephemeral runs only (never `modal deploy`), never reference local host paths inside Modal containers, verify `uvx modal app list` is clean after runs, enforce per-worker dollar caps.
   - **NVIDIA Brev (`$100` remaining, 0 VMs running):** Reserved as backup & final clean-clone verification.
   - **Nebius Token Factory (`$150` remaining):** Reserved for WS3 distillation corpus generation once gate passes.
   - **Other credits:** HF (`150`), White Circle (`$500`, WS6 currently cut), OpenRouter (`$15`), Lovable (`100`).
5. **Repo Hygiene:** Never commit `.env` or secrets, never commit files `>10 MB` (e.g., `results/gate/runs/` checkpoints), keep total repo delta `<100 MB`, never modify `pyproject.toml`, `uv.lock`, or `scripts/benchmarks/reference/`.

---

## 2. Worktrees & Branch Map

Primary repo: `/home/dev/hoplite-transfer/ready/home/k/halo-private`  
Remotes: `origin` (`mbdalpha/halo-private`, private), `public` (`mbdalpha/halo`, DO NOT PUSH until final approval).

| Workstream | Branch | Worktree Path | Status | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Main Integration** | `work` | `/home/dev/hoplite-transfer/ready/home/k/halo-private` | Active | Halo 1.3.1 + Wave-1 scaffolding + `fresh_eval_v1.jsonl` (sha256 `a6515273`). WS2/4/5 not merged yet. |
| **WS2: Stability & Gate** | `fhe/ws2-gate` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws2-gate` | **P1 + P1.5 + P2 PASSED (`8866ffe8`)** | P1c weights (`f7aa0d77`, `$15.19`) + P2 stretch (`8866ffe8`, `$6.39`): **P1** `13.48 / 79.0% / 82.8%` (`689` lvls), **P1.5 (+poly ReLU^2)** `13.49 / 78.0% / 84.4%` (`808` lvls), **P2 (+poly ReLU^2 & SiLU — all 42 layers except 4 Attn softmaxes!)** `13.49 / 77.5% / 87.5%` (`955` lvls, 0 NaN!). Plaintext `12.84 / 83.5% / 76.2%` (`<=1.1 pp` drift). |
| **WS4: Eval & Pareto** | `fhe/ws4-eval` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws4-eval` | **DONE** | `eval_fhe.py` + `pareto_sweep.py` verified on H100 (base seed 0). Ready to merge. |
| **WS5: HEonGPU CKKS** | `fhe/ws5-ckks` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws5-ckks` | **STATE-MAJOR DONE (`080b3252`) → TIER 1+2 IN PROGRESS** | State-Major Mamba-2 (`080b3252`, `$1.40`): Mamba rot `3116→657`, online `2.76s→1.16s` (`2.4x`), SSM cts `128→30`, 42-layer sum `129.3s→49.7s/tok` (`2.60x`, `35.2s` w/o refresh), parity `1.9e-6` Mamba / `3.1e-5` 4-layer stack. Now building Tier 1+2 (`slim(14)` + selective corrections + 2-lvl Newton + OpenMP/replicated packing + gain fold). |
| **WS3: Distill Corpus** | `fhe/ws3-data` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws3-data` | **DONE (`ceaa3995`)** | `86,974` rows (`85,036` train + `1,938` calib; `33,306` Nebius + HF replay), **0 eval overlaps** (exact/13-gram/Jaccard), `$39.39` Nebius spend, uploaded private to `mbdalpha/nemotron-4b-fhe-distill` @ `b55c8ee8`. |
| **WS6: White Circle** | (on `work`) | `/home/dev/hoplite-transfer/ready/home/k/halo-private` | **CUT** | Cut from active scope to focus on core FHE (remove `white-circle` from `submission.yaml` unless reinstated). |
| **WS7: Audit & Writeup** | (on `work`) | `/home/dev/hoplite-transfer/ready/home/k/halo-private` | Scaffolding Done | `audit_submission.py` (10/10 pre-final PASS), dashboard builder & draft ready for real JSONs. |

---

## 3. Verified Baseline & Key Technical Findings

Always read `competition/fhe_nemotron/docs/SPEC_ERRATA.md` (local git-excluded) alongside this file—it overrides earlier planning docs.

- **Measured Base Plaintext (H100, Seed 0, `eval_fhe.py`):**
  - GSM8K: **`91.5`** | ARC-Challenge: **`87.2`** | IFEval strict: **`88.0`** | `fresh_eval_v1`: **`29.6`** | WikiText-103 PPL: **`13.33`**
- **Measured Base Under Unadapted `medium` Polynomial Circuit:** `0` across all tasks / non-finite PPL.
- **Measured CKKS Depth & Refreshes (current Chebyshev schema):** `528 / 617 / 727` levels and `48 / 57 / 67` refreshes/token at `strict / medium / relaxed`.
- **Measured HEonGPU Primitives on H100 (`results/ckks/gpu_primitives_h100.json`):**
  - Bootstrap (`logN=16`, `slots=32768`, `sec128` regular preset, 12–14 usable levels): **`93.5–101.9 ms`** (error `~1e-5`)
  - `ctmul_relin_rescale`: `0.647 ms` | `rotate`: `0.555 ms` | `ptmul_rescale`: `0.105 ms` | `encode`: `0.137 ms`
  - 4-layer stack (`layers 0..3`): `16.19 s/token` (15 bootstraps) *including* on-the-fly host diagonal construction & GPU encoding.
- **Root Cause of Polynomial Eval Explosion (Why WS2 Gate Failed So Far):**
  1. **Unclamped Chebyshev `rsqrt` Runge Blowup:** Even when `pilot-partial-static` trained to `kl=0.066` and `oor_mamba_norm=0.000327` (0.03% out-of-range tokens), training clamped `v` to `[v_min, v_max]` while judging mode (`alpha=1.0`) removes clamping. A single token with `v > v_max` hits the degree-7 Chebyshev polynomial outside `[-1, 1]` where `T_7(x)` explodes to `10^8+`, destroying the sequence and SSM state.
  2. **Stock-Activation Calibration Mismatch:** Calibrating layer `i` on stock activations ignores distribution shift from layers `0..i-1` being polynomial (e.g., Layer 0 `FHEMamba2Mixer.norm` variance jumps to `1.7e6` vs fit range `12k`).
  3. **Plaintext Regression in Pilot:** `pilot-partial-static` dropped plaintext GSM8K from `81.25%` (64-item slice) to `73.4%` because it lacked a plaintext KL anchor loss on exact ops alongside the polynomial distillation loss.

---

## 4. Active Objectives & Execution Roadmap

### Phase A — Pass Day-1 Gate & Verify Encrypted GPU Kernels (GATE PASSED — AWAITING USER GO)
- [x] **Obj A1 (WS2 — DONE, `f7aa0d77`):** Solved unclamped eval-time polynomial explosion via **weighted least-squares soft norms** (`sqrt(v) p(v) ~ 1`, deg-15 + 1 Newton step) + downstream sequential calibration + `16x` group-norm margin + unclamped training + 50% plaintext KL anchor (`lr=1.5e-5`).
- [x] **Obj A2 (WS2 — DONE, `f7aa0d77`):** Day-1 gate v2 complete (`results/gate/reports/gate-v2/SUMMARY.md`):
  - **P1c (GO — Partial Circuit: all 43 block/final norms + 21 Mamba gated norms + 21 Mamba decays polynomial; `ReLU^2`, `SiLU`, Attention exact):** Judged unclamped (`alpha=1.0`, 0 non-finite): WikiText PPL `13.47` (base `13.05`, base-FHE `16.84`), ARC-C `78.5%` (base `84.5%`, base-FHE `57.5%`), GSM8K-64 `82.8%` (base `77.3%`, base-FHE `26.6%`). Stock-ops plaintext check: `12.84 / 83.5% / 76.2%` (`<=1.1 pp` drift). CKKS depth: `689` levels, `63` refreshes/token (`~6s`/token bootstraps on H100).
  - **P2d (NO-GO at 400 steps — everything poly except Attention):** Stable (0 non-finite), PPL `268.6`, ARC `25.5%`, GSM8K `0.0%`. Full circuit overflows during calibration due to poly attention.
- [x] **Obj A3 (WS5 — DONE, `58d716cd`, `$0.61`):** Separated offline weight pre-encoding from online encrypted token inference in `ws5_gpu_verify` on H100, added P1c soft-norm (deg-15 + 1 Newton step), and verified **MLP (`3.3e-7`, `0.45s`), Mamba-2 (`1.7e-6`, `2.76s`), Attention (`1.8e-6`, `0.77s`), and 4-layer consecutive stack (`3.5e-5`, `8.89s`, 22 bootstraps)** on actual P1c weights (`results/ckks/P1C_H100.md`).

### Phase B — Corpus & Full Post-Training (IN PROGRESS)
- [x] **Obj B1 (WS3 — DONE, `ceaa3995`, `$39.39` Nebius):** Generated `86,974` deduped rows (`85,036` train + `1,938` calib), `0` exact/13-gram/Jaccard overlaps against GSM8K/ARC-C/IFEval/WikiText-103/`fresh_eval_v1`, uploaded private to `mbdalpha/nemotron-4b-fhe-distill` @ `b55c8ee8`.
- [ ] **Obj B2 (Full Distillation — IN PROGRESS, 1× H200):** Run full Halo FHE distillation on `mbdalpha/nemotron-4b-fhe-distill` @ `b55c8ee8` using P1c's winning soft-norm + 50% plaintext KL anchor recipe, recalibrate P1/P1.5/P2 (and check lower-degree norms/activations), upload private to `mbdalpha/nemotron-3-nano-4b-fhe`, and run full seed-0 `eval_fhe.py`.

### Phase C — Merge, 3-Seed Evals, Clean-Clone Verification & Publish (Dec 12–13)
- [ ] **Obj C1:** Merge verified `fhe/ws2-gate`, `fhe/ws4-eval`, `fhe/ws5-ckks` into `work`.
- [ ] **Obj C2:** Run 3-seed `eval_fhe.py` + `pareto_sweep.py` on final checkpoint + end-to-end HEonGPU H100 receipts on the final trained weights.
- [ ] **Obj C3:** Run clean-clone reproducibility check on **NVIDIA Brev** (`whitehalo` / stock Halo 1.3.1).
- [ ] **Obj C4 (Only on User Approval):** Populate dashboard & writeup with real JSONs, scrub secrets (`trufflehog`), pass `audit_submission.py --final`, flip HF repos public, publish writeup & X post, push `work` to `mbdalpha/halo` before **Dec 13 23:59 PT**.
