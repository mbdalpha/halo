# FHE-Adapted Nemotron-3-Nano-4B — Status & Agent Handoff

> **Last Updated:** 2026-12-10 19:50 UTC  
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
| **WS2: Stability & Full Train** | `fhe/ws2-gate` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws2-gate` | **FULL TRAIN DONE (`fbd68799`)** | 2,000 steps (32k convs) on 1× H200 (`$20.33`), uploaded private to `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61e`. Seed-0 `eval_fhe.py`: Stock-ops `91.5 / 86.0 / 83.0 / 28.4 / 13.68`; **P1** `88.0 / 82.0 / 76.0 / 25.6 / 14.10` (`689/63`); **P2** `86.5 / 82.0 / 75.0 / 25.6 / 14.12` (`955/87`); **P2-no-Newton** `87.5 / 81.2 / 75.0 / 21.6 / 14.42` (`763/70`). Fixed cached Mamba decoding bug (`b5c8e87c`). |
| **WS4: Eval & Pareto** | `fhe/ws4-eval` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws4-eval` | **DONE** | `eval_fhe.py` + `pareto_sweep.py` verified on H100 (base seed 0). Ready to merge. |
| **WS5: HEonGPU CKKS** | `fhe/ws5-ckks` | `/home/dev/hoplite-transfer/ready/home/k/halo-wt/ws5-ckks` | **TIER 1+2 DONE (`dc0184e6`)** | **4.16x total H100 speedup (`129.3s→31.1s/tok` w/ refresh; `37.3s` out-of-sample P2)**, bootstraps `765→175` (**4.37x fewer**), Mamba `2.76s→0.88s`, MLP `0.45s→0.29s`, 4-layer stack `5.8e-6` max abs (`2.5e-5` P2), `$1.65` Modal spend. Uses `slim(14)` + per-level pre-compensated bootstrap + fused Newton/gain-fold + OpenMP + 4x smaller `out_proj`. |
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

### Phase B — Corpus & Full Post-Training (DONE!)
- [x] **Obj B1 (WS3 — DONE, `ceaa3995`, `$39.39` Nebius):** Generated `86,974` deduped rows (`85,036` train + `1,938` calib), `0` exact/13-gram/Jaccard overlaps against GSM8K/ARC-C/IFEval/WikiText-103/`fresh_eval_v1`, uploaded private to `mbdalpha/nemotron-4b-fhe-distill` @ `b55c8ee8`.
- [x] **Obj B2 (Full Distillation — DONE, `fbd68799`, `$20.33` Modal):** 2,000 steps on 1× H200 (`mbdalpha/nemotron-4b-fhe-distill@b55c8ee8`), uploaded private to `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61e`. Fixed cached Mamba decoding (`b5c8e87c`), padding `0*inf` (`45e928db`), and false non-finite flags (`d64da20f`). Seed-0: Stock-ops `91.5 / 86.0 / 83.0 / 28.4 / 13.68`; P1 `88.0 / 82.0 / 76.0 / 25.6 / 14.10`; P2 `86.5 / 82.0 / 75.0 / 25.6 / 14.12`.

### Phase C — Merge, 3-Seed Evals, Clean-Clone Verification & Publish (CURRENT)
- [ ] **Obj C1 (IN PROGRESS):** Merge verified `fhe/ws3-data` (`ceaa3995`), `fhe/ws4-eval` (`e54f2ec6`), `fhe/ws2-gate` (`fbd68799`), and `fhe/ws5-ckks` (`dc0184e6`) into `work` (local + private `origin/work` only), verify repo delta `<100 MB` & zero files `>10 MB` & `audit_submission.py` pre-final PASS.
- [ ] **Obj C2:** Run 3-seed `eval_fhe.py` + `pareto_sweep.py` on final checkpoint + end-to-end HEonGPU H100 receipts on the final trained weights.
- [ ] **Obj C3:** Run clean-clone reproducibility check on **NVIDIA Brev** (`whitehalo` / stock Halo 1.3.1).
- [ ] **Obj C4 (Only on User Approval):** Populate dashboard & writeup with real JSONs, scrub secrets (`trufflehog`), pass `audit_submission.py --final`, flip HF repos public, publish writeup & X post, push `work` to `mbdalpha/halo` before **Dec 13 23:59 PT**.

### Phase D — WS5 Speed Levers & P3 Evals (merged on `work`)
Combined Modal spend `$19.70` (`1.94 + 2.88 + 4.98 + 1.16 + 8.74`), plus Turbo `$19.60` (`14.85 + 4.75`, not yet merged for attempt 3).
- [x] **Lever #2 — Cheddar (`f5365e76`, `results/ckks/CHEDDAR_H100.md`, `$1.94`):** Cheddar hoisted + `PAccum`. `12.70 s` P2 / `13.01 s` P3 per-layer sum; real 42-layer P3 token **`23.17 s`** on 1× H100.
- [x] **P3 3-seed eval (`5dc3df78`, `results/final/SUMMARY.md`, `$2.88`):** Trained P3 composite **`67.2 ± 1.5`** (`-0.1 ± 0.2` vs P2), PPL `14.34 ± 0.19`, `+27.8` vs Base P3. `circuits/p3.json` uploaded to private HF @ `03f0150c`.
- [x] **Lever #3 — Low-degree activations (`2fc674ee`, `results/final/LOWDEG_ACT_PROBE.md`, `$4.98`):** Zero-shot exact power-of-two neuron rescaling gives deg-31 `ReLU^2` on all 17 MLPs and deg-31 `SiLU` on 13/21 Mamba layers. PPL `13.777`, ARC-C `78.5`, GSM8K `78.1`. `1.16x` projected matmul savings, but **0 bootstraps saved** on the H100 circuit (11 levels per refresh on `slim(14)`).
- [x] **Lever #4 — Batched slots (`61f13d4b`, `results/ckks/BATCHED_SLOTS_H100.md`, `$1.16`):** `--lanes B` packs `B=1/2/4/8` users per ciphertext. 90/90 lane outputs pass (`<1e-4`). JIT: `1.52x` (`13.34 s/tok` amortized at `B=8`). Pre-encoded: `1.12x` (`11.77 s/tok` at `B=2`).
- [x] **Lever #1 — Multi-GPU (`54263212`, `results/ckks/MULTIGPU_H100.md`, `$8.74`):** `--gpus G` shards matvec giant steps and SSM state. `4x H100`: `15.37 s` real 42L P3 (`10.14 s` P2 sum). `8x H100`: **`13.76 s`** real 42L P3 (`13.95 s` with refresh), **`9.4x` vs Day-1 `129.3 s`**. `4x H200`: `12.81 s`.
- [x] **Turbo (`fhe/ws5-turbo`, `results/ckks/TURBO_H100.md`, `$19.60`):** Constants encoded once per device and level, smaller per-GPU baby steps, Chebyshev subtrees on peers, batch users fanned out. Real 42L P3 on `8x H100`: **`6.99 s/tok`** (`7.18 s` with refresh, cold first token `10.74 s`), `1.97x` vs Lever #1, **`18.5x` vs Day-1**; ` This` + top-5 in order, KL `2.3e-8`. `1x H100` same container: `25.42 -> 18.57 s`. **`8x H100 x B=8` (8 users): unverified.** One warm pass logged `16.17 s/batch` (`2.02 s/tok` amortized, `0.495 tok/s` aggregate), but no attempt decrypted a lane, so there is no per-user parity, refresh time or next token. Attempt 3 (`$4.75`) never finished setup within its 480 s step limit. The stand-in has 8/8 lanes within `4.6e-14` of 1/1.
- [x] **Overnight (`fhe/ws5-overnight`, `results/ckks/OVERNIGHT_SPEED_H100.md`, `$22.70`):** BootReal (one EvalMod per bootstrap: `18.7 -> 14.9 ms`), batched JIT encode (`30 -> 12 µs`/diagonal, word-identical), peers encode ahead with GPU 0 out of the giant steps. **Security: the h=192 chain every Cheddar receipt used (log PQ `1742.3`) estimates at `125.5` bits** (lattice-estimator, MATZOV, primal hybrid); regenerated with dnum 8 (log PQ `1680.4`, same levels) it is **`129.7` bits** at `+5%` time. On the 129.7-bit chain, real 42L P3: **`8x H100 5.73 s/tok`** (`5.89 s` with refresh, `0.175 tok/s`, **`22.6x` vs Day-1**, 4 warm passes within 0.3%), **`1x H100 13.42 s/tok`** (`14.57 s`, `9.6x`), **`8x H100 x B=8` complete: `1.906 s/tok` amortized (`0.525 tok/s`), `2.053 s` with refresh**, all 8 lanes decrypt their own top-1 with top-5 in order. Old chain (comparable to earlier receipts): `5.60 s` / `12.85 s` / `1.776 s` (Turbo paths same container `7.23 s` / `18.25 s`). ` This` + top-5 + KL `< 3.1e-8` on every B=1 run. BootReal costs `+3-5%` median layer rel L2 on the old chain. 8x target `<= 5.0 s` not met.
- [x] **Merge of Levers #4 + #1 (`work`):** `ws5_gpu_verify.cpp` has one matvec core (`Ops::run_matvec`). It shards giant steps over the fleet for single, chunk-sum (MLP `down_proj`) and per-user (`matvec_users`) jobs, so `--lanes` and `--gpus` compose. Mamba's per-user state holds GPU-placed `Held` SSM ciphertexts. CPU plaintext stand-in: P3 stack (Mamba + MLP + staged attention) at `G/B = 1/1, 4/1, 1/2, 1/4, 1/8, 4/2, 8/8`. Every lane matches `G=1 B=1` within `4.3e-14`, `shard_check` `6.7e-16`, and `G=1 B=1` is bit-identical to pre-merge `fhe/ws5-multigpu`. **Combined `--lanes` + `--gpus` not yet run on H100.**
