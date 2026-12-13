# FHE-Adapted Nemotron-3-Nano-4B: Status and Agent Handoff

> **Last updated:** 2026-12-12, `work` @ `029a0d5b` + `fhe/final-writeup-manifest`
> **Competition:** White Circle Halo Competition, track `ft-nemotron`; partner tracks `modal`, `nebius`
> **Cutoff:** 2026-12-13 23:59 PT (2026-12-14 07:59 UTC)
> **Base model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f` (3.97B, 42 layers:
> 21 Mamba-2, 17 ReLU² MLP, 4 NoPE attention)
> **Framework:** Halo 1.3.1, `base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`

## 1. Standing rules

1. Stay on Nemotron + FHE. No model pivot, no dropping the encrypted path.
2. Nothing goes public without the user's word in the same conversation: no push to `public` (`mbdalpha/halo`), no
   public HF repo, no writeup URL, no X post, no `final_review: true`.
3. Honest measurement only: judged mode (alpha 1, no clamp), stock-ops regression reported against Halo check #4,
   every number traceable to a receipt under `results/`.
4. Repo hygiene: no `.env` or secret, no file over 10 MB, total delta under 100 MB, protected paths untouched
   (`pyproject.toml`, `uv.lock`, `scripts/benchmarks/reference/`, `eval_data_prereg/fresh_eval_v1.jsonl`).
5. Cloud hygiene: ephemeral Modal apps only (never `modal deploy`), one GPU container at a time, per-worker dollar
   caps, nothing left running.

## 2. Submitted model

| Item | Value | Receipt |
| :-- | :-- | :-- |
| Weights | `mbdalpha/nemotron-3-nano-4b-fhe` `main`: promoted at `3d9fb7e8` (tree = `halo-native` @ `261af3bc`, weights `1a9985b6`), card at `587f6a0e` | `results/halo_native/FULL_RUN_REPORT.md` |
| Previous weights | tag `v1-custom-loop` → `03f0150c` (028bf61e custom-loop weights + their circuits) | Hub |
| Dataset | `mbdalpha/nemotron-4b-fhe-distill` `main` @ `2da8ef5a` (card), data @ `b55c8ee8`; 86,974 rows, 0 eval overlaps | `results/data/` |
| Training | `FHECircuitDistillationTrainer(DistributedTeacherDistillationTrainer)`, `configs/halo_fhe_nemotron4b.yaml`, stock `hopper-1.3.1` image, 1× H200 on HF Jobs, 2,000 steps, seed 0 | `results/halo_native/` |
| Circuits | `circuits/p1.json` (689 levels), `p2.json` (955), `p3.json` (1191, no exact op), sha256 `63f330c2` / `970ac916` / `381d9933` | Hub |
| Both Hub repos | **private** until the user approves the final publish | |

## 3. Headline numbers (all on the submitted weights unless noted)

- **3-seed composite:** P3 **67.5 ± 0.8** (base under the same P3 circuit 38.9 ± 1.1, seeds 0-2: +28.6 ± 1.6 paired), P2 67.2 ± 1.4, P1 67.3 ± 1.4, stock
  70.6 ± 1.9 (base 72.7 ± 1.3). `results/halo_native/eval_3seed_halo_native.json`
- **Halo check #4:** passes GSM8K (−1.5), ARC-C (−0.9), fresh_eval_v1 (−0.4); **fails IFEval −5.3 ± 3.8 (p = 0.017)**.
  510-item IFEval screen −2.5 (p = 0.072).
- **Encrypted, 8× H100, ≤129.7-bit chain:** 6.32 s/token warm, 6.49 s with refresh (19.9× Day 1's 129.3 s on the same
  basis), top-5 = PyTorch, KL 2.0e-8, 29/42 layers within the per-block rule, layer 41 1.95e-4.
  `results/ckks/HALO_NATIVE_CKKS_H100.md`
- **Demo v2, 8× H100:** 92/92 top-1 and 92/92 top-5 (52 encrypted prefill + 40 generated), 9 encrypted refreshes,
  6.617 s/token, median KL 9.7e-9.
- **Progression (028bf61e weights unless noted):** Day 1 129.3 s (P1c per-layer sum, HEonGPU) → HEonGPU P3 43.0 s →
  Cheddar 1× 24.4 → 19.8 → 14.6 (129.7-bit) → 14.1 s (L3) → 8× 5.89 s → 8× Halo-native 6.49 s → 8× with 8 users
  2.05 s per user (1.906 online, 0.525 tok/s aggregate). All with refresh amortized.
- **Security:** main key ≤129.7 bits (lattice-estimator `67e4e7d7`, MATZOV, targeted; MITM hybrids not run on the main
  key), h=32 encapsulation key 166.0 bits. Cheddar test-only randomness; secret key in-process for verification.

## 4. Branches

`work` and private `origin/work` are both at `029a0d5b`. Every workstream branch below is merged into it except the
last three.

| Branch | Merged as | What it holds |
| :-- | :-- | :-- |
| `fhe/ws3-data` | `489efc7b` | corpus generation and decontamination |
| `fhe/ws2-gate` | `9b58e529`, later merges | gate, full 028bf61e training, IFEval recovery rounds |
| `fhe/ws4-eval` | `2b548a0a`, `5dc3df78` | `eval_fhe.py`, 3-seed evals, P3 eval |
| `fhe/ws5-ckks`, `-cheddar`, `-batch`, `-multigpu`, `-turbo`, `-overnight`, `-multitoken`, `-final-push`, `-demo2` | `4da5cb9b` … `c0eb8607` | CKKS verifier, Cheddar port, 8× H100, 129.7-bit chain, multi-token decode |
| `fhe/ws2-p3-attn`, `-lowdeg`, `-ablation`, `-p3sel`, `-normfree` | `a2f98204` … `f7fef9e7` | P3 attention, ablations |
| `fhe/halo-native-train` | `fd2d2b97`, `9a7723da` | Halo-native trainer, full run, 3-seed eval |
| `fhe/ws5-halo-ckks` | `029a0d5b` | Halo-native CKKS receipts and Demo v2 |
| `fhe/final-writeup-manifest` | pending review | HF promotion and cards, dashboard, writeup, this file, manifest |
| `fhe/final-repro-audit` | pending review | clean-clone run of `run.command`, compliance audit |
| `fhe/ws5-brev-scale` | not merged | Brev 8× H100 kit (`b4830550`), never run; nothing on `work` depends on it |

## 5. Before the final submission

- [x] Promote the Halo-native weights to `main` (private) and write both competition cards.
- [x] Dashboard (`writeup/index.html`), writeup draft, `submission.yaml` and `SUBMISSION.md` (`final_review: false`).
- [ ] Merge `fhe/final-writeup-manifest` and `fhe/final-repro-audit`; reconcile `run.command` with the audit's
      verified command.
- [x] Base model scored under the Halo-native P3 circuit at seeds 0-2 (HF Jobs `6b1ea8fe`, $2.43): 38.87 ± 1.12, so
      `result.baseline` has three repeats.
- [ ] Scrub and upload trajectories (`trufflehog`), list them in `trajectories`.
- [ ] **User approval required:** flip both Hub repos public, publish the writeup (HF Space or Lovable) and fill
      `writeup`, post on X and fill `finetune.post`, push `work` to `public`, set `final_review: true`.

## 6. Spend

| Platform | Spend | Source |
| :-- | --: | :-- |
| Modal, training and eval jobs | $99.15 estimated (144 launches, client wall time × list price) | `results/gate/modal_ledger.jsonl` |
| Modal, CKKS verifier receipts | itemized per report (largest: overnight $22.70, Turbo $19.60, Halo-native $13.78) | `results/ckks/*.md` |
| HF Jobs | $24.56 (Halo-native smoke + full run), plus the audit branch's clean-clone job | `results/halo_native/` |
| Nebius Token Factory | $39.39 of a $42 cap | `results/data/nebius_receipt.json` |
| NVIDIA Brev | $0 | - |

## 7. Lessons worth keeping

- Polynomial norms must bound the normalized amplitude `sqrt(v) p(v)` (relative, not uniform, error), or rare tokens
  compound. Calibrate downstream of the circuit. Train with no clamps and a stock-ops anchor on half the micro-batches.
- Degree 127 is the lowest lossless activation degree on these weights without the power-of-two rescale.
- In CKKS, never multiply large values by masked (zero) slots at a small scale, and apply `2^-k` range scales last.
- Log setup phases with timestamps and give setup its own time limit before any 8× run.
- Do not write into a worktree while `modal run` uploads it.
