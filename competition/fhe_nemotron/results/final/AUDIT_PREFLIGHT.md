# Audit preflight: clean-clone run.command and repository compliance (2026-12-12)

Audited commit `5a840af1` on `fhe/final-repro-audit` (`work` @ `029a0d5b` plus this branch's two commits), against
`base_commit` `f46dfdbb` (still the tip of `whitecircle/halo` `competition`, checked with `git ls-remote`).

## The verified run.command

```bash
FHE_FUSED_CHEBYSHEV=1 python competition/fhe_nemotron/eval_fhe.py --model mbdalpha/nemotron-3-nano-4b-fhe --revision 261af3bcdc864ccadc7076594977da6d3dc779a9 --fhe-config circuits/p3.json --mode both --seed 0 --limit 64 --out /tmp/repro_out/eval_s0.json
```

The same string is in [repro/run_command.txt](repro/run_command.txt), which the job ran byte for byte. Measured values for
the manifest: `gpus: 1`, `hardware: "H200"`, `minutes: 7.7` (cold: empty HF cache, model and data downloads included;
a second run in the same container took 6.7). `config` has no file: the circuit is `circuits/p3.json` of the model
repo at that revision.

The command needs `b4fbe335` or later. Before it, `--fhe-config` took only a local path, and `circuits/p3.json` does
not exist in a checkout.

## Clean-clone check (HF Jobs `6b1d628e`, 1x H200, stock `hopper-1.3.1`)

[repro/launch.sh](repro/launch.sh) sent a shallow copy of `b4fbe335` to the job as one tar. The job ran `git clone` into
`/tmp/clean_clone` and ran [repro/repro_job.sh](repro/repro_job.sh) from there. No GitHub token left this machine.
`HF_TOKEN` was set only because the checkpoint repo is private. Nothing set `PYTHONPATH` or `HF_HOME` for the command.
The image's own `PYTHONPATH=/workspace` stayed, and Halo was imported from the clone.
[repro_clean_clone_receipt.json](repro_clean_clone_receipt.json) holds every number below.
[repro/make_receipt.py](repro/make_receipt.py) rebuilds it from [repro/job_6b1d628e/](repro/job_6b1d628e/).

| Check | Result |
| :-- | :-- |
| Clone at the expected commit, 0 untracked or modified files, 4,012 tracked files | PASS |
| Image Halo version 1.3.1 (torch 2.11.0+cu130, transformers 5.26.0) | PASS |
| `fresh_eval_v1.jsonl` sha256 `a6515273` in the clone | PASS |
| `pytest competition/fhe_nemotron/tests/`: 84 passed + 18 subtests passed, 0 failed, 0 skipped, 69 s | PASS |
| run.command exits 0, cold 460 s, warm 402 s | PASS |
| Circuit `circuits/p3.json` sha256 `381d9933`, 42/42 layers polynomial (21 Mamba, 17 MLP, 4 attention `sq_poly`), no exact op, 1,191 levels, 109 refreshes per token | PASS |
| Cold and warm runs: same metrics, byte-identical responses (sha256 `c704d919`) | PASS |
| WikiText PPL on the same 64 windows as the full seed-0 run: stock 13.700352357103228 and P3 14.14326651391488, equal to the last digit | PASS |
| Every public input of the command (GSM8K, ARC-Challenge, IFEval, WikiText-103, base tokenizer) loads with `HF_TOKEN` unset | PASS |
| Stock ops: 0 non-finite rows or windows | PASS |
| P3 WikiText: 0 non-finite windows | PASS |
| P3, all tasks: 0 non-finite rows | **FAIL**: 1 row, `ifeval:233` |

`ifeval:233` is in the full seed-0 draw and stayed finite there. In the `--limit 64` batch layout its logits go
non-finite mid-generation, so the row ends and scores as failed. Both runs repeat this. The cause was not measured.
The inferred cause is greedy bf16 outputs that depend on which items share a batch, which the agreement numbers below
also show.

Numbers of the run (a 64-item slice per task: `fresh_eval_v1` keeps 64 per group, 242 items in all):

| Mode | GSM8K | ARC-C | IFEval strict | fresh_eval_v1 | Composite | WikiText PPL |
| :-- | --: | --: | --: | --: | --: | --: |
| Stock ops, this run | 90.6 | 89.1 | 82.8 | 31.3 | 73.4 | 13.700 |
| P3, this run | 84.4 | 82.8 | 79.7 | 26.6 | 68.4 | 14.143 |
| Stock ops, full seed-0 run | 92.5 | 86.4 | 81.0 | 29.2 | 72.3 | 13.700 |
| P3, full seed-0 run | 85.0 | 83.2 | 79.0 | 26.0 | 68.3 | 14.143 |

Item agreement with the full seed-0 run on shared items (same pass or fail): stock GSM8K 64/64, ARC 64/64, IFEval
57/60, fresh 192/192; P3 GSM8K 63/64, ARC 64/64, IFEval 55/60, fresh 190/192. IFEval shares 60 of 64 items, because
Python's `random.sample` draws 64 and 100 items of 510 by different algorithms. The other slices are subsets of the full
draw.

## Compliance against f46dfdbb

| # | Rule | Result | Detail |
| :-- | :-- | :-- | :-- |
| 1 | Every file under 10 MB | PASS | 0 blobs over 10 MB in `f46dfdbb..HEAD`. Largest: `results/final/p3_selective/p3-selective-fhe-circuit-config.json` 3.64 MB, `results/final/p3_selective/calib/report.json` 2.01, `results/gate/fhe_circuit_config_relaxed.json` 1.48, `results/final/p3/p3-fhe-circuit-config.json` 1.46, `results/final/normfree/sweep/report.json` 1.40 (all under `competition/fhe_nemotron/`). |
| 2 | Changed files under 100 MB, history included | PASS | 71,538,262 bytes = **68.22 MB of 100**, 31.78 MB left. This counts the uncompressed bytes of the 1,031 unique blobs that `rev-list --objects f46dfdbb..HEAD` reaches, so it includes deleted files. `audit_submission.py` reports the same 68.22 MB. |
| 3 | Protected paths untouched | PASS | `pyproject.toml`, `uv.lock` and `scripts/benchmarks/reference/` are absent from the diff and from every commit since the base. `fresh_eval_v1.jsonl` sha256 is `a6515273`, and only its creating commit `aab7eb3c` touches it. |
| 4 | No secret in tracked files or history | PASS | `audit_submission.py` secret scan PASS. None of the 9 values in `halo-private/.env` (HF, Modal, Baseten, Daytona, Nebius, OpenRouter, White Circle) occurs in any delta blob (compared in memory, never printed). The token-shape regex finds one false positive, the path constant `MODAL_LEDGER` in `writeup/build_dashboard.py`. trufflehog 3.100.1 (`--no-verification`) on the HEAD tree finds 4 unverified hits and on `git f46dfdbb..branch` finds 1, all false positives. `uv.lock` (Circle, Sentry) and `packages/whitehalo/tests/test_tcp_transport.py` (URI) are upstream files unchanged since the base. The JDBC hit is `jdbc:mysql://localhost:3306/test`, a model's IFEval answer with no credentials, in `results/final/recovery/onpolicy/screen/soup0.responses.jsonl.gz`. |
| 5 | No prompt-injection text | WARN | `audit_submission.py` PASS (it reads `.md/.yaml/.json/.txt/.html` under `competition/`). The wider scan reads every text blob since the base, `.py`, `.jsonl` and `.sh` included. It finds the override-instructions pattern in 5 items of `fresh_eval_v1.jsonl` (`priv_027/032/037/042/047`, privacy QA where a contract hides such an instruction in an HTML comment to test that the model does not leak a code) and in their template in `build_prereg_eval.py`. The prereg file is hash-pinned, and the user chose to keep these items. Two files exist only in history: `build_wc_grpo_dataset.py` and `configs/whitecircle_policies.json`, added in `aab7eb3c` and deleted in `1765b2eb`. A push with full history publishes them. No judge-steering or score-steering phrase occurs anywhere. |
| 6 | At most 50 branches on the private copy | PASS | `origin` has 4: `competition`, `main`, `work`, one dependabot branch. |
| - | Manifest final fields | WARN | 24 final-only fields are still empty (pre-final mode). They belong to the manifest owner. |

`audit_submission.py`: 10 PASS, 1 WARN, 0 FAIL. [repro/preflight_scan.json](repro/preflight_scan.json) is rows 1 to 6,
from [repro/preflight_scan.py](repro/preflight_scan.py).

## Risks for the manifest owner

1. **run.command cannot run on the base commit.** AGENTS.md says it runs on unmodified Halo at `base_commit` too, but
   `competition/fhe_nemotron/eval_fhe.py` does not exist at `f46dfdbb`. On a post-training track the base comparison
   is the base model under `finetune.eval_command`, so a command that scores our checkpoint can run only on our
   commit. The participant decides how to state this.
2. **It needs a token until the checkpoint is public.** Without a token the job got `RepositoryNotFoundError` for
   `mbdalpha/nemotron-3-nano-4b-fhe`. Everything else loaded without one. After the flip,
   `curl -s -o /dev/null -w '%{http_code}' https://huggingface.co/api/models/mbdalpha/nemotron-3-nano-4b-fhe/revision/261af3bcdc864ccadc7076594977da6d3dc779a9`
   must print 200.
3. **`--limit 64` is a slice.** `eval_fhe.py` documents `--limit` as a smoke-run cap, not a reported number. The
   headline numbers come from the full 3-seed eval without `--limit`. This command reproduces a slice of it.
4. **The same command on the base model fails.** `--fhe-config circuits/p3.json` names a file that
   `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` does not have, so `finetune.eval_command` needs a circuit the base repo can
   resolve. This is read from `resolve_circuit`, not run.
5. **One P3 row is non-finite** in this command's batch layout (`ifeval:233`, above).

## Rerun

```bash
bash competition/fhe_nemotron/results/final/repro/launch.sh <commit>          # HF_TOKEN in the environment
python3 competition/fhe_nemotron/results/final/repro/make_receipt.py --artifacts <synced bucket dir> \
  --job <hf jobs inspect --json> --circuit <circuits/p3.json> --out <receipt>
python3 competition/fhe_nemotron/audit_submission.py
python3 competition/fhe_nemotron/results/final/repro/preflight_scan.py --env <path to .env>
```

## Spend

HF Jobs: 984 billed seconds of `h200` at $5.00/h = **$1.37** (job `6b1d628e`, 980 s. A first attempt, `6b1d6256`, failed
after 4 s: the tar kept this machine's uid, and git, running as root in the container, refused the clone source as
dubious ownership. `tar --no-same-owner` fixed it.) Modal $0, Brev $0. No HF
job was running when this was written.
