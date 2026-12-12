#!/usr/bin/env python3
"""Builds repro_clean_clone_receipt.json from a repro_job.sh output folder (synced from the job's bucket), the job's
`hf jobs inspect` JSON and the circuit file the run scored. It checks the two runs of run.command against each other
(determinism) and against the full seed-0 eval of the same weights in results/halo_native/full_run/eval (WikiText
uses the same 64 windows; GSM8K, ARC and fresh_eval_v1 items at --limit 64 are a subset of the full draw, IFEval's
draw overlaps it). Standard library only.

    python3 competition/fhe_nemotron/results/final/repro/make_receipt.py --artifacts /tmp/repro_artifacts \
        --job job.json --circuit p3.json --out competition/fhe_nemotron/results/final/repro_clean_clone_receipt.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL_RUN = HERE.parents[1] / "halo_native" / "full_run" / "eval"
P3_SHA256 = "381d9933b833be1f53038738626ca976414b4e758287164e666317ff66ba8c13"
H200_USD_PER_HOUR = 5.00


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def responses(run_dir: Path) -> list[dict]:
    path = run_dir / "eval_s0.responses.jsonl"
    return read_jsonl(path if path.exists() else path.with_suffix(".jsonl.gz"))


def by_key(records: list[dict], mode: str) -> dict[str, dict]:
    return {r["id"]: r for r in records if r["mode"] == mode}


def answer(record: dict) -> object:
    return record.get("response", record.get("predicted"))


def agreement(ours: dict[str, dict], theirs: dict[str, dict]) -> dict[str, dict]:
    """Per task: items in both, same pass/fail, identical response or predicted letter."""
    out: dict[str, Counter] = {}
    for item_id, rec in ours.items():
        ref = theirs.get(item_id)
        if ref is None:
            continue
        c = out.setdefault(rec["task"], Counter())
        c["overlap"] += 1
        c["same_outcome"] += rec["passed"] == ref["passed"]
        c["identical_output"] += answer(rec) == answer(ref)
    return {task: dict(c) for task, c in sorted(out.items())}


def summarize(tasks: dict) -> dict:
    return {
        name: {k: t.get(k) for k in ("n", "acc", "nonfinite_items", "ppl", "ppl_nonfinite_windows", "wall_time_s")}
        for name, t in tasks.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, required=True, help="repro_job.sh output folder")
    parser.add_argument("--job", type=Path, required=True, help="`hf jobs inspect` output (JSON list)")
    parser.add_argument("--failed-job", type=Path, default=None, help="inspect JSON of a failed earlier attempt")
    parser.add_argument("--circuit", type=Path, required=True, help="circuits/p3.json the run scored")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    a = args.artifacts

    env = json.loads((a / "env.json").read_text())
    command = (HERE / "run_command.txt").read_text().strip()
    runs = {name: json.loads((a / name / "eval_s0.json").read_text()) for name in ("cold", "warm")}
    timing = {name: json.loads((a / name / "timing.json").read_text()) for name in ("cold", "warm")}
    records = {name: responses(a / name) for name in ("cold", "warm")}
    cold = runs["cold"]

    circuit_bytes = args.circuit.read_bytes()
    circuit = json.loads(circuit_bytes)
    block_types = Counter(layer["block_type"] for layer in circuit["layers"].values())

    suite = ET.parse(a / "pytest.xml").getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    pytest_rc = json.loads((a / "pytest_rc.json").read_text())
    zero_token = json.loads((a / "zero_token.json").read_text())

    ref_stock = json.loads((FULL_RUN / "halo_s0_p1.json").read_text())
    ref_p3 = json.loads((FULL_RUN / "halo_s0_p3.json").read_text())
    ref_stock_records = by_key(read_jsonl(FULL_RUN / "halo_s0_p1.responses.jsonl.gz"), "plaintext")
    ref_p3_records = by_key(read_jsonl(FULL_RUN / "halo_s0_p3.responses.jsonl.gz"), "fhe")

    job = json.loads(args.job.read_text())[0]
    jobs = [job] + ([json.loads(args.failed_job.read_text())[0]] if args.failed_job else [])
    billed_s = sum(j["durations"]["running_secs"] for j in jobs)

    def nonfinite(report_tasks: dict) -> int:
        return sum(
            (t.get("nonfinite_items") or 0) + (t.get("ppl_nonfinite_windows") or 0) for t in report_tasks.values()
        )

    p3_nonfinite_rows = [
        {
            "id": r["id"],
            "passed": r["passed"],
            "in_full_seed0_draw": r["id"] in ref_p3_records,
            "full_seed0_nonfinite": ref_p3_records[r["id"]]["nonfinite_logits"] if r["id"] in ref_p3_records else None,
        }
        for r in records["cold"]
        if r["mode"] == "fhe" and r["nonfinite_logits"]
    ]
    model_checks = {
        "stock_zero_nonfinite": nonfinite(cold["tasks"]["plaintext"]) == 0,
        "p3_wikitext_zero_nonfinite_windows": cold["tasks"]["fhe"]["wikitext103"]["ppl_nonfinite_windows"] == 0,
        "p3_zero_nonfinite_rows_all_tasks": nonfinite(cold["tasks"]["fhe"]) == 0,
    }
    checks = {
        "clone_at_expected_commit": env["clone_head"] == env["expected_commit"],
        "clone_has_no_untracked_or_modified_files": env["clone_untracked_or_modified"] == 0,
        "stock_halo_1_3_1_image": env["image_halo_version"] == "1.3.1",
        "prereg_eval_sha256_a6515273": env["fresh_eval_v1_sha256"].startswith("a6515273"),
        "pytest_all_passed": pytest_rc["rc"] == 0
        and int(suite.get("failures", 0)) == 0
        and int(suite.get("errors", 0)) == 0,
        "both_runs_exit_0": all(t["rc"] == 0 for t in timing.values()),
        "cold_run_under_12_min": timing["cold"]["wall_ms"] < 12 * 60_000,
        "p3_circuit_sha256_381d9933": cold["fhe_config_sha256"] == P3_SHA256
        and hashlib.sha256(circuit_bytes).hexdigest() == P3_SHA256,
        "p3_42_of_42_layers_polynomial": len(circuit["layers"]) == 42 and not cold["circuit"]["exact_ops"],
        "warm_run_reproduces_cold_metrics": runs["warm"]["metrics"] == cold["metrics"]
        and runs["warm"]["plaintext_check"] == cold["plaintext_check"],
        "public_inputs_load_without_token": not zero_token["hf_token_set"]
        and bool(zero_token["public_inputs_loaded"]),
    }

    receipt = {
        "what": "Clean-clone reproducibility check of run.command inside the stock Halo 1.3.1 image on HF Jobs 1x H200",
        "verdict": {
            "reproducibility": "PASS" if all(checks.values()) else "FAIL",
            "model": "PASS" if all(model_checks.values()) else "FAIL",
        },
        "checks": checks,
        "model_checks": model_checks,
        "p3_nonfinite_rows": p3_nonfinite_rows,
        "run_command": command,
        "run_from": f"{env['clone_dir']} (git clone of a shallow copy of {env['clone_head'][:12]}; "
        f"{env['clone_tracked_files']} tracked files, nothing else)",
        "environment_of_the_command": {
            "PYTHONPATH": env["PYTHONPATH"],
            "HF_HOME": env["HF_HOME"],
            "hf_cache_before_cold_run": "absent" if not env["hf_cache_exists_before_runs"] else "present",
            "HF_TOKEN": "set (checkpoint repo is private)" if env["hf_token_set"] else "unset",
        },
        "job": {
            "id": job["id"],
            "flavor": job["flavor"],
            "image": job["docker_image"],
            "created_at": job["created_at"],
            "running_secs": job["durations"]["running_secs"],
        },
        "spend_usd": {
            "rate_per_hour": H200_USD_PER_HOUR,
            "billed_running_secs_all_attempts": billed_s,
            "total": round(billed_s / 3600 * H200_USD_PER_HOUR, 2),
            "attempts": [{"id": j["id"], "stage": j["status"]["stage"]} for j in jobs],
        },
        "environment": {
            k: env[k]
            for k in (
                "image",
                "image_halo_version",
                "halo_imported_from",
                "python",
                "torch",
                "transformers",
                "datasets",
                "huggingface_hub",
                "gpu",
            )
        },
        "clone": {
            k: env[k]
            for k in ("clone_head", "clone_tracked_files", "clone_untracked_or_modified", "fresh_eval_v1_sha256")
        },
        "wall_clock_s": {
            "cold": round(timing["cold"]["wall_ms"] / 1000, 1),
            "warm": round(timing["warm"]["wall_ms"] / 1000, 1),
            "cold_eval_timing": cold["timing"],
            "warm_eval_timing": runs["warm"]["timing"],
            "note": "cold = empty HF cache, model and data downloads included; warm = second run in the same container",
        },
        "pytest": {
            "command": "python -m pytest -q -p no:cacheprovider competition/fhe_nemotron/tests/",
            "tests": int(suite.get("tests", 0)),
            "failures": int(suite.get("failures", 0)),
            "errors": int(suite.get("errors", 0)),
            "skipped": int(suite.get("skipped", 0)),
            "rc": pytest_rc["rc"],
            "wall_s": round(pytest_rc["wall_ms"] / 1000, 1),
        },
        "stock_ops": {"metrics": cold["plaintext_check"], "tasks": summarize(cold["tasks"]["plaintext"])},
        "p3": {
            "metrics": cold["metrics"],
            "tasks": summarize(cold["tasks"]["fhe"]),
            "ckks_telemetry": cold["ckks_telemetry"],
        },
        "circuit": {
            "repo_file": "mbdalpha/nemotron-3-nano-4b-fhe@261af3bc circuits/p3.json",
            "sha256": cold["fhe_config_sha256"],
            "exact_ops": cold["circuit"]["exact_ops"],
            "attn_mode": cold["circuit"]["attn_mode"],
            "mamba_decay_mode": cold["circuit"]["mamba_decay_mode"],
            "layers": len(circuit["layers"]),
            "layers_by_block_type": dict(block_types),
            "total_ckks_levels": cold["circuit"]["total_ckks_levels"],
            "estimated_refreshes_per_token": cold["circuit"]["estimated_refreshes_per_token"],
        },
        "determinism_cold_vs_warm": {
            "metrics_equal": runs["warm"]["metrics"] == cold["metrics"],
            "stock_metrics_equal": runs["warm"]["plaintext_check"] == cold["plaintext_check"],
            "stock": agreement(by_key(records["warm"], "plaintext"), by_key(records["cold"], "plaintext")),
            "p3": agreement(by_key(records["warm"], "fhe"), by_key(records["cold"], "fhe")),
        },
        "vs_full_seed0_run": {
            "reference": "results/halo_native/full_run/eval/halo_s0_p1.json (stock) and halo_s0_p3.json (P3), "
            "same weights, same image, no --limit",
            "wikitext_ppl_same_64_windows": {
                "stock": {
                    "repro": cold["plaintext_check"]["wikitext103_ppl"],
                    "full_run": ref_stock["plaintext_check"]["wikitext103_ppl"],
                },
                "p3": {"repro": cold["metrics"]["wikitext103_ppl"], "full_run": ref_p3["metrics"]["wikitext103_ppl"]},
            },
            "full_run_metrics": {"stock": ref_stock["plaintext_check"], "p3": ref_p3["metrics"]},
            "item_agreement_stock": agreement(by_key(records["cold"], "plaintext"), ref_stock_records),
            "item_agreement_p3": agreement(by_key(records["cold"], "fhe"), ref_p3_records),
            "note": "Greedy outputs depend on the batch layout (bf16), and --limit 64 batches different items "
            "together than the full draw, so a few generations differ. WikiText windows are scored one at a time.",
        },
        "zero_token_check": zero_token,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("verdict", "checks", "model_checks", "p3_nonfinite_rows")}, indent=2))
    return 0 if receipt["verdict"]["reproducibility"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
