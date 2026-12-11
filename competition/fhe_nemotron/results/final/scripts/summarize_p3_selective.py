"""Paired seed-0 summary of P3-Selective against the ablation's p3_all, exact_mamba_decay and stock arms, and its gate.

    python summarize_p3_selective.py <p3_selective_eval.py out dir> <calibration report.json> <ckks_budget.jsonl>

The reference arms are ablation_p3_exact_ops_raw/ (same model load settings, items and graders); the slices must equal
eval/trained_s0_p3.json's. Gate (fixed before the run): mean(GSM8K, ARC-C) recovery >= 50% and WikiText ppl recovery
>= 50% of the p3_all -> stock gap, with 0 non-finite items and windows. Writes p3_selective/p3_selective_step1.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_p3_exact_ops import ACC_KEYS, EVAL, FINAL, TASKS, load_records, paired, recovery, stock_agreement  # noqa: E402

RAW = FINAL / "ablation_p3_exact_ops_raw"
REFERENCE_ARMS = ("p3_all", "exact_mamba_decay", "stock")
GATE_PCT = 50.0


def responses(run_dir: Path, arm: str) -> Path:
    plain = run_dir / f"{arm}.responses.jsonl"
    return plain if plain.exists() else plain.with_suffix(".jsonl.gz")


def metrics(report: dict) -> dict:
    t = report["tasks"]
    acc = {ACC_KEYS[k]: t[k]["acc"] for k in TASKS}
    return {
        **acc,
        "mean_gsm8k_arc": sum(acc.values()) / len(acc),
        "wikitext103_ppl": t["wikitext103"]["ppl"],
        "wikitext103_nonfinite_windows": t["wikitext103"]["ppl_nonfinite_windows"],
        "nonfinite_items": sum(t[k]["nonfinite_items"] for k in TASKS),
    }


def main(run_dir: Path, calib_report: Path, budget_path: Path) -> int:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    reference = json.loads((EVAL / "trained_s0_p3.json").read_text())
    slices = {t: manifest["suite"][t] == reference["suite"][t] for t in (*TASKS, "wikitext103")}
    if not all(slices.values()):
        raise SystemExit(f"item slices differ from trained_s0_p3.json: {slices}")

    arms = {a: json.loads((RAW / f"{a}.json").read_text()) for a in REFERENCE_ARMS}
    records = {a: load_records(RAW / f"{a}.responses.jsonl.gz") for a in REFERENCE_ARMS}
    arms["p3_selective"] = json.loads((run_dir / "p3_selective.json").read_text())
    records["p3_selective"] = load_records(responses(run_dir, "p3_selective"))

    m = {a: metrics(r) for a, r in arms.items()}
    p3, stock = m["p3_all"], m["stock"]
    rows = {}
    for a in ("p3_selective", "exact_mamba_decay"):
        rows[a] = {
            **m[a],
            "paired_vs_p3_all": {t: paired(records[a], records["p3_all"], t) for t in TASKS},
            "paired_vs_stock": {t: paired(records[a], records["stock"], t) for t in TASKS},
            "stock_agreement": {t: stock_agreement(records[a], records["p3_all"], records["stock"], t) for t in TASKS},
            "recovery_pct_of_p3_to_stock_gap": {
                k: recovery(m[a][k], p3[k], stock[k])
                for k in ("gsm8k_acc", "arc_challenge_acc", "mean_gsm8k_arc", "wikitext103_ppl")
            },
        }
    rows["p3_selective"]["paired_vs_exact_mamba_decay"] = {
        t: paired(records["p3_selective"], records["exact_mamba_decay"], t) for t in TASKS
    }
    rec = rows["p3_selective"]["recovery_pct_of_p3_to_stock_gap"]
    sel = m["p3_selective"]
    decay = arms["p3_selective"].get("decay_telemetry", {})
    totals = decay.get("totals", {})
    gate = {
        "rule": f"mean(GSM8K, ARC-C) and WikiText ppl each recover >= {GATE_PCT}% of the p3_all -> stock gap; "
        "0 non-finite items and windows; no clamp on the judged decay",
        "composite_recovery_pct": rec["mean_gsm8k_arc"],
        "ppl_recovery_pct": rec["wikitext103_ppl"],
        "nonfinite_items": sel["nonfinite_items"],
        "nonfinite_windows": sel["wikitext103_nonfinite_windows"],
        "nonfinite_decay_values": sum(totals.get(p, {}).get("nonfinite", 0) for p in ("prefill", "decode")),
        "per_task_at_least_gate": {k: rec[k] is not None and rec[k] >= GATE_PCT for k in ("gsm8k_acc", "arc_challenge_acc")},
    }
    gate["passed"] = bool(
        rec["mean_gsm8k_arc"] is not None and rec["mean_gsm8k_arc"] >= GATE_PCT
        and rec["wikitext103_ppl"] is not None and rec["wikitext103_ppl"] >= GATE_PCT
        and sel["nonfinite_items"] == 0 and sel["wikitext103_nonfinite_windows"] == 0
        and gate["nonfinite_decay_values"] == 0
    )

    calib = json.loads(calib_report.read_text())
    budgets = {Path(b["path"]).stem.removeprefix("fhe_circuit_config_"): b
               for b in map(json.loads, budget_path.read_text().splitlines())}
    on_file = [json.loads(line) for line in (FINAL / "p3" / "ckks_budget.jsonl").read_text().splitlines()]
    out = {
        "schema_version": 1,
        "generated_by": "competition/fhe_nemotron/results/final/scripts/summarize_p3_selective.py",
        "run": {k: manifest[k] for k in ("model", "revision", "seed", "circuit", "settings", "env", "load_s", "wall_s")},
        "slices_match_trained_s0_p3": slices,
        "reference_arms": "ablation_p3_exact_ops_raw/ (p3_all, exact_mamba_decay, stock; one H100 load, same items)",
        "recovery_definition": "100 * (arm - p3_all) / (stock - p3_all), per metric",
        "paired_test": "per item; two-sided exact sign test on gained vs lost items",
        "metrics": m,
        "arms": rows,
        "gate": gate,
        "decay_telemetry": decay,
        "calibration": {
            "rows": calib["calibration"],
            "stock_ops_diag": calib["base"],
            "variants": {
                name: {k: v.get(k) for k in ("ppl", "nonfinite_positions", "kl_mean", "kl_p99", "kl_nonfinite", "oor",
                                             "calib_s", "spec", "ckks", "error")}
                | {"mamba_decay_sites": {k: x for k, x in (v.get("sites", {}).get("mamba_decay") or {}).items()
                                         if k != "by_layer"}}
                for name, v in calib["variants"].items()
            },
            "p3_on_file_diag_st2": {"ppl": 13.797270449356338, "nonfinite_positions": 0, "kl_mean": 0.05342131108045578},
        },
        "ckks_budget": {"this_run": budgets, "p3_on_file": on_file},
    }
    dest = FINAL / "p3_selective" / "p3_selective_step1.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for a in ("p3_all", "exact_mamba_decay", "p3_selective", "stock"):
        sys.stdout.write(f"{a:18s} {json.dumps({k: round(v, 3) for k, v in m[a].items()})}\n")
    sys.stdout.write(json.dumps({"recovery": rec, "gate": gate}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
