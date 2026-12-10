"""One small JSON of the P3 probe from the runs' reports (stdlib only): per sweep and variant the judged WikiText
perplexity, non-finite positions, chat KL and out-of-range fraction; per attention layer the median and max over heads
of the circuit's total variation to the exact softmax; each circuit's CKKS levels and refreshes; the gate arms.

    python summarize.py --sweep diag=<run dir> --sweep staged15=<run dir> --sweep staged31=<run dir> \\
        --gate <run dir> --ledger <modal_ledger.jsonl> --out p3_probe_summary.json

A run dir holds report.json and ckks_budget.jsonl as the scripts in this folder leave them.
"""

import argparse
import json
import statistics
from pathlib import Path


def _layer_stats(heads: dict) -> dict:
    out = {}
    for name, rec in heads.items():
        tv = rec["tv_circuit"]
        row = {"tv_circuit_median": statistics.median(tv), "tv_circuit_max": max(tv),
               "tv_kernel_max": max(rec["tv_kernel"]), "g_fit_rel_err_max": max(rec["g_fit_rel_err"]),
               "row_max_over_first_key_q99_max": max(q[2] for q in rec["row_max_q01_q50_q99"]),
               "z_q001_min": min(q[0] for q in rec["z_q001_q50_q999"]),
               "z_q999_max": max(q[2] for q in rec["z_q001_q50_q999"])}
        if rec.get("stage_domain_zy_min_max") and rec["stage_domain_zy_min_max"][0]:
            row["stage_domain_zy_min"] = min(s[0] for head in rec["stage_domain_zy_min_max"] for s in head)
            row["stage_domain_zy_max"] = max(s[1] for head in rec["stage_domain_zy_min_max"] for s in head)
        if rec.get("b") and rec["b"][0] is not None:
            row["b_median"] = statistics.median(rec["b"])
        out[name.split(".")[2]] = row
    return out


def _budgets(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        d = json.loads(line)
        name = Path(d["path"]).stem.removeprefix("fhe_circuit_config_")
        out[name] = {"levels": d["levels_of_polynomial_ops_kept"], "refreshes_per_token": d["refreshes_per_token_kept"],
                     "levels_by_block_type": d["levels_by_block_type"],
                     "attention_layer": d["per_layer_example"]["attention"]}
    return out


def sweep(run: Path) -> dict:
    report = json.loads((run / "report.json").read_text())
    out = {"calibration": report["calibration"], "ppl_windows": report["ppl_windows"], "kl_rows": report["kl_rows"],
           "stock_ops": {k: report["base"][k] for k in ("ppl", "nonfinite_positions", "kl_mean")}, "variants": {}}
    budgets = _budgets(run / "ckks_budget.jsonl")
    for name, v in report["variants"].items():
        if "error" in v:
            out["variants"][name] = {"error": v["error"], "spec": v["spec"]}
            continue
        row = {k: v[k] for k in ("ppl", "nonfinite_positions", "kl_mean", "kl_p99", "kl_nonfinite")}
        row["oor"] = v.get("oor", {})
        row["spec"] = {k: val for k, val in v["spec"].items() if k.startswith("attn") or k == "exact"}
        heads = v.get("sites", {}).get("attn", {}).get("heads")
        if heads:
            row["attention_layers"] = _layer_stats(heads)
        if name in budgets:
            row["ckks"] = budgets[name]
        out["variants"][name] = row
    return out


def gate(run: Path) -> dict:
    report = json.loads((run / "report.json").read_text())
    out = {"slices": report["slices"], "arms": {}, "ckks": _budgets(run / "ckks_budget.jsonl")}
    for arm, v in report["arms"].items():
        row = {"wikitext_ppl": v["wikitext_ppl"].get("ppl"),
               "wikitext_nonfinite": v["wikitext_ppl"].get("nonfinite_positions")}
        for task in ("arc", "gsm8k"):
            if task in v:
                row[task] = {k: v[task][k] for k in ("acc", "n") if k in v[task]}
        if "circuit" in v:
            row["circuit_exact_ops"] = v["circuit"]["exact_ops"]
        out["arms"][arm] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", action="append", default=[], help="name=run dir")
    p.add_argument("--gate", type=Path)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = [json.loads(line) for line in args.ledger.read_text().splitlines() if line.strip()]
    runs = [r for r in runs if r["name"].startswith("p3-")]
    summary = {
        "model": "mbdalpha/nemotron-3-nano-4b-fhe@028bf61efe95ac2543b7d01eaa7e7c9d4381da48",
        "sweeps": {name: sweep(Path(path)) for name, path in (s.split("=", 1) for s in args.sweep)},
        "gate": gate(args.gate) if args.gate else None,
        "modal_runs": [{k: r[k] for k in ("name", "requested", "rc", "est_cost_usd")} for r in runs],
        "modal_cost_usd": round(sum(r["est_cost_usd"] for r in runs), 3),
    }
    args.out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
