"""Collect the norm-free runs into results/final/normfree_results.json.

    python summarize.py

Reads results/final/normfree/: compute_probe.json, sweep/ and isolate/report.json (seq_calibrate diag), train/<run>/train_log.jsonl
(+ calibration_sites_*.json and calib/report.json), eval/<run>/<arm dir>/<arm>.json and calib_*/report.json and .responses.jsonl.gz (p3_exact_ops.py), and the
locked checkpoint's P3 and stock arms from ablation_p3_exact_ops_raw/ (same items), and models bootstraps from the
8x H100 receipt.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NORMFREE = HERE.parent
FINAL = NORMFREE.parent
sys.path.insert(0, str(FINAL / "scripts"))
sys.path.insert(0, str(HERE))

from bootstrap_model import model as bootstrap_model  # noqa: E402
from summarize_p3_exact_ops import load_records, paired  # noqa: E402

RECEIPT = FINAL.parents[1] / "results" / "ckks" / "receipt_cheddar_overnight_8xh100_42l_d8.json"
LOCKED_RAW = FINAL / "ablation_p3_exact_ops_raw"
SITES = ("attention", "mlp", "mamba", "group", "final")


def _sweep(report: dict) -> dict:
    out = {"base_stock_ops": report["base"], "variants": {}}
    for name, v in report["variants"].items():
        if "error" in v:
            out["variants"][name] = {"static": v["spec"]["static"], "prefix": v["spec"]["prefix"], "error": v["error"]}
            continue
        spread = {}
        for site in SITES:
            s = v["sites"].get(f"norm_site:{site}")
            if s:
                # variance ratios to the site's median; the token rms ratio is their square root
                spread[site] = {k: s[k] for k in ("p01_over_median", "p99_over_median", "max_over_median")}
                spread[site]["rms_p01_p99_max_over_median"] = [
                    round(math.sqrt(s[k]), 3) for k in ("p01_over_median", "p99_over_median", "max_over_median")]
                spread[site]["worst_layer"] = max(s["by_layer"], key=lambda k: s["by_layer"][k]["max_over_median"])
        out["variants"][name] = {
            "static": v["spec"]["static"], "prefix": v["spec"]["prefix"],
            **{k: v[k] for k in ("ppl", "nonfinite_positions", "kl_mean", "kl_p99", "kl_nonfinite")},
            "ckks": {k: v["ckks"][k] for k in ("total_ckks_levels", "estimated_refreshes_per_token") if k in v["ckks"]},
            "norm_variance_spread": spread,
        }
    return out


def _curve(run: Path) -> dict:
    rows = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines() if line.strip()]
    keys = ("step", "alpha", "lr", "kl", "kl_plain", "rms_loss", "var_loss", "h_p01", "h_p99", "h_max",
            "nonfinite_rows", "grad_norm")
    every = max(1, len(rows) // 40)
    meta = json.loads((run / "pilot_meta.json").read_text())
    calibrations = sorted(p.stem.removeprefix("calibration_sites_") for p in run.glob("calibration_sites_*.json"))
    tail = rows[-20:]

    def mean(key: str) -> float | None:
        vals = [r[key] for r in tail if key in r]
        return round(sum(vals) / len(vals), 5) if vals else None

    return {
        "args": {k: meta["args"][k] for k in ("init", "calibrate", "taper_norms", "homotopy_frac", "rms_weight",
                                               "var_weight", "lr", "anchor_every", "grad_accum", "steps", "skip_rows")},
        "steps_done": len(rows), "calibrations": calibrations,
        "first": {k: rows[0].get(k) for k in keys}, "last20_mean": {k: mean(k) for k in keys[3:] if k != "nonfinite_rows"},
        "nonfinite_rows_total": int(sum(r.get("nonfinite_rows", 0) for r in rows)),
        "curve": [{k: r[k] for k in keys if k in r} for r in rows[::every]],
    }


def _arm(path: Path) -> dict:
    d = json.loads(path.read_text())["tasks"]
    return {"gsm8k": d["gsm8k"]["acc"], "arc_challenge": d["arc_challenge"]["acc"],
            "wikitext_ppl": d["wikitext103"]["ppl"],
            "nonfinite_items": sum(t["nonfinite_items"] for t in d.values()),
            "nonfinite_windows": d["wikitext103"]["ppl_nonfinite_windows"]}


def _judged(eval_dir: Path) -> dict:
    """Each scored arm, with item-paired deltas against the locked checkpoint's P3 and stock arms."""
    refs = {"locked_p3": LOCKED_RAW / "p3_all", "locked_stock": LOCKED_RAW / "stock"}
    arms = dict(refs)
    for sub in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        for arm in ("p3_all", "stock"):
            if (sub / f"{arm}.json").exists():
                arms[f"{sub.name}:{arm}"] = sub / arm
    out = {}
    ref_records = {name: load_records(Path(f"{p}.responses.jsonl.gz")) for name, p in refs.items()}
    for name, stem in arms.items():
        rec = load_records(next(Path(f"{stem}{ext}") for ext in (".responses.jsonl.gz", ".responses.jsonl")
                                if Path(f"{stem}{ext}").exists()))
        out[name] = {**_arm(Path(f"{stem}.json")),
                     "vs": {ref: {task: paired(rec, ref_records[ref], task) for task in ("gsm8k", "arc_challenge")}
                            for ref in refs if ref != name}}
    return out


def main() -> None:
    result = {"compute_probe": json.loads((NORMFREE / "compute_probe.json").read_text()),
              "bootstrap_model": bootstrap_model(json.loads(RECEIPT.read_text()))}
    # sweep: P3 with one static family; isolate: the same families with every other op exact, and in P1
    result["zero_shot"] = {name: _sweep(json.loads((NORMFREE / name / "report.json").read_text()))
                           for name in ("sweep", "isolate") if (NORMFREE / name / "report.json").exists()}
    # each trained candidate (and 028bf61e) calibrated under P3 with its static sites, scored on the diag windows
    result["candidate_calibrations"] = {
        str(path.parent.relative_to(NORMFREE)): _sweep(json.loads(path.read_text()))
        for path in sorted([*NORMFREE.glob("train/*/calib/report.json"), *NORMFREE.glob("eval/*/calib_*/report.json")])}
    train = NORMFREE / "train"
    if train.exists():
        result["training"] = {run.name: _curve(run) for run in sorted(train.iterdir()) if run.is_dir()}
    evals = NORMFREE / "eval"
    if evals.exists():
        result["judged"] = {run.name: _judged(run) for run in sorted(evals.iterdir()) if run.is_dir()}
    ledger = [json.loads(line) for line in (FINAL.parent / "gate" / "modal_ledger.jsonl").read_text().splitlines()
              if "ws2-normfree/" in line]
    result["modal_spend"] = {"usd": round(sum(r["est_cost_usd"] for r in ledger), 2), "jobs": len(ledger),
                             "by_job": {r["name"]: r["est_cost_usd"] for r in ledger}}
    # The judgment NORMFREE_CODESIGN.md argues from the numbers above.
    result["verdict"] = {
        "static_pre_norms": "NO-GO: zero-shot every family breaks 028bf61e, and 300 TaperNorm steps on the MLP "
                            "pre-norms leave 30% of circuit rows non-finite",
        "static_group_norms": "candidate: run A (/mnt/fhe/runs/ws2-normfree/train-group/checkpoint) under "
                              "normfree/eval/group_ks0/calib_candidate/fhe_circuit_config_static.json "
                              "(static:group,keep_soft:0), 0/64 non-finite, -3.0 GSM8K / -3.6 ARC-C vs 028bf61e P3",
        "bootstraps": {"receipt": 170, "candidate_modeled": 130, "eliminated": 40},
        "cheddar": "GO for a one-layer check of the level schedule and state-refresh cadence; NO-GO for an 8x receipt "
                   "or for replacing 028bf61e",
    }
    out = FINAL / "normfree_results.json"
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()
