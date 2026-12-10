"""One small JSON of the low-degree activation probe from its runs (stdlib only): per sweep and variant the judged
WikiText perplexity, non-finite positions, chat KL, CKKS levels/refreshes and the degree of every activation site; the
activation probe per site; the equalization; the training log at a few steps; the gate arms; the H100 schedule
analysis; and the Modal runs.

    python summarize.py --sweep zeroshot=<dir> --sweep eq=<dir> [--sweep post=<dir>] --probe <act_probe.json> \\
        --equalization <equalization.json> [--train name=<dir>] [--gate name=<gate.json>] --schedule <schedule.json> \\
        --ledger <modal_ledger.jsonl> --out lowdeg_summary.json
"""

import argparse
import json
from pathlib import Path


def _budgets(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            out[Path(d["path"]).stem.removeprefix("fhe_circuit_config_")] = {
                "levels": d["levels_of_polynomial_ops_kept"], "refreshes_per_token": d["refreshes_per_token_kept"]}
    return out


def _degrees(sites: dict) -> dict:
    """Per family, the degree of each site (layer.module), from the calibration record."""
    return {fam: {name: rec["deg"] for name, rec in v.get("by_layer", {}).items()}
            for fam, v in sites.items() if "by_layer" in v}


def sweep(run: Path) -> dict:
    report = json.loads((run / "report.json").read_text())
    budgets = _budgets(run / "ckks_budget.jsonl")
    out = {"model": report["model"], "calibration": report["calibration"], "ppl_windows": report["ppl_windows"],
           "stock_ops": {k: report["base"][k] for k in ("ppl", "nonfinite_positions", "kl_mean")}, "variants": {}}
    for name, v in report["variants"].items():
        if "error" in v:
            out["variants"][name] = {"error": v["error"]}
            continue
        row = {k: v[k] for k in ("ppl", "nonfinite_positions", "kl_mean", "kl_p99")}
        row["absmax"] = {k: x for k, x in v.get("oor", {}).items() if k.startswith("absmax_")}
        row["degrees"] = _degrees(v.get("sites", {}))
        row["ckks"] = budgets.get(name)
        out["variants"][name] = row
    return out


def probe(path: Path) -> dict:
    data = json.loads(path.read_text())
    keep = ("d15_m0.25", "d31_m0.25", "d31_m1", "d63_m0.25", "d127_m0.25", "d127_m3")
    sites = {}
    for name, rec in data["sites"].items():
        row = {"abs_max": rec["abs_max"], "rms": rec["rms"], "crest": rec["crest"],
               "abs_q99_q999_q9999": rec["abs_q99_q999_q9999"], "channel_max_q50_q90_q99": rec["channel_max_q50_q90_q99"],
               "channels_over_16": rec["channels_over"]["16.0"], "tokens_over_16": rec["tokens_over"]["16.0"],
               "rel_err": {k: rec["rel_err"][k] for k in keep}}
        if "equalized" in rec:
            eq = rec["equalized"]
            row["equalized"] = {"crest": eq["crest"], "rel_err": {k: eq["rel_err"][k] for k in keep}}
        sites[name] = row
    return {"spec": data["spec"], "tokens": data["tokens"], "sites": sites}


def train(run: Path) -> dict:
    meta = json.loads((run / "pilot_meta.json").read_text())
    log = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines() if line.strip()]
    keys = ("step", "lr", "grad_norm", "kl", "kl_plain", "range_loss", "var_loss", "absmax_mamba_silu", "absmax_mlp",
            "oor_mamba_silu", "oor_mlp", "nonfinite_rows", "elapsed_s")
    picks = sorted({0, 5, 10, 25, 50, 100, 150, 200, 250, 300, 350, len(log) - 1} & set(range(len(log))))

    def window(lo: int, hi: int) -> dict:
        rows = log[lo:hi]
        return {k: sum(r[k] for r in rows if k in r) / max(1, sum(1 for r in rows if k in r))
                for k in ("kl", "kl_plain", "range_loss", "absmax_mamba_silu", "absmax_mlp")}

    return {"args": {k: meta["args"][k] for k in ("init", "calibrate", "steps", "lr", "anchor_every", "range_weight",
                                                  "homotopy_frac", "recalibrate_at", "skip_rows", "grad_accum")},
            "steps_done": len(log), "row_tokens": meta["row_tokens"],
            "log": [{k: log[i][k] for k in keys if k in log[i]} for i in picks],
            "first_25_steps_mean": window(0, 25), "last_25_steps_mean": window(max(0, len(log) - 25), len(log)),
            "silu_sites_over_12": silu_shrink(run),
            "ckks": json.loads((run / "ckks_budget.json").read_text()) if (run / "ckks_budget.json").exists() else None}


def silu_shrink(run: Path) -> dict:
    """Each SiLU site whose largest calibration input exceeded 12 at the start: that input and its degree at the start
    and at the run's last recalibration (calibration_sites_<tag>.json)."""
    def order(p: Path) -> int:  # init, then stepN / autoN by the step they ran at
        tag = p.stem.rsplit("_", 1)[-1]
        return -1 if tag == "init" else int("".join(c for c in tag if c.isdigit()) or 0)

    files = sorted(run.glob("calibration_sites_*.json"), key=order)
    if len(files) < 2:
        return {}
    first, last = (json.loads(f.read_text())["sites"] for f in (files[0], files[-1]))
    return {name.removeprefix("model.layers.").removeprefix("backbone.layers."):
            {"abs_max": [rec["abs_max"], last[name]["abs_max"]], "deg": [rec["deg"], last[name]["deg"]],
             "tags": [files[0].stem.rsplit("_", 1)[-1], files[-1].stem.rsplit("_", 1)[-1]]}
            for name, rec in first.items() if rec["family"] == "mamba_silu" and rec["abs_max"] > 12}


def gate(path: Path) -> dict:
    """A gate_eval report; the CKKS budgets are the ckks_budget.jsonl next to it."""
    report = json.loads(path.read_text())
    out = {"slices": report["slices"], "arms": {}, "ckks": _budgets(path.parent / "ckks_budget.jsonl")}
    for arm, v in report["arms"].items():
        row = {"wikitext_ppl": v["wikitext_ppl"].get("ppl"), "wikitext_nonfinite": v["wikitext_ppl"].get("nonfinite_positions")}
        for task in ("arc", "gsm8k"):
            if task in v:
                row[task] = {k: v[task][k] for k in ("acc", "n") if k in v[task]}
        out["arms"][arm] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", action="append", default=[], help="name=run dir")
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--equalization", type=Path, required=True)
    p.add_argument("--train", action="append", default=[], help="name=run dir")
    p.add_argument("--gate", action="append", default=[], help="name=gate_eval report json")
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = [json.loads(line) for line in args.ledger.read_text().splitlines() if line.strip()]
    runs = [r for r in runs if r["name"].startswith("lowdeg-act/")]
    schedule = json.loads(args.schedule.read_text())
    summary = {
        "model": "mbdalpha/nemotron-3-nano-4b-fhe@028bf61efe95ac2543b7d01eaa7e7c9d4381da48",
        "sweeps": {name: sweep(Path(path)) for name, path in (s.split("=", 1) for s in args.sweep)},
        "act_probe": probe(args.probe),
        "equalization": json.loads(args.equalization.read_text()),
        "train": {name: train(Path(path)) for name, path in (s.split("=", 1) for s in args.train)},
        "gate": {name: gate(Path(path)) for name, path in (s.split("=", 1) for s in args.gate)},
        "h100_schedule": {k: schedule[k] for k in ("activation_refresh", "cross_block", "timing", "projection")}
                         | {"bootstraps_per_token": {a: r["bootstraps_per_token"] for a, r in schedule["real_42_layer"].items()}},
        "modal_runs": [{k: r[k] for k in ("name", "requested", "rc", "est_cost_usd")} for r in runs],
        "modal_cost_usd": round(sum(r["est_cost_usd"] for r in runs), 3),
    }
    args.out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
