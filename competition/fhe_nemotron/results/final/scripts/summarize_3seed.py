"""The final 3-seed tables: every arm's per-seed scores, mean and sample std (ddof 1), CKKS levels, and paired item-level
deltas (gained/lost items pooled over seeds, two-sided sign test) against base stock ops and against base under the
same circuit. Writes eval_3seed_summary.json and pareto_frontier.json (build_dashboard.py's point shape) next to
results/final/eval, and prints the Markdown tables.

    python summarize_3seed.py [results/final]
"""

import gzip
import json
import math
import statistics
import sys
from pathlib import Path

FINAL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
FULL = FINAL.parent / "full"
EVAL = FINAL / "eval"
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
BASE_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
TRAINED_MODEL = "mbdalpha/nemotron-3-nano-4b-fhe"
TRAINED_REVISION = "028bf61efe95ac2543b7d01eaa7e7c9d4381da48"
METRICS = (("gsm8k_acc", "GSM8K", "gsm8k"), ("arc_challenge_acc", "ARC-C", "arc_challenge"),
           ("ifeval_strict_acc", "IFEval", "ifeval"), ("fresh_prereg_acc", "fresh_eval_v1", "fresh_eval_v1"),
           ("composite_fhe_accuracy", "Composite", None), ("wikitext103_ppl", "WikiText ppl", None))
CIRCUIT_FILES = {"p1": "p1", "p15": "p15r127", "p2": "p2s127", "p2n0": "p2n0", "p1self": "p1self", "p2self": "p2self",
                 "p3": "p3-fhe-circuit-config"}

# arm -> (label, model, {seed: (report path, "plaintext" | "fhe")}, circuit key or None)
def _arms() -> dict:
    base = lambda s, c: EVAL / f"base_s{s}_{c}.json"  # noqa: E731
    trained = lambda s, c: (FULL / "eval" / f"eval_{c}.json") if s == 0 else EVAL / f"trained_s{s}_{c}.json"  # noqa: E731
    return {
        "base_stock": ("Base, stock ops", BASE_MODEL, {s: (base(s, "p1"), "plaintext") for s in (0, 1, 2)}, None),
        "base_p1": ("Base, P1 circuit", BASE_MODEL, {s: (base(s, "p1"), "fhe") for s in (0, 1, 2)}, "p1"),
        "base_p2": ("Base, P2 circuit", BASE_MODEL, {s: (base(s, "p2"), "fhe") for s in (0, 1, 2)}, "p2"),
        "trained_stock": ("Trained, stock ops (Halo check #4)", TRAINED_MODEL,
                          {s: (trained(s, "p1"), "plaintext") for s in (0, 1, 2)}, None),
        "trained_p1": ("Trained, P1 circuit", TRAINED_MODEL, {s: (trained(s, "p1"), "fhe") for s in (0, 1, 2)}, "p1"),
        "trained_p15": ("Trained, P1.5 circuit", TRAINED_MODEL, {0: (EVAL / "trained_s0_p15.json", "fhe")}, "p15"),
        "trained_p2": ("Trained, P2 circuit", TRAINED_MODEL, {s: (trained(s, "p2"), "fhe") for s in (0, 1, 2)}, "p2"),
        "trained_p2n0": ("Trained, P2 without Newton steps", TRAINED_MODEL,
                         {s: (trained(s, "p2n0"), "fhe") for s in (0, 1, 2)}, "p2n0"),
        "trained_p3": ("Trained, P3 circuit (all 42 layers polynomial)", TRAINED_MODEL,
                       {s: (EVAL / f"trained_s{s}_p3.json", "fhe") for s in (0, 1, 2)}, "p3"),
        "base_p3": ("Base, P3 circuit", BASE_MODEL, {0: (EVAL / "base_s0_p3.json", "fhe")}, "p3"),
        "base_p1_selfcal": ("Base, P1 recipe calibrated on base", BASE_MODEL,
                            {0: (EVAL / "base_s0_p1self.json", "fhe")}, "p1self"),
        "base_p2_selfcal": ("Base, P2 recipe calibrated on base", BASE_MODEL,
                            {0: (EVAL / "base_s0_p2self.json", "fhe")}, "p2self"),
    }


# (arm, reference arm): paired item-level comparisons on the same seeds' items.
PAIRS = (("trained_stock", "base_stock"), ("trained_p1", "base_stock"), ("trained_p2", "base_stock"),
         ("trained_p2n0", "base_stock"), ("trained_p1", "base_p1"), ("trained_p2", "base_p2"),
         ("base_p1", "base_stock"), ("base_p2", "base_stock"), ("trained_p1", "trained_stock"),
         ("trained_p2", "trained_stock"), ("trained_p15", "base_stock"), ("trained_p1", "base_p1_selfcal"),
         ("trained_p2", "base_p2_selfcal"), ("base_p1_selfcal", "base_stock"), ("base_p2_selfcal", "base_stock"),
         ("trained_p3", "base_stock"), ("trained_p3", "trained_stock"), ("trained_p3", "trained_p2"),
         ("trained_p3", "base_p3"), ("base_p3", "base_stock"))


def sign_test_p(gained: int, lost: int) -> float | None:
    n = gained + lost
    if n == 0:
        return None
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def load_side(path: Path, mode: str) -> dict | None:
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    metrics = report["plaintext_check"] if mode == "plaintext" else report["metrics"]
    if not metrics:
        return None
    tasks = (report.get("tasks") or {}).get(mode) or {}
    items = {}
    responses = path.with_suffix(".responses.jsonl")
    packed = path.with_suffix(".responses.jsonl.gz")
    text = responses.read_text() if responses.exists() else gzip.decompress(packed.read_bytes()).decode() \
        if packed.exists() else ""
    if text:
        for line in text.splitlines():
            r = json.loads(line)
            if r["mode"] == mode:
                items[(r["task"], r["id"])] = bool(r["passed"])
    return {
        "path": str(path.relative_to(FINAL.parents[3])),
        "revision": report.get("revision"),
        "metrics": metrics,
        "nonfinite_items": sum(int(t.get("nonfinite_items", 0)) for t in tasks.values() if isinstance(t, dict)),
        "nonfinite_ppl_windows": int((tasks.get("wikitext103") or {}).get("ppl_nonfinite_windows", 0)),
        "suite": {k: v.get("indices") for k, v in (report.get("suite") or {}).items() if isinstance(v, dict)},
        "circuit_sha256": (report.get("circuit") or {}).get("file_sha256") if mode == "fhe" else None,
        "items": items,
    }


def budgets() -> dict:
    out = {}
    lines = (FULL / "recal" / "ckks_budget.jsonl").read_text().splitlines()
    lines += (FINAL / "selfcal" / "ckks_budget.jsonl").read_text().splitlines()
    lines += (FINAL / "p3" / "ckks_budget.jsonl").read_text().splitlines()
    for line in lines:
        b = json.loads(line)
        out[Path(b["path"]).stem.removeprefix("fhe_circuit_config_")] = b
    return out


def stats(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else None)


def main() -> None:
    ckks = budgets()
    arms, sides = {}, {}
    for key, (label, model, seeds, circuit) in _arms().items():
        loaded = {s: load_side(p, m) for s, (p, m) in seeds.items()}
        loaded = {s: v for s, v in loaded.items() if v is not None}
        if not loaded:
            continue
        sides[key] = loaded
        per_seed = {m: {str(s): v["metrics"].get(m) for s, v in loaded.items()} for m, _, _ in METRICS}
        mean, std = {}, {}
        for m, _, _ in METRICS:
            vals = [v for v in per_seed[m].values() if v is not None]
            mean[m], std[m] = stats(vals)
        b = ckks.get(CIRCUIT_FILES.get(circuit or "", ""), {}) if circuit else {}
        arms[key] = {
            "label": label,
            "model": model,
            "revisions": sorted({v["revision"] or "volume checkpoint" for v in loaded.values()}),
            "circuit": circuit,
            "circuit_sha256": sorted({v["circuit_sha256"] for v in loaded.values() if v["circuit_sha256"]}),
            "seeds": sorted(loaded),
            "per_seed": per_seed,
            "mean": mean,
            "std": std,
            "nonfinite_items": {str(s): v["nonfinite_items"] for s, v in loaded.items()},
            "nonfinite_ppl_windows": {str(s): v["nonfinite_ppl_windows"] for s, v in loaded.items()},
            "ckks_levels": b.get("levels_of_polynomial_ops_kept"),
            "refreshes_per_token": b.get("refreshes_per_token_kept"),
            "ckks_levels_full_circuit": b.get("full_circuit_levels"),
            "sources": {str(s): v["path"] for s, v in loaded.items()},
        }

    paired = {}
    for arm, ref in PAIRS:
        if arm not in sides or ref not in sides:
            continue
        seeds = sorted(set(sides[arm]) & set(sides[ref]))
        same = all(sides[arm][s]["suite"] == sides[ref][s]["suite"] for s in seeds)
        result = {}
        for m, _, task in METRICS:
            deltas = {}
            for s in seeds:
                a, r = sides[arm][s]["metrics"].get(m), sides[ref][s]["metrics"].get(m)
                if a is not None and r is not None:
                    deltas[str(s)] = a - r
            entry = {"per_seed_delta": deltas}
            entry["mean_delta"], entry["std_delta"] = stats(list(deltas.values()))
            if task is not None:
                # An item drawn by several seeds (all of fresh_eval_v1, overlaps elsewhere) counts once: greedy
                # decoding of the same prompt is the same trial.
                pairs = {}
                for s in seeds:
                    ia, ir = sides[arm][s]["items"], sides[ref][s]["items"]
                    for k in ia.keys() & ir.keys():
                        if k[0] == task:
                            pairs.setdefault(k, (ia[k], ir[k]))
                gained = sum(a and not r for a, r in pairs.values())
                lost = sum(r and not a for a, r in pairs.values())
                entry.update(unique_items=len(pairs), gained=gained, lost=lost, sign_test_p=sign_test_p(gained, lost))
            result[m] = entry
        paired[f"{arm}_vs_{ref}"] = {"seeds": seeds, "same_items": same, "metrics": result}

    check4 = {}
    pair = paired.get("trained_stock_vs_base_stock", {}).get("metrics", {})
    for m, _, _ in METRICS:
        e = pair.get(m)
        if e is None or e["mean_delta"] is None or m == "composite_fhe_accuracy":
            continue
        if m == "wikitext103_ppl":
            base_ppl = arms["base_stock"]["mean"][m]
            rel = 100 * e["mean_delta"] / base_ppl
            check4[m] = {"mean_delta": e["mean_delta"], "relative_pct": rel, "passes_3pt": None}
        else:
            check4[m] = {"mean_delta": e["mean_delta"], "std_delta": e["std_delta"],
                         "passes_3pt": e["mean_delta"] >= -3.0,
                         "per_seed_passes": {s: d >= -3.0 for s, d in e["per_seed_delta"].items()},
                         "gained": e.get("gained"), "lost": e.get("lost"), "sign_test_p": e.get("sign_test_p")}

    # Seed 0 of the trained arms comes from the training volume's checkpoint; trained_s0_p15 reran its stock ops from
    # the private Hub revision, so matching items show the scored weights are the uploaded ones.
    hub = load_side(EVAL / "trained_s0_p15.json", "plaintext")
    vol = sides.get("trained_stock", {}).get(0)
    hub_check = None
    if hub and vol:
        shared = hub["items"].keys() & vol["items"].keys()
        hub_check = {"hub_report": hub["path"], "volume_report": vol["path"],
                     "metrics_equal": hub["metrics"] == vol["metrics"], "items_compared": len(shared),
                     "items_same_pass": sum(hub["items"][k] == vol["items"][k] for k in shared)}

    summary = {
        "schema_version": 1,
        "generated_by": "competition/fhe_nemotron/results/final/scripts/summarize_3seed.py",
        "base_model": {"id": BASE_MODEL, "revision": BASE_REVISION},
        "trained_model": {"id": TRAINED_MODEL, "revision": TRAINED_REVISION},
        "seeds": [0, 1, 2],
        "std_definition": "sample standard deviation (ddof 1) over seeds; each seed draws a different GSM8K/ARC/IFEval "
                          "slice and WikiText windows; fresh_eval_v1 is a fixed pre-registered set, so its std is 0",
        "paired_test": "items pooled over seeds, each unique (task, id) once; two-sided exact sign test on "
                       "gained vs lost items",
        "decoding": "greedy, reasoning off, alpha 1, no clamps, FHE_FUSED_CHEBYSHEV=1; attention exact in every "
                    "circuit but P3, whose four attention softmaxes are polynomial",
        "ckks_levels_definition": "levels_of_polynomial_ops_kept / refreshes_per_token_kept from "
                                  "results/full/recal/ckks_budget.jsonl, results/final/selfcal/ckks_budget.jsonl and "
                                  "results/final/p3/ckks_budget.jsonl "
                                  "(exact ops not counted)",
        "arms": arms,
        "paired": paired,
        "halo_check_4": check4,
        "seed0_hub_reproduction": hub_check,
    }
    (FINAL / "eval_3seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    points = []
    for key, a in arms.items():
        if a["circuit"] is None:
            continue
        points.append({"series": "ours_fhe" if key.startswith("trained") else "base_fhe", "preset": a["circuit"],
                       "label": a["label"], "seeds": a["seeds"], "total_ckks_levels": a["ckks_levels"],
                       "refreshes_per_token": a["refreshes_per_token"], "metrics": a["mean"], "stds": a["std"]})
    pareto = {"schema_version": 1, "base_model": BASE_MODEL, "ours_model": f"{TRAINED_MODEL}@{TRAINED_REVISION}",
              "seeds": [0, 1, 2], "headline_metric": "composite_fhe_accuracy",
              "plaintext_base": arms.get("base_stock", {}).get("mean"),
              "plaintext_ours": arms.get("trained_stock", {}).get("mean"), "points": points}
    (FINAL / "pareto_frontier.json").write_text(json.dumps(pareto, indent=2) + "\n")

    print_tables(arms, paired)


def cell(a: dict, m: str) -> str:
    mean, std = a["mean"][m], a["std"][m]
    d = 2 if m == "wikitext103_ppl" else 1
    if m == "wikitext103_ppl" and any(v is None for v in a["per_seed"][m].values()):
        windows = "/".join(str(a["nonfinite_ppl_windows"][s]) for s in a["per_seed"][m])
        return f"inf ({windows} of 64 windows non-finite)"
    if mean is None:
        return "n/a"
    return f"{mean:.{d}f} ± {std:.{d}f}" if std is not None else f"{mean:.{d}f}"


def print_tables(arms: dict, paired: dict) -> None:
    head = "| Model / mode | Seeds | " + " | ".join(lab for _, lab, _ in METRICS) + " | CKKS levels | Refreshes/token |"
    print(head)
    print("| :-- | :-: |" + " --: |" * (len(METRICS) + 2))
    for a in arms.values():
        nf = sum(a["nonfinite_items"].values())
        label = a["label"] + (f" ({nf} non-finite items)" if nf else "")
        print(f"| {label} | {','.join(map(str, a['seeds']))} | " + " | ".join(cell(a, m) for m, _, _ in METRICS)
              + f" | {a['ckks_levels'] or '-'} | {a['refreshes_per_token'] or '-'} |")
    print("\n| Comparison | " + " | ".join(lab for _, lab, _ in METRICS) + " |")
    print("| :-- |" + " --: |" * len(METRICS))
    for name, p in paired.items():
        cells = []
        for m, _, _ in METRICS:
            e = p["metrics"].get(m)
            if e is None or e["mean_delta"] is None:
                cells.append("n/a")
                continue
            d = 2 if m == "wikitext103_ppl" else 1
            s = f"{e['mean_delta']:+.{d}f}" + (f" ± {e['std_delta']:.{d}f}" if e["std_delta"] is not None else "")
            if "gained" in e:
                pv = e["sign_test_p"]
                s += f" ({e['gained']}/{e['lost']}, p={pv:.2g})" if pv is not None else f" ({e['gained']}/{e['lost']})"
            cells.append(s)
        print(f"| {name} (seeds {','.join(map(str, p['seeds']))}) | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
