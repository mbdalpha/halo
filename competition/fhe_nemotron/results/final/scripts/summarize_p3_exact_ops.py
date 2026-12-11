"""Paired summary of p3_exact_ops.py: per arm, GSM8K / ARC-C / WikiText-103 and the share of the P3 -> stock gap it
recovers, with item-paired deltas against p3_all (two-sided exact sign test on gained vs lost items).

    python summarize_p3_exact_ops.py <run dir with manifest.json and <arm>.responses.jsonl>

Checks that the run's item slices equal those of eval/trained_s0_p3.json, and how far its p3_all and stock arms
reproduce trained_s0_p3.json (fhe) and trained_s0_p15.json (plaintext), item by item. Writes
results/final/ablation_p3_exact_ops.json.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]
EVAL = FINAL / "eval"
TASKS = ("gsm8k", "arc_challenge")
ACC_KEYS = {"gsm8k": "gsm8k_acc", "arc_challenge": "arc_challenge_acc"}


def sign_test_p(gained: int, lost: int) -> float | None:
    n = gained + lost
    if n == 0:
        return None
    k = min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def load_records(path: Path, mode: str | None = None) -> dict[tuple[str, str], dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {(r["task"], r["id"]): r for r in rows if r["task"] in TASKS and (mode is None or r.get("mode") == mode)}


def paired(arm: dict, ref: dict, task: str) -> dict:
    ids = sorted(k for k in ref if k[0] == task)
    if sorted(k for k in arm if k[0] == task) != ids:
        raise ValueError(f"{task}: arm and reference score different items")
    gained = sum(arm[k]["passed"] and not ref[k]["passed"] for k in ids)
    lost = sum(ref[k]["passed"] and not arm[k]["passed"] for k in ids)
    same_output = sum(
        arm[k].get("response", arm[k].get("predicted")) == ref[k].get("response", ref[k].get("predicted")) for k in ids
    )
    return {
        "n": len(ids),
        "delta_pp": 100.0 * (gained - lost) / len(ids),
        "gained": gained,
        "lost": lost,
        "sign_test_p": sign_test_p(gained, lost),
        "identical_outputs": same_output,
    }


def stock_agreement(arm: dict, p3: dict, stock: dict, task: str) -> dict:
    """How closely the arm's pass/fail pattern follows stock ops, item by item, against p3_all's."""
    ids = [k for k in p3 if k[0] == task]
    stock_gains = {k for k in ids if stock[k]["passed"] and not p3[k]["passed"]}
    stock_losses = {k for k in ids if p3[k]["passed"] and not stock[k]["passed"]}
    return {
        "items_matching_stock": sum(arm[k]["passed"] == stock[k]["passed"] for k in ids),
        "p3_all_items_matching_stock": sum(p3[k]["passed"] == stock[k]["passed"] for k in ids),
        "stock_gains_recovered": f"{sum(arm[k]['passed'] for k in stock_gains)}/{len(stock_gains)}",
        "stock_losses_reproduced": f"{sum(not arm[k]['passed'] for k in stock_losses)}/{len(stock_losses)}",
    }


def recovery(value: float, p3: float, stock: float) -> float | None:
    gap = stock - p3
    return None if abs(gap) < 1e-12 else 100.0 * (value - p3) / gap


def main(run_dir: Path) -> int:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    reference = json.loads((EVAL / "trained_s0_p3.json").read_text())
    slices = {t: manifest["suite"][t] == reference["suite"][t] for t in (*TASKS, "wikitext103")}
    if not all(slices.values()):
        raise SystemExit(f"item slices differ from trained_s0_p3.json: {slices}")

    arms = {a: json.loads((run_dir / f"{a}.json").read_text()) for a in manifest["arms"]}
    records = {a: load_records(run_dir / f"{a}.responses.jsonl.gz") for a in arms}
    if "p3_all" not in arms:
        raise SystemExit("need the p3_all arm in this run")
    ref_stock = load_records(EVAL / "trained_s0_p15.responses.jsonl.gz", "plaintext")
    stock_on_file = json.loads((EVAL / "trained_s0_p15.json").read_text())
    stock_source = "this run"
    if "stock" not in arms:
        # Same model, revision, seed and slices (checked above against trained_s0_p3.json, whose suite equals p15's).
        if stock_on_file["suite"] != reference["suite"]:
            raise SystemExit("trained_s0_p15.json scores other items than trained_s0_p3.json")
        arms["stock"] = {"exact_ops": None, "wall_s": None, "tasks": stock_on_file["tasks"]["plaintext"]}
        records["stock"] = ref_stock
        stock_source = "eval/trained_s0_p15.json plaintext (stock arm skipped by the run's budget guard)"

    def metrics(a: str) -> dict:
        t = arms[a]["tasks"]
        acc = {ACC_KEYS[k]: t[k]["acc"] for k in TASKS}
        return {
            **acc,
            "mean_gsm8k_arc": sum(acc.values()) / len(acc),
            "wikitext103_ppl": t["wikitext103"]["ppl"],
            "wikitext103_nonfinite_windows": t["wikitext103"]["ppl_nonfinite_windows"],
            "nonfinite_items": sum(t[k]["nonfinite_items"] for k in TASKS),
        }

    p3, stock = metrics("p3_all"), metrics("stock")
    rows = {}
    for a in arms:
        m = metrics(a)
        rows[a] = {
            "exact_ops": arms[a]["exact_ops"],
            "wall_s": arms[a]["wall_s"],
            **m,
            "paired_vs_p3_all": {t: paired(records[a], records["p3_all"], t) for t in TASKS},
            "stock_agreement": {t: stock_agreement(records[a], records["p3_all"], records["stock"], t) for t in TASKS},
            "recovery_pct_of_p3_to_stock_gap": {
                "gsm8k": recovery(m["gsm8k_acc"], p3["gsm8k_acc"], stock["gsm8k_acc"]),
                "arc_challenge": recovery(m["arc_challenge_acc"], p3["arc_challenge_acc"], stock["arc_challenge_acc"]),
                "mean_gsm8k_arc": recovery(m["mean_gsm8k_arc"], p3["mean_gsm8k_arc"], stock["mean_gsm8k_arc"]),
                "wikitext103_ppl": recovery(m["wikitext103_ppl"], p3["wikitext103_ppl"], stock["wikitext103_ppl"]),
            },
        }

    ref_p3 = load_records(EVAL / "trained_s0_p3.responses.jsonl.gz", "fhe")
    reproduction = {
        "p3_all_vs_trained_s0_p3": {
            "metrics_on_file": {
                k: reference["metrics"][k] for k in ("gsm8k_acc", "arc_challenge_acc", "wikitext103_ppl")
            },
            **{t: paired(records["p3_all"], ref_p3, t) for t in TASKS},
        },
        "stock_vs_trained_s0_p15_plaintext": {
            "metrics_on_file": {
                k: stock_on_file["plaintext_check"][k] for k in ("gsm8k_acc", "arc_challenge_acc", "wikitext103_ppl")
            },
            **{t: paired(records["stock"], ref_stock, t) for t in TASKS},
        },
    }
    out = {
        "schema_version": 1,
        "generated_by": "competition/fhe_nemotron/results/final/scripts/summarize_p3_exact_ops.py",
        "run": {
            k: manifest[k] for k in ("model", "revision", "seed", "circuit", "settings", "env", "load_s", "skipped")
        }
        | {"wall_s": manifest.get("wall_s")},
        "slices_match_trained_s0_p3": slices,
        "stock_source": stock_source,
        "suite": {
            t: {k: v for k, v in p.items() if k not in ("indices", "window_indices")}
            for t, p in manifest["suite"].items()
        },
        "recovery_definition": "100 * (arm - p3_all) / (stock - p3_all), per metric, same seed-0 items and one model load",
        "paired_test": "per item vs p3_all; two-sided exact sign test on gained vs lost items",
        "arms": rows,
        "reproduction": reproduction,
    }
    (FINAL / "ablation_p3_exact_ops.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for a, r in rows.items():
        pv = r["paired_vs_p3_all"]
        rec = r["recovery_pct_of_p3_to_stock_gap"]
        sys.stdout.write(
            f"{a:18s} gsm8k {r['gsm8k_acc']:5.1f} ({pv['gsm8k']['delta_pp']:+5.1f} +{pv['gsm8k']['gained']}/-{pv['gsm8k']['lost']}"
            f" p={pv['gsm8k']['sign_test_p']}) arc {r['arc_challenge_acc']:5.1f} ({pv['arc_challenge']['delta_pp']:+5.1f}"
            f" +{pv['arc_challenge']['gained']}/-{pv['arc_challenge']['lost']} p={pv['arc_challenge']['sign_test_p']})"
            f" ppl {r['wikitext103_ppl']:.3f} nf {r['wikitext103_nonfinite_windows']}"
            f" rec {json.dumps({k: None if v is None else round(v, 1) for k, v in rec.items()})}\n"
        )
    sys.stdout.write(json.dumps(reproduction, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
