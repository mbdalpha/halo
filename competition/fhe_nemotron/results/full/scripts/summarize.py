"""The full run's tables, from its reports under results/full: seed-0 benchmarks (base and trained model with stock ops,
the trained model under each evaluated circuit), the recalibration sweep, and each circuit's CKKS levels.

    python summarize.py [results/full]
"""

import json
import sys
from pathlib import Path

FULL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
BASE = FULL.parent / "eval" / "base_seed0_both_medium.json"
METRICS = (("gsm8k_acc", "GSM8K"), ("arc_challenge_acc", "ARC-C"), ("ifeval_strict_acc", "IFEval"),
           ("fresh_prereg_acc", "fresh_eval_v1"), ("wikitext103_ppl", "WikiText ppl"))


def fmt(v, digits: int = 1) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def bench_row(name: str, m: dict, base: dict | None = None) -> str:
    cells = []
    for key, _ in METRICS:
        v = m.get(key)
        cell = fmt(v, 2 if key == "wikitext103_ppl" else 1)
        if base is not None and v is not None and base.get(key) is not None and key != "wikitext103_ppl":
            cell += f" ({v - base[key]:+.1f})"
        cells.append(cell)
    return f"| {name} | " + " | ".join(cells) + " |"


def nonfinite(report: dict) -> int:
    tasks = (report.get("tasks") or {}).get("fhe") or {}
    return sum(int(t.get("nonfinite_items", 0)) for t in tasks.values() if isinstance(t, dict))


def main() -> None:
    base = json.loads(BASE.read_text())["plaintext_check"]
    out = ["| Model / mode | " + " | ".join(label for _, label in METRICS) + " |",
           "| :-- |" + " --: |" * len(METRICS),
           bench_row("Base, stock ops", base)]
    for path in sorted((FULL / "eval").glob("eval_*.json")):
        r = json.loads(path.read_text())
        name = f"{Path(r['model']).parent.name}, `{path.stem}`"
        if r.get("plaintext_check"):
            out.append(bench_row(f"{name}, stock ops", r["plaintext_check"], base))
        if r.get("metrics"):
            out.append(bench_row(f"{name}, circuit ({nonfinite(r)} non-finite items)", r["metrics"], base))
    print("\n".join(out))

    report = json.loads((FULL / "recal" / "report.json").read_text())
    budgets = {}
    for line in (FULL / "recal" / "ckks_budget.jsonl").read_text().splitlines():
        b = json.loads(line)
        budgets[Path(b["path"]).stem.removeprefix("fhe_circuit_config_")] = b
    print("\n| Variant | WikiText ppl (32 windows) | non-finite | chat KL mean | KL p99 | CKKS levels | refreshes/token |")
    print("| :-- | --: | --: | --: | --: | --: | --: |")
    print(f"| stock ops | {report['base']['ppl']:.3f} | {report['base']['nonfinite_positions']} | - | - | - | - |")
    for name, v in report["variants"].items():
        if "error" in v:
            print(f"| {name} | calibration failed: {v['error'][:80]} | | | | | |")
            continue
        b = budgets.get(name, {})
        print(f"| {name} | {v['ppl']:.3f} | {v['nonfinite_positions']} | {v['kl_mean']:.4f} | {v['kl_p99']:.3f} | "
              f"{b.get('levels_of_polynomial_ops_kept', 'n/a')} | {b.get('refreshes_per_token_kept', 'n/a')} |")


if __name__ == "__main__":
    main()
