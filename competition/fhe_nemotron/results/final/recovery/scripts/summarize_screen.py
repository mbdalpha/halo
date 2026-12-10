"""Every IFEval-recovery candidate's screen against base stock ops: the stock IFEval union (246 items), the per-seed and
3-seed-mean IFEval it implies, gained/lost items against base with a two-sided exact sign test, and the seed-0 stock and
P1 numbers. Stock-ops greedy decoding nearly always gives an item the same pass/fail whichever seed draws it (all
1,044 repeats across base seeds 0-2 match, ../SUMMARY.md; 2 of 55 IFEval repeats flip for 028bf61e), so the union's
pass map implies each seed's IFEval score to about an item per seed. Writes
screen_summary.json next to the screen directories and prints a Markdown table.

    python summarize_screen.py
"""

import gzip
import json
import math
import statistics
from pathlib import Path

RECOVERY = Path(__file__).resolve().parents[1]
FINAL = RECOVERY.parent
# report (relative to recovery/) -> label. "R" is the 200-step recovery run, "R2" its 264-step continuation.
REPORTS = {
    "screen/soup0.json": "028bf61e (t = 0, control)",
    "screen/soup0.1.json": "Soup t = 0.10", "screen/soup0.15.json": "Soup t = 0.15",
    "screen/soup0.2.json": "Soup t = 0.20", "screen/soup0.25.json": "Soup t = 0.25",
    "screen/ckpt-checkpoint-step500.json": "Full run, step 500",
    "screen/ckpt-checkpoint-step1000.json": "Full run, step 1000",
    "screen/ckpt-checkpoint-step1500.json": "Full run, step 1500",
    "train/screen_rec200.json": "Recovery run, 200 steps (R)",
    "screen3/combo-ifeval-rec-train-s1-t0.2.json": "R + soup t = 0.20",
    "screen3/combo-ifeval-rec-train-s2-t0.json": "028 + 2 (R - 028)",
    "screen3/combo-ifeval-rec-train-s2-t0.2.json": "028 + 2 (R - 028), soup t = 0.20",
    "screen3/combo-ifeval-rec-train-s3-t0.json": "028 + 3 (R - 028)",
    "train2/screen/combo-ifeval-rec2-s1-t0.json": "R2 at step 200",
    "train2/screen/combo-ifeval-rec2-s0.8-t0.2.json": "R2 at step 200, soup t = 0.20",
    "train2/screen/soup0.json": "R2 (R + 264 steps)",
    "train2/screen/soup0.15.json": "R2, soup t = 0.15",
    "train2/screen/soup0.2.json": "R2, soup t = 0.20",
    "train2/screen/soup0.25.json": "R2, soup t = 0.25",
}


def sign_test_p(gained: int, lost: int) -> float | None:
    n = gained + lost
    if n == 0:
        return None
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)


def base_ifeval() -> tuple[dict[int, list[str]], dict[str, bool]]:
    seeds, passed = {}, {}
    for s in (0, 1, 2):
        seeds[s] = []
        with gzip.open(FINAL / "eval" / f"base_s{s}_p1.responses.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["mode"] == "plaintext" and r["kind"] == "ifeval":
                    seeds[s].append(r["id"])
                    passed[r["id"]] = r["passed"] in (True, "True")
    return seeds, passed


def main() -> None:
    seeds, base = base_ifeval()
    base_mean = statistics.fmean(100 * sum(base[i] for i in seeds[s]) / len(seeds[s]) for s in seeds)
    rows = []
    for rel, label in REPORTS.items():
        d = json.loads((RECOVERY / rel).read_text())
        u = d["ifeval_union_pass"]
        row = {"name": rel.removesuffix(".json"), "label": label, "report": rel, "candidate": d["candidate"],
               "stock_arc_s0": d["stock"]["arc_challenge"]["acc"], "stock_ppl_s0": d["stock"]["wikitext103"]["ppl"],
               "p1_arc_s0": d["p1"]["arc_challenge"]["acc"], "p1_ppl_s0": d["p1"]["wikitext103"]["ppl"],
               "p1_nonfinite_windows_s0": d["p1"]["wikitext103"]["ppl_nonfinite_windows"],
               "p1_ifeval_s0": (d["p1"].get("ifeval") or {}).get("acc")}
        if u:
            per = {str(s): 100 * sum(u[i] for i in seeds[s]) / len(seeds[s]) for s in seeds}
            gained = sum(u[k] and not base[k] for k in u)
            lost = sum(base[k] and not u[k] for k in u)
            mean = statistics.fmean(per.values())
            row.update(ifeval_union=d["stock"]["ifeval"]["acc"], implied_ifeval_per_seed=per,
                       implied_ifeval_3seed_mean=mean, implied_ifeval_delta=mean - base_mean,
                       passes_check4_ifeval=mean - base_mean >= -3.0, gained=gained, lost=lost,
                       sign_test_p=sign_test_p(gained, lost))
        rows.append(row)
    summary = {
        "generated_by": "competition/fhe_nemotron/results/final/recovery/scripts/summarize_screen.py",
        "base_ifeval_union": 100 * sum(base.values()) / len(base), "base_ifeval_3seed_mean": base_mean,
        "rule": "Halo check #4 on IFEval: implied 3-seed mean within 3.0 points of base (87.0)",
        "screen_settings": "stock IFEval union at batch 128 on one H200; seed-0 ARC-C and WikiText; P1 calibrated "
                           "on each candidate (128 corpus calib rows), IFEval seed 0 under P1 only when the union "
                           "reached 82.0",
        "candidates": rows,
    }
    (RECOVERY / "screen_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Base: union {summary['base_ifeval_union']:.1f}, 3-seed mean {base_mean:.1f}\n")
    print("| Candidate | IFEval union | Implied s0/s1/s2 | Implied mean (Δ) | Gained/lost (p) | Stock ARC s0 | "
          "Stock ppl s0 | P1 ARC s0 | P1 ppl s0 | P1 IFEval s0 |")
    print("| :-- | --: | :-: | --: | --: | --: | --: | --: | --: | --: |")
    for r in rows:
        if "ifeval_union" in r:
            per = "/".join(f"{v:.0f}" for v in r["implied_ifeval_per_seed"].values())
            ife = (f"{r['ifeval_union']:.1f} | {per} | {r['implied_ifeval_3seed_mean']:.1f} "
                   f"({r['implied_ifeval_delta']:+.1f}) | {r['gained']}/{r['lost']} ({r['sign_test_p']:.2g})")
        else:
            ife = "- | - | - | -"
        p1_ife = "-" if r["p1_ifeval_s0"] is None else f"{r['p1_ifeval_s0']:.1f}"
        print(f"| {r['label']} | {ife} | {r['stock_arc_s0']:.1f} | {r['stock_ppl_s0']:.2f} | {r['p1_arc_s0']:.1f} | "
              f"{r['p1_ppl_s0']:.2f} | {p1_ife} |")


if __name__ == "__main__":
    main()
