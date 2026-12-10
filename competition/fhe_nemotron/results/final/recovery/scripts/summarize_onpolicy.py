"""The on-policy recovery screen (onpolicy_train.sh) against base, and the decision its pre-registered rule gives.

For each candidate: the stock IFEval union (246 check #4 items), the per-seed and 3-seed IFEval it implies against
base's eval_fhe seeds (as summarize_screen.py), the stock IFEval on the held-out items (every other gradable item, which
no earlier screen scored) against base scored in the same screen, gained/lost items with a two-sided exact sign test,
and the seed-0 stock and P1 numbers. Writes onpolicy/screen_summary.json and prints a Markdown table.

    python summarize_onpolicy.py
"""

import json
import math
import statistics
from pathlib import Path

from summarize_screen import base_ifeval, sign_test_p

ONPOLICY = Path(__file__).resolve().parents[1] / "onpolicy"
SCREEN = ONPOLICY / "screen"
CANDIDATES = {"soup0": "O (on-policy, 200 steps)", "soup0.15": "O, soup t = 0.15"}
REFS = {"ref-soup1": "Base (screen reference)", "ref-ckpt-checkpoint": "028bf61e (screen reference)"}
# Fixed before the screen ran. Selection uses only the check items and seed-0 numbers; the held-out items only
# confirm the selected candidate, so no choice is made on them.
RULE = {
    "eligible": "implied 3-seed IFEval drop <= 2.5, stock ARC s0 >= 85.0, stock ppl s0 < 13.70, P1 ARC s0 >= 80.0, "
                "no non-finite P1 window",
    "select": "the eligible candidate with the highest implied 3-seed IFEval",
    "confirm": "its held-out IFEval drop against base (same screen) <= 3.0; otherwise stop, no fallback",
}


def compare(cand: dict[str, bool], base: dict[str, bool]) -> dict:
    gained = sum(cand[k] and not base[k] for k in cand)
    lost = sum(base[k] and not cand[k] for k in cand)
    return {"gained": gained, "lost": lost, "sign_test_p": sign_test_p(gained, lost)}


def pct(passmap: dict[str, bool]) -> float:
    return 100 * sum(passmap.values()) / len(passmap)


def fisher_p(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test of the 2x2 table [[a, b], [c, d]]."""
    n, r1, c1 = a + b + c + d, a + b, a + c
    prob = lambda x: math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)  # noqa: E731
    observed = prob(a)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= observed * (1 + 1e-9)))


def same_screen(d: dict, base_ref: dict) -> dict:
    """The arm against base scored in the same screen (same batches, same GPU): union, held-out and all gradable
    items, and whether its losses concentrate on the union (Fisher exact on lost/gained, union vs held-out)."""
    out = {}
    for key, part in (("union", "ifeval_union_pass"), ("heldout", "ifeval_heldout_pass")):
        out[key] = {"acc": pct(d[part]), "delta": pct(d[part]) - pct(base_ref[part]), **compare(d[part], base_ref[part])}
    every = {**d["ifeval_union_pass"], **d["ifeval_heldout_pass"]}
    base_every = {**base_ref["ifeval_union_pass"], **base_ref["ifeval_heldout_pass"]}
    out["all"] = {"n": len(every), "acc": pct(every), "delta": pct(every) - pct(base_every), **compare(every, base_every)}
    u, h = out["union"], out["heldout"]
    out["union_vs_heldout_fisher_p"] = fisher_p(u["lost"], u["gained"], h["lost"], h["gained"])
    return out


def main() -> None:
    seeds, base_union = base_ifeval()
    base_mean = statistics.fmean(pct({i: base_union[i] for i in seeds[s]}) for s in seeds)
    base_ref = json.loads((SCREEN / "ref-soup1.json").read_text())
    base_heldout = base_ref["ifeval_heldout_pass"]
    rows = []
    for name, label in {**CANDIDATES, **REFS}.items():
        d = json.loads((SCREEN / f"{name}.json").read_text())
        u, h = d["ifeval_union_pass"], d["ifeval_heldout_pass"]
        per = {str(s): pct({i: u[i] for i in seeds[s]}) for s in seeds}
        mean = statistics.fmean(per.values())
        row = {"name": name, "label": label, "candidate": d["candidate"], "ifeval_union": pct(u),
               "implied_ifeval_per_seed": per, "implied_ifeval_3seed_mean": mean,
               "implied_ifeval_delta": mean - base_mean, "union_vs_base_eval": compare(u, base_union),
               "ifeval_heldout_n": len(h), "ifeval_heldout": pct(h), "ifeval_heldout_delta": pct(h) - pct(base_heldout),
               "heldout_vs_base": compare(h, base_heldout), "same_screen_vs_base": same_screen(d, base_ref)}
        if "p1" in d:
            row.update(stock_arc_s0=d["stock"]["arc_challenge"]["acc"], stock_ppl_s0=d["stock"]["wikitext103"]["ppl"],
                       p1_arc_s0=d["p1"]["arc_challenge"]["acc"], p1_ppl_s0=d["p1"]["wikitext103"]["ppl"],
                       p1_nonfinite_windows_s0=d["p1"]["wikitext103"]["ppl_nonfinite_windows"],
                       p1_ifeval_s0=(d["p1"].get("ifeval") or {}).get("acc"),
                       p1_total_ckks_levels=d["p1_total_ckks_levels"])
            row["eligible"] = (row["implied_ifeval_delta"] >= -2.5 and row["stock_arc_s0"] >= 85.0
                               and row["stock_ppl_s0"] < 13.70 and row["p1_arc_s0"] >= 80.0
                               and row["p1_nonfinite_windows_s0"] == 0)
        rows.append(row)

    eligible = [r for r in rows if r.get("eligible")]
    selected = max(eligible, key=lambda r: r["implied_ifeval_3seed_mean"]) if eligible else None
    confirmed = selected is not None and selected["ifeval_heldout_delta"] >= -3.0
    summary = {
        "generated_by": "competition/fhe_nemotron/results/final/recovery/scripts/summarize_onpolicy.py",
        "base_ifeval_3seed_mean": base_mean, "base_ifeval_union": pct(base_union),
        "base_ifeval_heldout_screen": pct(base_heldout), "heldout_n": len(base_heldout),
        "base_union_screen_vs_eval_fhe_mismatches": sum(base_ref["ifeval_union_pass"][k] != base_union[k]
                                                        for k in base_union),
        "rule": RULE, "selected": selected and selected["name"], "passes_to_confirmation": confirmed,
        "candidates": rows,
    }
    (ONPOLICY / "screen_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Base: union {summary['base_ifeval_union']:.1f}, 3-seed {base_mean:.1f}, held-out "
          f"{summary['base_ifeval_heldout_screen']:.1f} (n {len(base_heldout)}); base union screen vs eval_fhe "
          f"mismatches {summary['base_union_screen_vs_eval_fhe_mismatches']}\n")
    print("| Candidate | IFEval union | Implied s0/s1/s2 | Implied mean (Δ) | Union gained/lost (p) | Held-out (Δ) | "
          "Held-out gained/lost (p) | Stock ARC s0 | Stock ppl s0 | P1 ARC s0 | P1 ppl s0 | P1 IFEval s0 |")
    print("| :-- | --: | :-: | --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    for r in rows:
        per = "/".join(f"{v:.0f}" for v in r["implied_ifeval_per_seed"].values())
        uc, hc = r["union_vs_base_eval"], r["heldout_vs_base"]
        fmt_p = lambda c: "-" if c["sign_test_p"] is None else f"{c['sign_test_p']:.2g}"  # noqa: E731
        tail = "- | - | - | - | -"
        if "stock_arc_s0" in r:
            p1i = "-" if r["p1_ifeval_s0"] is None else f"{r['p1_ifeval_s0']:.1f}"
            tail = (f"{r['stock_arc_s0']:.1f} | {r['stock_ppl_s0']:.2f} | {r['p1_arc_s0']:.1f} | "
                    f"{r['p1_ppl_s0']:.2f} | {p1i}")
        print(f"| {r['label']} | {r['ifeval_union']:.1f} | {per} | {r['implied_ifeval_3seed_mean']:.1f} "
              f"({r['implied_ifeval_delta']:+.1f}) | {uc['gained']}/{uc['lost']} ({fmt_p(uc)}) | "
              f"{r['ifeval_heldout']:.1f} ({r['ifeval_heldout_delta']:+.1f}) | {hc['gained']}/{hc['lost']} "
              f"({fmt_p(hc)}) | {tail} |")
    print("\nSame screen against its base reference (union / held-out / all gradable items):\n")
    print("| Arm | Union (Δ, gained/lost) | Held-out (Δ, gained/lost) | All (Δ, gained/lost, p) | Union vs held-out p |")
    print("| :-- | --: | --: | --: | --: |")
    for r in rows:
        s = r["same_screen_vs_base"]
        if r["name"] == "ref-soup1":
            continue
        cell = lambda k: f"{s[k]['acc']:.1f} ({s[k]['delta']:+.1f}, {s[k]['gained']}/{s[k]['lost']})"  # noqa: E731
        print(f"| {r['label']} | {cell('union')} | {cell('heldout')} | {cell('all')[:-1]}, "
              f"p {s['all']['sign_test_p']:.2g}) | {s['union_vs_heldout_fisher_p']:.2g} |")
    print(f"\nselected: {summary['selected']}; passes to confirmation: {confirmed}")


if __name__ == "__main__":
    main()
