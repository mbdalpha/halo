"""The Halo-native run's 3-seed comparison: halo-native (full_run/eval) against 028bf61e and base (results/final), stock
ops and P1/P2/P3, with paired item-level deltas, plus the IFEval held-out screen (full_run/ifeval). Writes
results/halo_native/eval_3seed_halo_native.json and prints the Markdown tables.

    python summarize_full.py

Reuses results/final/scripts/summarize_3seed.py for the 028bf61e and base arms, so their numbers are the ones in
results/final/eval_3seed_summary.json.
"""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUN = HERE / "full_run"
FINAL = HERE.parent / "final"

sys.argv = sys.argv[:1]  # summarize_3seed reads an optional results dir from argv
_spec = importlib.util.spec_from_file_location("summarize_3seed", FINAL / "scripts" / "summarize_3seed.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

HALO_MODEL = "mbdalpha/nemotron-3-nano-4b-fhe"
OLD = {"stock": "trained_stock", "p1": "trained_p1", "p2": "trained_p2", "p3": "trained_p3"}
BASE = {"stock": "base_stock", "p1": "base_p1", "p2": "base_p2", "p3": "base_p3"}


def halo_arms() -> dict:
    ev = lambda s, c: RUN / "eval" / f"halo_s{s}_{c}.json"  # noqa: E731
    arms = {"halo_stock": ("Halo-native, stock ops", {s: (ev(s, "p1"), "plaintext") for s in (0, 1, 2)})}
    for c in ("p1", "p2", "p3"):
        arms[f"halo_{c}"] = (f"Halo-native, {c.upper()} circuit", {s: (ev(s, c), "fhe") for s in (0, 1, 2)})
    return arms


def base_p3_side() -> dict:
    """Base model under this run's own P3 circuit (base_p3_eval.sh), when scored; it replaces results/final's base P3,
    which ran 028bf61e's P3 circuit at seed 0 only."""
    loaded = {s: S.load_side(RUN / "eval" / f"base_s{s}_p3.json", "fhe") for s in (0, 1, 2)}
    return {s: v for s, v in loaded.items() if v is not None}


def summarize_arm(label: str, model: str, loaded: dict, budget: dict | None) -> dict:
    per_seed = {m: {str(s): v["metrics"].get(m) for s, v in loaded.items()} for m, _, _ in S.METRICS}
    mean, std = {}, {}
    for m, _, _ in S.METRICS:
        mean[m], std[m] = S.stats([v for v in per_seed[m].values() if v is not None])
    return {"label": label, "model": model,
            "revisions": sorted({v["revision"] or "?" for v in loaded.values()}),
            "circuit_sha256": sorted({v["circuit_sha256"] for v in loaded.values() if v["circuit_sha256"]}),
            "seeds": sorted(loaded), "per_seed": per_seed, "mean": mean, "std": std,
            "nonfinite_items": {str(s): v["nonfinite_items"] for s, v in loaded.items()},
            "nonfinite_ppl_windows": {str(s): v["nonfinite_ppl_windows"] for s, v in loaded.items()},
            "ckks_levels": (budget or {}).get("levels_of_polynomial_ops_kept"),
            "refreshes_per_token": (budget or {}).get("refreshes_per_token_kept"),
            "sources": {str(s): v["path"] for s, v in loaded.items()}}


def paired(a: dict, r: dict) -> dict:
    seeds = sorted(set(a) & set(r))
    out = {"seeds": seeds, "same_items": all(a[s]["suite"] == r[s]["suite"] for s in seeds), "metrics": {}}
    for m, _, task in S.METRICS:
        deltas = {str(s): a[s]["metrics"][m] - r[s]["metrics"][m] for s in seeds
                  if a[s]["metrics"].get(m) is not None and r[s]["metrics"].get(m) is not None}
        e = {"per_seed_delta": deltas}
        e["mean_delta"], e["std_delta"] = S.stats(list(deltas.values()))
        if task is not None:
            pairs = {}
            for s in seeds:
                for k in a[s]["items"].keys() & r[s]["items"].keys():
                    if k[0] == task:
                        pairs.setdefault(k, (a[s]["items"][k], r[s]["items"][k]))
            g = sum(x and not y for x, y in pairs.values())
            lo = sum(y and not x for x, y in pairs.values())
            e.update(unique_items=len(pairs), gained=g, lost=lo, sign_test_p=S.sign_test_p(g, lo))
        out["metrics"][m] = e
    return out


def ifeval_screen() -> dict:
    """recovery.py screen --heldout reports: union (seed 0-2 items), held-out and all 510, each arm against base from
    the same screen."""
    arms = {}
    for path in sorted((RUN / "ifeval").glob("ref-*.json")):
        r = json.loads(path.read_text())
        arms[r["name"]] = {"union": r["ifeval_union_pass"], "heldout": r["ifeval_heldout_pass"],
                           "candidate": r["candidate"]}
    names = {"ref-soup0": "halo_native", "ref-soup1": "base"}
    named = {names.get(k, "028bf61e" if k.startswith("ref-ckpt-") else k): v for k, v in arms.items()}
    out = {"batch_size": 128, "arms": {}}
    # 028bf61e from IFEVAL_RECOVERY.md round 3 (Modal H200, same batch 128), used only when base scored there
    # matches base scored here item for item.
    r3 = FINAL / "recovery" / "onpolicy" / "screen"
    if "028bf61e" not in named and "base" in named and (r3 / "ref-ckpt-checkpoint.json").exists():
        r3_base = json.loads((r3 / "ref-soup1.json").read_text())
        here = {**named["base"]["union"], **named["base"]["heldout"]}
        there = {**r3_base["ifeval_union_pass"], **r3_base["ifeval_heldout_pass"]}
        differ = sum(here[k] != there[k] for k in here.keys() & there.keys())
        out["round3_base_reproduction"] = {"items_compared": len(here.keys() & there.keys()), "items_differ": differ}
        if differ == 0 and len(here) == len(there):
            r3_old = json.loads((r3 / "ref-ckpt-checkpoint.json").read_text())
            named["028bf61e (round 3 screen)"] = {"union": r3_old["ifeval_union_pass"],
                                                  "heldout": r3_old["ifeval_heldout_pass"],
                                                  "candidate": str((r3 / "ref-ckpt-checkpoint.json").relative_to(
                                                      HERE.parents[2]))}
    base = named.get("base")
    for name, v in named.items():
        entry = {}
        for split in ("union", "heldout", "all"):
            items = {**v["union"], **v["heldout"]} if split == "all" else v[split]
            entry[split] = {"n": len(items), "acc": 100 * sum(items.values()) / len(items)}
            if base and name != "base":
                ref = {**base["union"], **base["heldout"]} if split == "all" else base[split]
                shared = items.keys() & ref.keys()
                g = sum(items[k] and not ref[k] for k in shared)
                lo = sum(ref[k] and not items[k] for k in shared)
                entry[split].update(delta_vs_base=entry[split]["acc"] - 100 * sum(ref.values()) / len(ref),
                                    gained=g, lost=lo, sign_test_p=S.sign_test_p(g, lo))
        out["arms"][name] = {"candidate": v["candidate"], **entry}
    return out


def main() -> None:
    final = json.loads((FINAL / "eval_3seed_summary.json").read_text())
    budgets = {}
    bpath = RUN / "calib" / "ckks_budget.jsonl"
    if bpath.exists():
        for line in bpath.read_text().splitlines():
            b = json.loads(line)
            budgets[Path(b["path"]).stem.removeprefix("fhe_circuit_config_")] = b
    old_sides = {k: {s: S.load_side(p, m) for s, (p, m) in seeds.items()} for k, (_, _, seeds, _) in S._arms().items()}
    old_sides = {k: {s: v for s, v in d.items() if v} for k, d in old_sides.items()}
    halo_sides, arms = {}, {}
    for key, (label, seeds) in halo_arms().items():
        loaded = {s: S.load_side(p, m) for s, (p, m) in seeds.items()}
        loaded = {s: v for s, v in loaded.items() if v is not None}
        if loaded:
            halo_sides[key] = loaded
            arms[key] = summarize_arm(label, HALO_MODEL, loaded, budgets.get(key.removeprefix("halo_")))
    base_p3 = base_p3_side()
    superseded = None
    if base_p3:
        old = final["arms"].get("base_p3")
        if old:
            superseded = {"base_p3": {k: old[k] for k in ("label", "circuit_sha256", "seeds", "mean", "sources")},
                          "why": "028bf61e's P3 circuit at seed 0 only; base_p3 now runs this run's circuits/p3.json"}
        final["arms"]["base_p3"] = summarize_arm("Base, P3 circuit", S.BASE_MODEL, base_p3, budgets.get("p3"))
    pairs = {}
    for c in ("stock", "p1", "p2", "p3"):
        h = halo_sides.get(f"halo_{c}")
        if not h:
            continue
        for ref_name, ref_key in (("028bf61e", OLD[c]), ("base_stock", "base_stock"), ("halo_stock", None)):
            ref = halo_sides.get("halo_stock") if ref_key is None else old_sides.get(ref_key)
            if ref and not (c == "stock" and ref_key is None):
                pairs[f"halo_{c}_vs_{ref_name}"] = paired(h, ref)
    if base_p3 and "halo_p3" in halo_sides:
        pairs["halo_p3_vs_base_p3"] = paired(halo_sides["halo_p3"], base_p3)
    check4 = {}
    p = pairs.get("halo_stock_vs_base_stock", {}).get("metrics", {})
    for m, _, _ in S.METRICS:
        e = p.get(m)
        if e and e["mean_delta"] is not None and m not in ("composite_fhe_accuracy", "wikitext103_ppl"):
            check4[m] = {"mean_delta": e["mean_delta"], "std_delta": e["std_delta"],
                         "passes_3pt": e["mean_delta"] >= -3.0, "gained": e.get("gained"), "lost": e.get("lost"),
                         "sign_test_p": e.get("sign_test_p")}
    summary = {
        "schema_version": 1,
        "generated_by": "competition/fhe_nemotron/results/halo_native/scripts/summarize_full.py",
        "halo_native": json.loads((RUN / "hub.json").read_text()) if (RUN / "hub.json").exists() else None,
        "reference": {"028bf61e": final["trained_model"], "base": final["base_model"],
                      "source": "competition/fhe_nemotron/results/final/eval_3seed_summary.json"},
        "decoding": final["decoding"], "std_definition": final["std_definition"], "paired_test": final["paired_test"],
        "arms": {**arms, **{f"028bf61e_{c}": final["arms"][OLD[c]] for c in OLD if OLD[c] in final["arms"]},
                 **{k: final["arms"][k] for k in ("base_stock", "base_p1", "base_p2", "base_p3") if k in final["arms"]}},
        "superseded": superseded,
        "paired": pairs,
        "halo_check_4": check4,
        "ifeval_screen": ifeval_screen() if (RUN / "ifeval").exists() else None,
    }
    (HERE / "eval_3seed_halo_native.json").write_text(json.dumps(summary, indent=1) + "\n")
    print_tables(summary)


def print_tables(summary: dict) -> None:
    arms = summary["arms"]
    print("| Model / mode | Seeds | " + " | ".join(lab for _, lab, _ in S.METRICS) + " | CKKS levels | Refreshes |")
    print("| :-- | :-: |" + " --: |" * (len(S.METRICS) + 2))
    order = [f"{w}_{c}" for c in ("stock", "p1", "p2", "p3") for w in ("halo", "028bf61e", "base")]
    for key in order:
        if key not in arms:
            continue
        a = arms[key]
        label = {"halo": "Halo-native", "028bf61e": "028bf61e", "base": "Base"}[key.split("_")[0]] + ", " + \
            key.split("_")[1].upper().replace("STOCK", "stock ops")
        nf = sum(a["nonfinite_items"].values())
        print(f"| {label}{f' ({nf} non-finite items)' if nf else ''} | {','.join(map(str, a['seeds']))} | "
              + " | ".join(S.cell(a, m) for m, _, _ in S.METRICS)
              + f" | {a.get('ckks_levels') or '-'} | {a.get('refreshes_per_token') or '-'} |")
    print("\n| Comparison | " + " | ".join(lab for _, lab, _ in S.METRICS) + " |")
    print("| :-- |" + " --: |" * len(S.METRICS))
    for name, p in summary["paired"].items():
        cells = []
        for m, _, _ in S.METRICS:
            e = p["metrics"].get(m)
            if not e or e["mean_delta"] is None:
                cells.append("n/a")
                continue
            d = 2 if m == "wikitext103_ppl" else 1
            s = f"{e['mean_delta']:+.{d}f}" + (f" ± {e['std_delta']:.{d}f}" if e["std_delta"] is not None else "")
            if "gained" in e:
                pv = e["sign_test_p"]
                s += f" ({e['gained']}/{e['lost']}, p={pv:.2g})" if pv is not None else f" ({e['gained']}/{e['lost']})"
            cells.append(s)
        print(f"| {name} (seeds {','.join(map(str, p['seeds']))}) | " + " | ".join(cells) + " |")
    scr = summary.get("ifeval_screen")
    if scr:
        print("\n| IFEval screen arm | Union (246) | Held-out (264) | All 510 |")
        print("| :-- | --: | --: | --: |")
        for name, e in scr["arms"].items():
            def c(x):
                s = f"{x['acc']:.1f}"
                if "delta_vs_base" in x:
                    s += f" ({x['delta_vs_base']:+.1f}, {x['gained']}/{x['lost']}, p={x['sign_test_p']:.2g})" \
                        if x["sign_test_p"] is not None else f" ({x['delta_vs_base']:+.1f})"
                return s
            print(f"| {name} | {c(e['union'])} | {c(e['heldout'])} | {c(e['all'])} |")


if __name__ == "__main__":
    main()
