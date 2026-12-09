"""Score each pilot against the Day-1 gate from the committed reports, and print one JSON record per pilot.

    python gate_verdict.py <refs report> <pilot name>=<pilot report> ...

GO needs all four: FHE-mode WikiText PPL <= 1.25 x base plaintext; GSM8K and ARC each >= Base-FHE (same circuit, base
weights) + 30 pp; median norm variance ratio < 8x; plaintext GSM8K and ARC each within 3 pp of base.
"""

import json
import sys


def acc(arm: dict, task: str) -> float | None:
    return arm[task]["acc"] if task in arm else None


def verdict(refs: dict, name: str, pilot: dict, base_fhe_arm: str) -> dict:
    base = refs["arms"]["base_plaintext"]
    base_fhe = refs["arms"][base_fhe_arm]
    fhe = next(arm for name, arm in pilot["arms"].items() if name.startswith("student_fhe_"))
    plain = pilot["arms"]["student_plaintext"]
    base_ppl = base["wikitext_ppl"]["ppl"]
    ratio = fhe["wikitext_ppl"].get("telemetry", {}).get("median_var_ratio")
    checks = {
        "fhe_ppl_within_25pct": fhe["wikitext_ppl"]["ppl"] <= 1.25 * base_ppl,
        "gsm8k_plus_30pp_over_base_fhe": acc(fhe, "gsm8k") >= acc(base_fhe, "gsm8k") + 0.30,
        "arc_plus_30pp_over_base_fhe": acc(fhe, "arc") >= acc(base_fhe, "arc") + 0.30,
        "median_norm_var_ratio_below_8": ratio is not None and ratio < 8.0,
        "plaintext_gsm8k_within_3pp": acc(plain, "gsm8k") >= acc(base, "gsm8k") - 0.03,
        "plaintext_arc_within_3pp": acc(plain, "arc") >= acc(base, "arc") - 0.03,
    }
    return {
        "pilot": name,
        "go": all(checks.values()),
        "checks": checks,
        "numbers": {
            "base_plaintext": {"ppl": base_ppl, "arc": acc(base, "arc"), "gsm8k": acc(base, "gsm8k")},
            "base_fhe": {"arm": base_fhe_arm, "ppl": base_fhe["wikitext_ppl"]["ppl"], "arc": acc(base_fhe, "arc"),
                         "gsm8k": acc(base_fhe, "gsm8k")},
            "student_fhe": {"ppl": fhe["wikitext_ppl"]["ppl"], "arc": acc(fhe, "arc"), "gsm8k": acc(fhe, "gsm8k"),
                            "nonfinite_positions": fhe["wikitext_ppl"]["nonfinite_positions"],
                            "telemetry": fhe["wikitext_ppl"].get("telemetry"), "circuit": fhe.get("circuit")},
            "student_plaintext": {"ppl": plain["wikitext_ppl"]["ppl"], "arc": acc(plain, "arc"),
                                  "gsm8k": acc(plain, "gsm8k")},
        },
        "slices": refs["slices"],
    }


if __name__ == "__main__":
    refs = json.load(open(sys.argv[1]))
    for spec in sys.argv[2:]:
        name, _, rest = spec.partition("=")
        path, _, base_fhe_arm = rest.partition(":")
        print(json.dumps(verdict(refs, name, json.load(open(path)), base_fhe_arm)))
