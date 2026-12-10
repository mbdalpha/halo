"""Does a lower ReLU^2 / SiLU degree remove bootstraps on the H100 circuit? Stdlib only, from the 42-layer receipts and
the verifier's level rules (ckks_verify/gpu/ws5_gpu_verify.cpp).

An activation's refresh fires when its argument holds fewer levels than the series needs: ReLU^2 needs
cheb_depth(d) + OUTPUT_LEVELS + 1 (the series, down_proj, and the next refresh's pre-scale and cubic pre-correction;
FHEMLP::eval), the Mamba SiLUs cheb_depth(d) (cheb_multi's ensure). The receipts give the levels each argument
actually arrives with. A cross-block schedule that also passes the refreshed residual could drop the next block's
input refresh only if the activation series, down_proj and the next norm plus its matvec fit in one refresh's usable
levels.

    python refresh_schedule.py --receipts results/ckks --out schedule.json
"""

import argparse
import collections
import json
import math
from pathlib import Path

DEGREES = (15, 31, 63, 127)
OUTPUT_LEVELS = 3  # ws5_gpu_verify.cpp: a block output keeps 1 for the next refresh's pre-scale + 2 for its cubic
SLIM_LEVELS = 14  # levels a slim(14) refresh returns (z|x|BC fires at 7 left after the act refresh's 7-level series)
NORM_DEG = 15  # P2 block norms: degree 15 + 1 Newton step


def cheb_depth(deg: int) -> int:
    return math.ceil(math.log2(deg + 1))


def norm_and_matvec_levels(deg: int, newton: int) -> int:
    """norm_input_levels less the refresh pre-scale: x^2 and the argument, the series, the Newton steps with the
    product, and the matvec after it."""
    return 2 + cheb_depth(deg) + (3 * (newton - 1) + 2 if newton else 1) + 1


def receipt_sites(path: Path) -> dict:
    """Per refresh-site kind: count per token and the levels its input arrives with."""
    layers = json.loads(path.read_text())["stack"]["layers"]
    kinds: dict[str, dict] = collections.defaultdict(lambda: {"count": 0, "levels_left_before": set()})
    boots = collections.Counter()
    for layer in layers:
        online = layer["gpu"]["online"]
        boots[layer["block_type"]] += online["ops"]["bootstraps"]
        for ref in online["refreshes"]:
            kind = ("auto:" if ref["site"].startswith("auto:") else "") + ref["site"].rsplit(":", 1)[-1]
            rec = kinds[f"{layer['block_type']}/{kind}"]
            rec["count"] += 1
            rec["levels_left_before"].add(ref["levels_left_before"])
    return {"bootstraps_by_block_type": dict(boots), "bootstraps_per_token": sum(boots.values()),
            "sites": {k: {"count": v["count"], "levels_left_before": sorted(v["levels_left_before"])}
                      for k, v in sorted(kinds.items())}}


def activation_refresh_check(sites: dict) -> dict:
    """For each activation refresh site and degree: the levels the series needs and whether the refresh still fires
    at the levels the argument arrives with (its largest observed value, the most favorable)."""
    rules = {"mlp/auto:relu2": lambda d: cheb_depth(d) + OUTPUT_LEVELS + 1, "mamba/auto:act": cheb_depth}
    out = {}
    for site, need in rules.items():
        have = max(sites[site]["levels_left_before"])
        out[site] = {"levels_arriving": have, "per_token": sites[site]["count"],
                     "by_degree": {d: {"levels_needed": need(d), "refresh_fires": need(d) > have} for d in DEGREES}}
    return out


def cross_block_check(usable: int) -> dict:
    """With the refreshed residual passed on, the next block's input refresh can go only when the activation series,
    down_proj and the next norm with its matvec fit in one refresh's usable levels."""
    norm = norm_and_matvec_levels(NORM_DEG, 1)
    return {"usable_levels_per_refresh": usable, "norm_and_matvec_levels": norm,
            "mlp_relu2_down_next_norm": {d: {"levels": cheb_depth(d) + 1 + norm,
                                             "fits": cheb_depth(d) + 1 + norm <= usable} for d in DEGREES}}


def timing(receipts: Path) -> dict:
    """Same weights (P1c) and verifier (dc0184e6): P1c's refit activations (exact_op_refit: ReLU^2 degree 15, SiLU
    degree 31 or 63) against P2's degree 127."""
    def blocks(name: str) -> dict:
        data = json.loads((receipts / name).read_text())
        return {b["block_type"]: {"online_ms": b["gpu"]["online"]["eval_ms"],
                                  "ct_muls": b["gpu"]["online"]["ops"]["ct_muls"],
                                  "bootstraps": b["gpu"]["online"]["ops"]["bootstraps"],
                                  "refit": b["input"].get("exact_op_refit")} for b in data["blocks"]}
    low, high = blocks("receipt_p1c-tier12-gpu.json"), blocks("receipt_p2-tier12-gpu.json")
    prog = {r["label"]: r for r in json.loads((receipts / "gpu_summary_final.json").read_text())["progression"]}
    return {"blocks_low_degree": low, "blocks_degree127": high,
            "delta_ms": {k: high[k]["online_ms"] - low[k]["online_ms"] for k in ("mlp", "mamba")},
            "s_per_token_low_degree": prog["p1c_tier12"]["online_s_per_token"],
            "s_per_token_degree127": prog["p2_tier12"]["online_s_per_token"],
            "s_per_token_final_p2": prog["final_p2"]["online_s_per_token"],
            "s_per_token_final_p2_with_state_refresh": prog["final_p2"]["online_s_per_token_incl_state_refresh"],
            "bootstraps_per_token_block_sum": {k: prog[k]["bootstraps_per_token_incl_state_refresh"]
                                               for k in ("p1c_tier12", "p2_tier12", "final_p2")}}


def series_ct_muls(deg: int) -> int:
    """Ciphertext products of the verifier's Chebyshev evaluation (Ops::cheb_multi with one coefficient set): the
    squarings for T_2 .. T_m plus cheb_split's products, M(d) = M(m - 1) + [d > m] (1 + M(d - m)), m the largest power
    of two <= d."""
    def split(d: int) -> int:
        if d <= 1:
            return 0
        m = 1 << (d.bit_length() - 1)
        return split(m - 1) + (1 + split(d - m) if d > m else 0)
    return (deg.bit_length() - 1) + split(deg)


# Scenarios: ReLU^2 degree on the 17 MLPs, and the Mamba layers' SiLU degree (conv and gate share one basis).
SCENARIOS = {
    "p2_degree127": (127, {127: 21}),
    "relu2_31": (31, {127: 21}),
    "relu2_31_silu31_wide127": (31, {31: 13, 127: 8}),
    "relu2_31_silu31_wide63": (31, {31: 13, 63: 8}),
    "all_31": (31, {31: 21}),
    "all_15": (15, {15: 21}),
}


def projection(t: dict) -> dict:
    """Online s/token of each scenario from the final P2 42-layer block sum, less the measured cost per series product
    (P1c's refit blocks against P2's, same weights and verifier) times the products each block saves. The model of the
    products reproduces both receipts' differences exactly; the result is a projection, not a measured run."""
    low, high = t["blocks_low_degree"], t["blocks_degree127"]
    low_deg = {"mlp": low["mlp"]["refit"]["relu2"]["deg"], "mamba": low["mamba"]["refit"]["conv_silu"]["deg"]}
    check = {k: {"measured": high[k]["ct_muls"] - low[k]["ct_muls"],
                 "model": series_ct_muls(127) - series_ct_muls(low_deg[k])} for k in ("mlp", "mamba")}
    ms = {k: t["delta_ms"][k] / check[k]["measured"] for k in ("mlp", "mamba")}
    base, base_refresh = t["s_per_token_final_p2"], t["s_per_token_final_p2_with_state_refresh"]
    out = {"ct_mul_model_check": check, "ms_per_series_ct_mul": ms, "series_ct_muls": {d: series_ct_muls(d) for d in DEGREES},
           "scenarios": {}}
    for name, (relu2, silu) in SCENARIOS.items():
        saved = 17 * ms["mlp"] * (series_ct_muls(127) - series_ct_muls(relu2)) / 1e3
        saved += sum(n * ms["mamba"] * (series_ct_muls(127) - series_ct_muls(d)) / 1e3 for d, n in silu.items())
        out["scenarios"][name] = {"relu2_deg": relu2, "mamba_layers_by_silu_deg": silu, "saved_s_per_token": saved,
                                  "s_per_token": base - saved, "s_per_token_with_state_refresh": base_refresh - saved,
                                  "speedup": base / (base - saved)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {"real_42_layer": {}, "activation_refresh": {}}
    for arm, name in (("p2", "receipt_final-p2-42layer-gpu.json"), ("p3", "receipt_final-p3-42layer-gpu.json")):
        sites = receipt_sites(args.receipts / name)
        report["real_42_layer"][arm] = sites
        report["activation_refresh"][arm] = activation_refresh_check(sites["sites"])
    usable = SLIM_LEVELS - OUTPUT_LEVELS
    report["cross_block"] = {str(u): cross_block_check(u) for u in (usable, usable + 2, usable + 4)}
    report["timing"] = timing(args.receipts)
    report["projection"] = projection(report["timing"])
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"bootstraps_per_token": {a: r["bootstraps_per_token"] for a, r in report["real_42_layer"].items()},
                      "activation_refresh_p2": report["activation_refresh"]["p2"],
                      "cross_block": report["cross_block"],
                      "projection": report["projection"]}, indent=1))


if __name__ == "__main__":
    main()
