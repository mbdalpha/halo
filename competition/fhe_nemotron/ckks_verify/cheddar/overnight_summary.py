"""Write results/ckks/overnight_summary_h100.json from the overnight receipts and the earlier ones they improve on.

    python3 competition/fhe_nemotron/ckks_verify/cheddar/overnight_summary.py

Stdlib only. Each run is summarized as turbo_summary.py does (GPU 0's wall time by part, parity, next token), plus
what the overnight levers move: just-in-time encode device time, bootstrap device time, prefetch hits, and the
per-layer error distribution (the median layer's rel L2 against the 1e-4 rule, and the ratio to a same-container run).
"""

from __future__ import annotations

import json
import statistics
import sys

from turbo_summary import DAY1_S_PER_TOKEN, RESULTS, b1_run, batch_run, load

B1_RUNS = {
    "lever2_1x_h100": ("receipt_cheddar-hoisted-p3-gpu.json", "Lever #2 (fhe/ws5-cheddar d2159e6c), 1 H100"),
    "lever1_1x_h100": ("receipt_cheddar_multigpu_1xh100.json", "Lever #1 (fhe/ws5-multigpu 54263212), 1 H100"),
    "lever1_8x_h100": ("receipt_cheddar_multigpu_8xh100.json", "Lever #1 (fhe/ws5-multigpu 54263212), 8 H100s"),
    "turbo_1x_h100": ("receipt_cheddar_turbo_1xh100.json", "Turbo (fhe/ws5-turbo f9e90e76), 1 H100"),
    "turbo_8x_h100": ("receipt_cheddar_turbo_8xh100_42l.json", "Turbo (fhe/ws5-turbo f9e90e76), 8 H100s"),
    "base_1x_h100_same_container": ("receipt_cheddar_overnight_base_1xh100.json",
                                    "overnight build with Turbo's paths (Boot, per-diagonal FFT and NTT, integer "
                                    "residues), the same container as overnight_1x_h100"),
    "overnight_1x_h100": ("receipt_cheddar_overnight_1xh100.json",
                          "overnight (fhe/ws5-overnight): BootReal, batched encode, 1 H100"),
    "overnight_2x_h100": ("receipt_cheddar_overnight_2xh100.json",
                          "overnight: BootReal, batched encode, 2 H100s (no prefetch; the smoke run's tag)"),
    "base_8x_h100_same_container": ("receipt_cheddar_overnight_base_8xh100_42l.json",
                                    "overnight build with Turbo's paths and no prefetch, the same container as "
                                    "overnight_8x_h100"),
    "overnight_8x_h100_no_prefetch": ("receipt_cheddar_overnight_8xh100_42l.json",
                                      "overnight: BootReal, batched encode, 8 H100s (GPU 0 takes its share of the "
                                      "giant steps, no prefetch)"),
    "overnight_8x_h100": ("receipt_cheddar_overnight_8xh100_42l_pf.json",
                          "overnight: BootReal, batched encode, peers encode ahead, GPU 0 out of the giant steps, "
                          "8 H100s"),
    "overnight_1x_h100_d6_rerun": ("receipt_cheddar_overnight_1xh100_d6_r2.json",
                                   "overnight, 1 H100, the inherited chain (dnum 6, log PQ 1742.3, 125.5 bits), the same "
                                   "container as overnight_1x_h100_d8"),
    "overnight_1x_h100_d8": ("receipt_cheddar_overnight_1xh100_d8.json",
                             "overnight, 1 H100, dnum 8 chain (log PQ 1680.4, 129.7 bits)"),
    "overnight_8x_h100_d8": ("receipt_cheddar_overnight_8xh100_42l_d8.json",
                             "overnight, 8 H100s, peers encode ahead, dnum 8 chain (129.7 bits)"),
}
BATCH_RUNS = {
    "turbo_8x_h100_b8": ("receipt_cheddar_turbo_8xh100_b8.json", "Turbo, 8 H100s, 8 users (incomplete)"),
    "overnight_8x_h100_b8": ("receipt_cheddar_overnight_8xh100_b8.json", "overnight, 8 H100s, 8 users per ciphertext"),
    "overnight_8x_h100_b8_d8": ("receipt_cheddar_overnight_8xh100_b8_d8.json",
                                "overnight, 8 H100s, 8 users per ciphertext, dnum 8 chain (129.7 bits)"),
}
SAME_CONTAINER = {"overnight_1x_h100": "base_1x_h100_same_container",
                  "overnight_8x_h100": "base_8x_h100_same_container",
                  "overnight_8x_h100_no_prefetch": "base_8x_h100_same_container",
                  "overnight_1x_h100_d8": "overnight_1x_h100_d6_rerun"}


def layer_rel(receipt: dict) -> list[float]:
    return [l["errors_vs_pytorch_student"]["relative_l2_error"] for l in receipt["stack"]["layers"]]


def levers(receipt: dict) -> dict:
    """Device time of the parts the overnight levers change, summed over layers (every rank's JIT time included)."""
    out = {"jit_encode_s": 0.0, "jit_mac_s": 0.0, "diagonal_encodes": 0, "bootstrap_device_s": 0.0,
           "prefetch_hits": 0, "prefetch_misses": 0}
    for layer in receipt["stack"]["layers"]:
        on = layer["gpu"]["online"]
        out["jit_encode_s"] += on.get("jit", {}).get("encode_ms", 0) / 1000
        out["jit_mac_s"] += on.get("jit", {}).get("mac_ms", 0) / 1000
        out["prefetch_hits"] += on.get("jit", {}).get("prefetch_hits", 0)
        out["prefetch_misses"] += on.get("jit", {}).get("prefetch_misses", 0)
        out["diagonal_encodes"] += on["ops"]["diagonal_encodes"]
        out["bootstrap_device_s"] += on["ops"]["bootstrap_ms"] / 1000
    out["us_per_diagonal"] = 1e6 * out["jit_encode_s"] / max(1, out["diagonal_encodes"])
    details = receipt["backend"].get("details", {})
    out["bootstrap_variant"] = details.get("bootstrap_variant", "Boot (before overnight)")
    out["bootstrap_ms_mean"] = 1000 * out["bootstrap_device_s"] / max(1, receipt["stack"]["bootstraps"])
    return out


def main() -> int:
    out: dict = {"day1_s_per_token": DAY1_S_PER_TOKEN, "b1": {}, "batched": {}, "receipts": {}}
    receipts = {}
    for name, (fname, what) in B1_RUNS.items():
        r = load(fname)
        if r:
            receipts[name] = r
            rel = layer_rel(r)
            out["b1"][name] = {"what": what, **b1_run(r), "levers": levers(r),
                               "median_layer_rel_l2": statistics.median(rel), "layer41_rel_l2": rel[-1]}
            out["receipts"][name] = fname
    for name, base in SAME_CONTAINER.items():
        if name in receipts and base in receipts:
            a, b = layer_rel(receipts[base]), layer_rel(receipts[name])
            out["b1"][name]["per_layer_rel_l2_vs_same_container"] = {
                "baseline": base, "median_ratio": statistics.median(y / x for x, y in zip(a, b)),
                "share_of_layers_worse": sum(y > x for x, y in zip(a, b)) / len(a)}
    for name, (fname, what) in BATCH_RUNS.items():
        r = load(fname)
        if r:
            out["batched"][name] = {"what": what, **batch_run(r)}
            out["receipts"][name] = fname
    table = [{"run": name, "gpus": r["gpus"], "s_per_token": r["online_s_per_token"], "tok_per_s": r["tok_per_s"],
              "s_per_token_with_refresh": r["s_per_token_with_refresh"],
              "speedup_vs_day1": DAY1_S_PER_TOKEN / r["online_s_per_token"], "layers_passed": r["layers_passed"],
              "median_layer_rel_l2": r["median_layer_rel_l2"], "top1": (r["next_token"]["top1"] or {}).get("agree"),
              "top5_same_order": (r["next_token"]["top5"] or {}).get("same_order"),
              "kl": r["next_token"]["kl_pytorch_to_decrypted"],
              **{k: r["gpu0_wall_s"][k] for k in ("gpu0_only_s", "bootstrap_s", "other_s", "shared_s")}}
             for name, r in out["b1"].items()]
    table += [{"run": name, "gpus": r["gpus"], "lanes": r["lanes"], "s_per_batch": r["online_s_per_batch"],
               "s_per_token": r["s_per_token_amortized"], "tok_per_s": r["tok_per_s_aggregate"],
               "s_per_token_with_refresh": r.get("s_per_token_amortized_with_refresh"),
               "speedup_vs_day1": DAY1_S_PER_TOKEN / r["s_per_token_amortized"],
               **({"status": r["status"]} if "status" in r else {})}
              for name, r in out["batched"].items()]
    out["table"] = table
    path = RESULTS / "overnight_summary_h100.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for row in table:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
