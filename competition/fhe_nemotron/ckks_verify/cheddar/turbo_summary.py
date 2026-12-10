"""Write results/ckks/turbo_summary_h100.json from the Turbo receipts and the earlier ones they improve on: the real
42-layer P3 run on 1 and 8 H100s and the combined batch (B users) on 8, with GPU 0's wall time by part.

    python3 competition/fhe_nemotron/ckks_verify/cheddar/turbo_summary.py

Stdlib only. For a B = 1 run (verify_ckks_blocks receipt) GPU 0's wall time splits as in multigpu_summary.py: matvecs
(matvec_ms, joins and copies included), the Mamba scan (scan_ms), bootstraps (bootstrap_ms, GPU 0's own: on several GPUs
the bootstraps of a B = 1 token all run there) and everything else. A batched run (batched_verify --stack receipt)
reports its batch's wall time, amortized per token, and its phases by block type.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "ckks"
DAY1_S_PER_TOKEN = 129.3

# name -> (receipt, what it is)
B1_RUNS = {
    "lever2_1x_h100": ("receipt_cheddar-hoisted-p3-gpu.json",
                       "Lever #2 (fhe/ws5-cheddar d2159e6c): Cheddar, hoisted baby steps, fused giant steps, 1 H100"),
    "lever1_1x_h100": ("receipt_cheddar_multigpu_1xh100.json", "Lever #1 (fhe/ws5-multigpu 54263212), 1 H100"),
    "lever1_8x_h100": ("receipt_cheddar_multigpu_8xh100.json", "Lever #1 (fhe/ws5-multigpu 54263212), 8 H100s"),
    "base_1x_h100_same_container": ("receipt_cheddar_turbo_base_1xh100.json",
                                    "work babd1ea7 (before Turbo), 1 H100, the same container as turbo_1x_h100"),
    "turbo_1x_h100": ("receipt_cheddar_turbo_1xh100.json", "Turbo (fhe/ws5-turbo), 1 H100"),
    "turbo_8x_h100": ("receipt_cheddar_turbo_8xh100_42l.json", "Turbo (fhe/ws5-turbo), 8 H100s"),
}
BATCH_RUNS = {
    "turbo_8x_h100_b8": ("receipt_cheddar_turbo_8xh100_b8.json", "Turbo, 8 H100s, 8 users per ciphertext"),
    "turbo_8x_h100_b2": ("receipt_cheddar_turbo_8xh100_b2.json", "Turbo, 8 H100s, 2 users per ciphertext"),
}


def load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def tokens_per_refresh(layer: dict) -> int:
    gated = next(r for r in layer["gpu"]["online"]["refreshes"] if r["site"].endswith(":gated"))
    return gated["levels_left_before"] + 1


def b1_run(receipt: dict) -> dict:
    """A B = 1 stack: s/token, with the SSM state refresh, GPU 0's wall time by part, parity and the next token."""
    st = receipt["stack"]
    layers = st["layers"]
    online = st["online_total_s"]
    refresh = st["state_refresh"]["total_s"] / tokens_per_refresh(layers[0])
    part = {"eval_s": 0.0, "matvec_s": 0.0, "scan_s": 0.0, "bootstrap_s": 0.0}
    by_type: dict[str, dict[str, float]] = {}
    for layer in layers:
        on = layer["gpu"]["online"]
        ph = on.get("phases", {})
        part["eval_s"] += on["eval_ms"] / 1000
        part["matvec_s"] += on["ops"].get("matvec_ms", 0) / 1000
        part["scan_s"] += ph.get("scan_ms", 0) / 1000
        part["bootstrap_s"] += on["ops"]["bootstrap_ms"] / 1000
        t = by_type.setdefault(layer["block_type"], {"layers": 0, "eval_s": 0.0, "matvec_s": 0.0, "bootstrap_s": 0.0})
        t["layers"] += 1
        t["eval_s"] += on["eval_ms"] / 1000
        t["matvec_s"] += on["ops"].get("matvec_ms", 0) / 1000
        t["bootstrap_s"] += on["ops"]["bootstrap_ms"] / 1000
        for k, v in ph.items():
            if k.endswith("_ms") and isinstance(v, (int, float)):
                t[f"phase_{k[:-3]}_s"] = t.get(f"phase_{k[:-3]}_s", 0.0) + v / 1000
    for t in by_type.values():
        t["other_s"] = t["eval_s"] - t["matvec_s"] - t["bootstrap_s"] - t.get("phase_scan_s", 0.0)
    if all("matvec_ms" in layer["gpu"]["online"]["ops"] for layer in layers):
        part["shared_s"] = part["matvec_s"] + part["scan_s"]
        part["other_s"] = part["eval_s"] - part["shared_s"] - part["bootstrap_s"]
        part["gpu0_only_s"] = part["bootstrap_s"] + part["other_s"]
    else:  # an older receipt without matvec times: no split
        part.update(matvec_s=None, shared_s=None, other_s=None, gpu0_only_s=None)
    nt = st.get("next_token", {})
    return {
        "gpus": receipt.get("multi_gpu", {}).get("gpus", 1),
        "online_s_per_token": online,
        "tok_per_s": 1 / online,
        "online_repeats": st.get("online_repeats") or [{"total_ms": s * 1000} for s in st["online_repeats_total_s"]],
        "state_refresh_s_per_token": refresh,
        "s_per_token_with_refresh": online + refresh,
        "tok_per_s_with_refresh": 1 / (online + refresh),
        "bootstraps": st["bootstraps"],
        "gpu0_wall_s": part,
        "by_block_type": by_type,
        "constants": st.get("constants"),
        "layers_passed": st["layers_passed"],
        "final_layer_errors": layers[-1]["errors_vs_pytorch_student"],
        "next_token": {"top1": nt.get("top1"), "top5": nt.get("top5"),
                       "kl_pytorch_to_decrypted": nt.get("kl_pytorch_to_decrypted")},
        "baby_bench": receipt.get("multi_gpu", {}).get("baby_bench"),
        "runner": receipt["host"].get("runner"),
    }


def batch_run(receipt: dict) -> dict:
    if "status" in receipt:  # b8_partial.py's record of runs stopped before decryption: timings only
        keep = ("status", "lanes", "gpus", "online_s_per_batch", "s_per_token_amortized", "tok_per_s_aggregate",
                "cold_online_s_per_batch", "parity_evidence_elsewhere", "runner")
        return {k: receipt[k] for k in keep}
    st = receipt["stack"]
    keep = ("online_s_per_batch", "s_per_token_amortized", "tok_per_s_aggregate", "online_repeats", "state_refresh",
            "s_per_token_amortized_with_refresh", "tok_per_s_aggregate_with_refresh", "bootstraps_per_batch",
            "by_block_type", "constants", "layers_passed_per_lane", "all_lanes_top1_agree",
            "all_lanes_top5_same_order", "leakage")
    out = {"lanes": receipt["lanes"], "gpus": receipt["gpus"], **{k: st.get(k) for k in keep}}
    out["per_lane"] = [{"lane": l["lane"], "prompt": receipt["users"][l["lane"]]["prompt"],
                        "layers_passed": l["layers_passed"], "final_layer": l["final_layer"],
                        "top1": (l["next_token"] or {}).get("top1"), "top5": (l["next_token"] or {}).get("top5"),
                        "kl_pytorch_to_decrypted": (l["next_token"] or {}).get("kl_pytorch_to_decrypted")}
                       for l in st["lanes"]]
    out["runner"] = receipt["host"].get("runner")
    return out


def main() -> int:
    out: dict = {"day1_s_per_token": DAY1_S_PER_TOKEN, "b1": {}, "batched": {}, "receipts": {}}
    for name, (fname, what) in B1_RUNS.items():
        r = load(fname)
        if r:
            out["b1"][name] = {"what": what, **b1_run(r)}
            out["receipts"][name] = fname
    for name, (fname, what) in BATCH_RUNS.items():
        r = load(fname)
        if r:
            out["batched"][name] = {"what": what, **batch_run(r)}
            out["receipts"][name] = fname
    table = [{"run": name, "gpus": r["gpus"], "s_per_token": r["online_s_per_token"], "tok_per_s": r["tok_per_s"],
              "s_per_token_with_refresh": r["s_per_token_with_refresh"],
              "speedup_vs_day1": DAY1_S_PER_TOKEN / r["online_s_per_token"],
              **{k: r["gpu0_wall_s"][k] for k in ("gpu0_only_s", "bootstrap_s", "other_s", "shared_s")}}
             for name, r in out["b1"].items()]
    table += [{"run": name, "gpus": r["gpus"], "lanes": r["lanes"], "s_per_batch": r["online_s_per_batch"],
               "s_per_token": r["s_per_token_amortized"], "tok_per_s": r["tok_per_s_aggregate"],
               "s_per_token_with_refresh": r.get("s_per_token_amortized_with_refresh"),
               "speedup_vs_day1": DAY1_S_PER_TOKEN / r["s_per_token_amortized"],
               **({"status": r["status"]} if "status" in r else {})}
              for name, r in out["batched"].items()]
    out["table"] = table
    b1 = out["b1"]
    if "lever1_8x_h100" in b1 and "turbo_8x_h100" in b1:
        a, b = b1["lever1_8x_h100"]["gpu0_wall_s"], b1["turbo_8x_h100"]["gpu0_wall_s"]
        out["gpu0_only_cut_8x"] = {k: {"lever1": a[k], "turbo": b[k], "cut": a[k] - b[k]}
                                   for k in ("gpu0_only_s", "bootstrap_s", "other_s", "shared_s", "eval_s")}
    if "base_1x_h100_same_container" in b1 and "turbo_1x_h100" in b1:
        a, b = b1["base_1x_h100_same_container"]["gpu0_wall_s"], b1["turbo_1x_h100"]["gpu0_wall_s"]
        out["gpu0_only_cut_1x_same_container"] = {k: {"base": a[k], "turbo": b[k], "cut": a[k] - b[k]}
                                                  for k in ("gpu0_only_s", "bootstrap_s", "other_s", "shared_s",
                                                            "eval_s")}
    path = RESULTS / "turbo_summary_h100.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for row in table:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
