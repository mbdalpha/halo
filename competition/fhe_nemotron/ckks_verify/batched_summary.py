"""Summarize the batched-slot receipts (batched_verify.py) into per-B latency, amortized throughput and parity.

    python competition/fhe_nemotron/ckks_verify/batched_summary.py [--dir competition/fhe_nemotron/results/ckks]

Reads receipt_cheddar_batched_b<B>.json (diagonals pre-encoded, as the per-layer sums of CHEDDAR_H100.md) and
receipt_cheddar_batched_b<B>_jit.json (every diagonal encoded just in time, as in the measured 42-layer run) and writes
batched_summary_h100.json. A 42-layer figure here is an ARITHMETIC SUM of measured per-layer batch latencies
(21 Mamba + 17 MLP + 4 attention), as the B = 1 per-layer sums were; tokens are amortized over the B users of a batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

LAYERS = {"mamba": 21, "mlp": 17, "attention": 4}
# Earlier B = 1 Cheddar figures (results/ckks/CHEDDAR_H100.md, commit d2159e6c), for reference.
REFERENCE = {
    "p2_per_layer_sum_s_per_token": 12.70,
    "p2_per_layer_sum_with_refresh_s_per_token": 13.96,
    "p3_per_layer_sum_s_per_token": 13.01,
    "p3_per_layer_sum_with_refresh_s_per_token": 14.27,
    "p3_measured_42_layer_s_per_token": 23.17,
    "p3_measured_42_layer_with_refresh_s_per_token": 24.44,
}


def _state_refresh(mamba: dict[str, Any]) -> dict[str, Any]:
    """The Mamba state refresh per batch: every user's SSM state ciphertexts, measured after the online pass; a
    refreshed state serves the gated refresh's levels left + 1 steps (verify_ckks_blocks._state_refresh)."""
    gated = next(r for r in mamba["refreshes"] if r["site"].endswith(":gated"))
    tokens = gated["levels_left_before"] + 1
    event = mamba["state_refresh"]["ms"] / 1000
    return {"event_s_per_batch": event, "ciphertexts": mamba["state_refresh"]["ciphertexts"],
            "tokens_per_refresh": tokens, "per_layer_per_step_s_per_batch": event / tokens}


def summarize(receipt: dict[str, Any]) -> dict[str, Any]:
    b = receipt["lanes"]
    by = {blk["block_type"]: blk for blk in receipt["blocks"]}
    per = {k: by[k]["online_s_per_batch"] for k in LAYERS}
    batch_s = sum(LAYERS[k] * per[k] for k in LAYERS)
    refresh = _state_refresh(by["mamba"])
    batch_r = batch_s + LAYERS["mamba"] * refresh["per_layer_per_step_s_per_batch"]
    worst = {k: max(blk["worst_lane_output"][k] for blk in receipt["blocks"]) for k in ("max_abs_error", "relative_l2_error")}
    return {
        "lanes": b,
        "per_layer_s_per_batch": per,
        "per_layer_s_per_user": {k: v / b for k, v in per.items()},
        "per_layer_repeats_s_per_batch": {k: by[k]["online_repeats_s_per_batch"] for k in LAYERS},
        "per_layer_bootstraps_per_batch": {k: by[k]["ops_per_batch"]["bootstraps"] for k in LAYERS},
        "per_layer_rotations_per_batch": {k: by[k]["ops_per_batch"]["rotations"] for k in LAYERS},
        "per_layer_diagonal_encodes_per_batch": {k: by[k]["ops_per_batch"]["diagonal_encodes"] for k in LAYERS},
        "per_layer_jit_encode_ms_per_batch": {k: by[k]["jit"]["encode_ms"] for k in LAYERS},
        "phases_ms_per_batch": {k: {p[:-3]: v for p, v in by[k]["phases"].items() if p.endswith("_ms")} for k in LAYERS},
        "sum_42_layers_s_per_batch": batch_s,
        "s_per_token_amortized": batch_s / b,
        "aggregate_tok_per_s": b / batch_s,
        "mamba_state_refresh": refresh,
        "sum_42_layers_s_per_batch_with_refresh": batch_r,
        "s_per_token_amortized_with_refresh": batch_r / b,
        "aggregate_tok_per_s_with_refresh": b / batch_r,
        "worst_lane_output_error": worst,
        "worst_lane_ssm_state_error": by["mamba"]["worst_lane_ssm_state"],
        "lanes_passed": {k: [l["passed"] for l in by[k]["lanes_errors"]] for k in LAYERS},
        "all_lanes_passed": receipt["all_passed"],
        "memory_gib": {k: {"pool_peak_in_use": by[k]["memory"]["pool_peak_in_use_gib"],
                           "weights_device": by[k]["memory"]["weights_device_gib"],
                           "jit_scratch": by[k]["memory"]["jit_scratch_gib"],
                           "device_free_after_online": by[k]["memory"]["after_online"]["device_free_gib"],
                           "device_total": by[k]["memory"]["after_online"]["device_total_gib"],
                           "pre_encoded_diagonals_gib": by[k]["setup"]["gpu_encoded_gib"],
                           "pre_encoded_diagonals": by[k]["setup"]["diagonals_gpu_encoded"]} for k in LAYERS},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "ckks")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out_path = args.out or args.dir / "batched_summary_h100.json"
    modes: dict[str, dict[str, Any]] = {}
    inputs = {}
    for mode, suffix in (("pre_encoded", ""), ("just_in_time", "_jit")):
        rows = {}
        for path in sorted(args.dir.glob(f"receipt_cheddar_batched_b*{suffix}.json")):
            stem = path.stem.removeprefix("receipt_cheddar_batched_b")
            if not stem.removesuffix(suffix).isdigit():
                continue
            receipt = json.loads(path.read_text())
            rows[receipt["lanes"]] = summarize(receipt)
            inputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not rows:
            continue
        base = rows.get(1)
        for row in rows.values():
            if base:
                row["speedup_vs_b1_same_run"] = base["s_per_token_amortized"] / row["s_per_token_amortized"]
                row["speedup_vs_b1_same_run_with_refresh"] = (base["s_per_token_amortized_with_refresh"]
                                                              / row["s_per_token_amortized_with_refresh"])
                row["per_layer_speedup_per_user_vs_b1"] = {k: base["per_layer_s_per_user"][k] / row["per_layer_s_per_user"][k]
                                                           for k in LAYERS}
        modes[mode] = {str(b): rows[b] for b in sorted(rows)}
    jit = modes.get("just_in_time", {})
    if "1" in jit:
        # The measured 42-layer B = 1 run (23.17 s) also encodes every diagonal just in time; scale it by the batched
        # per-layer sums' ratio to B = 1's in the same container. A PROJECTION, not a measured batched 42-layer run.
        for row in jit.values():
            ratio = row["s_per_token_amortized"] / jit["1"]["s_per_token_amortized"]
            ratio_r = row["s_per_token_amortized_with_refresh"] / jit["1"]["s_per_token_amortized_with_refresh"]
            row["projected_42_layer_run"] = {
                "label": "PROJECTION: the measured B = 1 P3 42-layer run (23.17 s/token, 24.44 with refresh) times this "
                         "B's just-in-time per-layer sum over B = 1's",
                "s_per_token": REFERENCE["p3_measured_42_layer_s_per_token"] * ratio,
                "tok_per_s": 1 / (REFERENCE["p3_measured_42_layer_s_per_token"] * ratio),
                "s_per_token_with_refresh": REFERENCE["p3_measured_42_layer_with_refresh_s_per_token"] * ratio_r,
                "tok_per_s_with_refresh": 1 / (REFERENCE["p3_measured_42_layer_with_refresh_s_per_token"] * ratio_r),
            }
    summary = {
        "label": "ARITHMETIC SUMS of measured per-layer batch latencies on one H100 (Cheddar, h=192, hoisted): "
                 "21 x Mamba-2 (layer 0) + 17 x MLP (layer 1) + 4 x staged P3 attention (layer 12, decode at context "
                 "26); s/token amortized = s per batch / B. Not a measured batched 42-layer run",
        "layer_counts": LAYERS,
        "reference_b1_cheddar_d2159e6c": REFERENCE,
        "modes": modes,
        "inputs": inputs,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    for mode, rows in modes.items():
        print(mode)
        for b, r in rows.items():
            print(f"  B={b}: per layer s/batch mamba {r['per_layer_s_per_batch']['mamba']:.3f} mlp "
                  f"{r['per_layer_s_per_batch']['mlp']:.3f} attn {r['per_layer_s_per_batch']['attention']:.3f} | "
                  f"42L {r['sum_42_layers_s_per_batch']:.2f} s/batch, {r['s_per_token_amortized']:.2f} s/token, "
                  f"{r['aggregate_tok_per_s']:.4f} tok/s | with refresh {r['s_per_token_amortized_with_refresh']:.2f} "
                  f"s/token | worst lane {r['worst_lane_output_error']['max_abs_error']:.2e} "
                  f"(rel {r['worst_lane_output_error']['relative_l2_error']:.2e}) passed={r['all_lanes_passed']}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
