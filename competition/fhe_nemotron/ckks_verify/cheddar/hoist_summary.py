"""Write results/ckks/gpu_summary_cheddar_hoisted.json from the Cheddar receipts of the hoisting round, next to
c00d8a8d's Cheddar receipts and HEonGPU's.

	uvx --with numpy python competition/fhe_nemotron/ckks_verify/cheddar/hoist_summary.py

It adds four sections to summarize-gpu's output (per-config 42-layer sums and measured stacks). hoisting_ab holds the
block phases of the A/B runs, which ran in order in one container. p3_composed_sum is the P3 per-layer sum. p3_42layer
is the measured P3 run on each library, with and without the SSM state refresh. primitives holds the hoisted-rotation
bench.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
RESULTS = PKG / "results" / "ckks"
sys.path.insert(0, str(PKG))
from verify_ckks_blocks import NEMOTRON_LAYER_COUNTS, summarize_gpu  # noqa: E402

AB_RUNS = ["nohoist", "hoisted", "nohoist2", "hoisted2"]  # the order they ran in, one container
CONFIGS = {
    "heongpu_p2": ("receipt_final-p2-blocks-gpu.json", "648e533c"),
    "cheddar_p2_h192": ("receipt_cheddar-p2-blocks-h192-gpu.json", "c00d8a8d"),
    **{f"cheddar_p2_h192_{run}": (f"receipt_cheddar-p2-blocks-h192-{run}.json", "fhe/ws5-cheddar hoisting commit")
       for run in AB_RUNS},
}
STACKS = {
    "heongpu_p2": "receipt_final-p2-stack-gpu.json",
    "cheddar_p2_h192": "receipt_cheddar-p2-stack-h192-gpu.json",
    "cheddar_p2_h192_hoisted": "receipt_cheddar-p2-stack-h192-hoisted.json",
    "cheddar_p2_h192_nohoist": "receipt_cheddar-p2-stack-h192-nohoist.json",
}
P3_ATTN = "receipt_cheddar-p3-attn-hoisted.json"
P3_42 = {"heongpu": "receipt_final-p3-42layer-gpu.json", "cheddar_hoisted": "receipt_cheddar-hoisted-p3-gpu.json"}
BENCH = "cheddar_primitives_hoisted_h100.json"
PHASES = {"mamba": ["norm_in_proj_ms", "out_ms", "act_ms", "scan_ms"], "attention": ["project_ms", "finalize_ms", "pairs_ms"]}
HOISTED_PHASES = {"mamba": ["norm_in_proj_ms", "out_ms"], "attention": ["project_ms", "finalize_ms"]}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def block_phases(receipt: dict) -> dict:
    out = {}
    for b in receipt["blocks"]:
        on = b["gpu"]["online"]
        out[b["block_type"]] = {
            "online_ms": on["eval_ms"],
            "online_repeats_ms": b["gpu"].get("online_repeats", {}).get("eval_ms"),
            "rotations": on["ops"]["rotations"],
            "phases_ms": {k: on["phases"][k] for k in PHASES.get(b["block_type"], []) if k in on["phases"]},
            "max_abs_error": b["errors_vs_pytorch_student"]["max_abs_error"],
            "relative_l2_error": b["errors_vs_pytorch_student"]["relative_l2_error"],
            "hoisted_rotations": receipt["backend"]["details"]["hoisted_rotations"],
        }
    return out


def hoisting_ab() -> dict:
    runs = {run: block_phases(load(CONFIGS[f"cheddar_p2_h192_{run}"][0])) for run in AB_RUNS}
    deltas = {}
    for kind, names in HOISTED_PHASES.items():
        for name in names:
            side = {h: [runs[r][kind]["phases_ms"][name] for r in AB_RUNS if r.startswith(h)] for h in ("nohoist", "hoisted")}
            deltas[f"{kind}.{name}"] = {**side, "mean_saved_ms": statistics.mean(side["nohoist"]) - statistics.mean(side["hoisted"])}
    return {
        "label": "MEASURED: P2 blocks 0, 1, 12, h192 chain; the four runs ran in this order in one H100 container, each its "
                 "own process (CHEDDAR_HOIST=0 or 1); phases are the last of 3 online repeats",
        "runs": runs,
        "hoisted_phase_deltas": deltas,
        "note": "Hoisting changes only the baby-step rotations of a matvec (Mamba norm_in_proj and out, attention project "
                "and finalize, all of the MLP). Mamba act_ms and the MLP vary by up to 54 ms between processes with "
                "identical op counts (host-side Chebyshev coefficient work), more than hoisting saves, so block totals "
                "do not resolve it.",
    }


def p3_composed_sum(summary: dict) -> dict:
    attn = load(P3_ATTN)["blocks"][0]
    attn_s = attn["gpu"]["online"]["eval_ms"] / 1000
    n = NEMOTRON_LAYER_COUNTS
    out = {"label": "ARITHMETIC SUM: 21 x Mamba + 17 x MLP from the P2 block runs (layers 0-11 have the same circuit in P2 "
                    "and P3) + 4 x the P3 staged-attention block (layer 12); not a measured 42-layer run",
           "p3_attention_online_s": attn_s,
           "p3_attention_errors": {k: attn["errors_vs_pytorch_student"][k] for k in ("max_abs_error", "relative_l2_error")},
           "per_run": {}}
    for run in AB_RUNS:
        c = summary["configs"][f"cheddar_p2_h192_{run}"]
        online = n["mamba"] * c["per_layer"]["mamba"]["online_s"] + n["mlp"] * c["per_layer"]["mlp"]["online_s"] + n["attention"] * attn_s
        refresh = c["sum_42_layers"]["mamba_state_refresh_s_per_token"]
        out["per_run"][run] = {"online_s_per_token": online, "online_s_per_token_incl_state_refresh": online + refresh,
                               "tokens_per_s": 1 / online, "tokens_per_s_incl_state_refresh": 1 / (online + refresh)}
    return out


def p3_42layer() -> dict:
    out = {"label": "MEASURED: one encrypted token through all 42 P3 layers on one H100, never decrypted between layers; "
                    "every weight diagonal encoded just in time (--cache-gb 0); online is the last of 2 repeats"}
    for lib, name in P3_42.items():
        st = load(name)["stack"]
        gated = [r["levels_left_before"] for layer in st["layers"] if layer["block_type"] == "mamba"
                 for r in layer["gpu"]["online"]["refreshes"] if r["site"].endswith(":gated")]
        tokens = min(gated) + 1
        online, event = st["online_total_s"], st["state_refresh"]["total_s"]
        by_type: dict[str, dict[str, float]] = {}
        for layer in st["layers"]:
            on = layer["gpu"]["online"]
            t = by_type.setdefault(layer["block_type"], {"layers": 0, "eval_s": 0, "jit_encode_s": 0, "mac_s": 0, "bootstrap_s": 0})
            t["layers"] += 1
            t["eval_s"] += on["eval_ms"] / 1000
            t["jit_encode_s"] += on["jit"]["encode_ms"] / 1000
            t["mac_s"] += on["jit"]["mac_ms"] / 1000
            t["bootstrap_s"] += on["ops"]["bootstrap_ms"] / 1000
        nt = st["next_token"]
        out[lib] = {
            "receipt": name,
            "online_s_per_token": online, "online_repeats_s": st["online_repeats_total_s"], "tokens_per_s": 1 / online,
            "state_refresh_event_s": event, "state_refresh_bootstraps": st["state_refresh"]["bootstraps"],
            "tokens_per_state_refresh": tokens,
            "online_s_per_token_incl_state_refresh": online + event / tokens,
            "tokens_per_s_incl_state_refresh": 1 / (online + event / tokens),
            "bootstraps_per_token": st["bootstraps"],
            "jit_diagonal_encodes": st["online_diagonal_encodes"],
            "by_type": by_type,
            "layers_passed": st["layers_passed"],
            "final_layer_errors": {k: st["layers"][-1]["errors_vs_pytorch_student"][k] for k in ("max_abs_error", "relative_l2_error")},
            "next_token": {"top1_agree": nt["top1"]["agree"], "decrypted": nt["top1"]["decrypted_token"],
                           "top5_same_order": nt["top5"]["same_order"]},
        }
    return out


def primitives() -> dict:
    bench = load(BENCH)
    p = bench["presets"][0]
    return {"params": p["params"], "nvidia_smi": bench["nvidia_smi"], "rotate_ms": p["primitives"]["rotate_ms"],
            "hoist_check_word_mismatches": p["primitives"]["hoist_check_word_mismatches"],
            "baby_steps_31": p["primitives"]["baby_steps_31"]}


def main() -> None:
    summary = summarize_gpu({k: load(v[0]) for k, v in CONFIGS.items()}, {k: load(v) for k, v in STACKS.items()},
                            "heongpu_p2")
    summary["commits"] = {k: v[1] for k, v in CONFIGS.items()}
    summary["hoisting_ab"] = hoisting_ab()
    summary["p3_composed_sum"] = p3_composed_sum(summary)
    summary["p3_42layer"] = p3_42layer()
    summary["primitives"] = primitives()
    out = RESULTS / "gpu_summary_cheddar_hoisted.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    for label, row in summary["speedup_table"].items():
        print(f"{label:28s} {row['online_s_per_token']:6.2f} s/token, {row['online_s_per_token_incl_state_refresh']:6.2f} "
              f"with refresh, {row['speedup_vs_baseline']:.2f}x")
    for run, row in summary["p3_composed_sum"]["per_run"].items():
        print(f"p3 composed {run:9s} {row['online_s_per_token']:6.2f} s/token, {row['online_s_per_token_incl_state_refresh']:6.2f} with refresh")
    for lib in P3_42:
        r = summary["p3_42layer"][lib]
        print(f"p3 42-layer {lib:16s} {r['online_s_per_token']:6.2f} s/token ({r['tokens_per_s']:.4f} tok/s), "
              f"{r['online_s_per_token_incl_state_refresh']:6.2f} with refresh ({r['tokens_per_s_incl_state_refresh']:.4f} tok/s)")
    print(json.dumps(summary["hoisting_ab"]["hoisted_phase_deltas"], indent=1))


if __name__ == "__main__":
    main()
