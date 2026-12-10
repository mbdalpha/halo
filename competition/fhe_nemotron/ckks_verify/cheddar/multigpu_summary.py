"""Write results/ckks/multigpu_summary_h100.json from the multi-GPU Cheddar receipts: 1x, 4x and 8x H100 of one NVLink
node, per-layer sums (P2, P3) and the measured 42-layer P3 run, with and without the SSM state refresh.

	python3 competition/fhe_nemotron/ckks_verify/cheddar/multigpu_summary.py

Stdlib only. Per-layer sums are 21 Mamba + 17 MLP + 4 attention block latencies (every diagonal pre-encoded, the
recorded online pass of each block run); P2 takes the P2 attention block, P3 the P3 staged attention block. A state
refresh event (one Mamba layer's 30 SSM state ciphertexts) serves gated-refresh levels + 1 tokens, as summarize-gpu
counts it. The 42-layer breakdown sums the per-layer wall-clock phases on GPU 0 (matvec_ms is the wall time inside
matvecs, joins and copies included; bootstrap_ms the bootstraps; scan_ms the sharded Mamba scan) and the device time
of each rank's just-in-time encodes and fused products. amdahl splits that wall time into the part the GPUs share
(matvecs and the Mamba scan) and the part GPU 0 runs alone (bootstraps and everything else).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "ckks"
LAYERS = {"mamba": 21, "mlp": 17, "attention": 4}
DAY1_S_PER_TOKEN = 129.3

# gpus -> receipts; None where that configuration was not run.
RUNS = {
    "1x_h100_d2159e6c": {
        "gpus": 1,
        "source": "fhe/ws5-cheddar d2159e6c (one H100 container): the hoisted Cheddar receipts",
        "p2_blocks": "receipt_cheddar-p2-blocks-h192-hoisted.json",
        "p3_attention": "receipt_cheddar-p3-attn-hoisted.json",
        "p3_42layer": "receipt_cheddar-hoisted-p3-gpu.json",
    },
    "1x_h100_this_branch": {
        "gpus": 1,
        "source": "this branch, one GPU: the blocks with WS5_GPUS=1 in the 4x H100 container (run before the 4x "
                  "variant, same container), the 42-layer run in a 1x H100 container (gpu=H100!, --cache-gb 0, one "
                  "online pass)",
        "p2_blocks": "receipt_cheddar-mg-4xh100-p2-blocks-g1.json",
        "p3_attention": "receipt_cheddar-mg-4xh100-p3-attn-g1.json",
        "p3_42layer": "receipt_cheddar_multigpu_1xh100.json",
    },
    "4x_h100": {
        "gpus": 4,
        "source": "this branch, 4x H100 SXM (one node, NVLink; gpu=H100!:4); the 42-layer run encodes every diagonal "
                  "just in time (--cache-gb 0, as the 1x run), one online pass",
        "p2_blocks": "receipt_cheddar-mg-4xh100-p2-blocks-g4.json",
        "p3_attention": "receipt_cheddar-mg-4xh100-p3-attn-g4.json",
        "p3_42layer": "receipt_cheddar_multigpu_4xh100.json",
    },
    "4x_h200_modal_upgrade": {
        "gpus": 4,
        "source": "this branch: a gpu=H100:4 request that Modal filled with 4x H200 (141 GB, faster HBM); kept as a "
                  "labelled H200 point, not an H100 one. Diagonals pre-encoded on each GPU within its memory "
                  "(--reserve-gb 16), two online passes",
        "p2_blocks": None,
        "p3_attention": None,
        "p3_42layer": "receipt_cheddar_multigpu_4xh200.json",
    },
    "8x_h100": {
        "gpus": 8,
        "source": "this branch, 8x H100 SXM (one node, NVLink; gpu=H100!:8); the 42-layer run encodes every diagonal "
                  "just in time (--cache-gb 0, as the 1x run), one online pass",
        "p2_blocks": "receipt_cheddar-mg-8xh100-p2-blocks.json",
        "p3_attention": "receipt_cheddar-mg-8xh100-p3-attn.json",
        "p3_42layer": "receipt_cheddar_multigpu_8xh100.json",
    },
}


def load(name: str | None) -> dict | None:
    path = RESULTS / name if name else None
    return json.loads(path.read_text()) if path and path.exists() else None


def tokens_per_refresh(mamba_online: dict) -> int:
    gated = next(r for r in mamba_online["refreshes"] if r["site"].endswith(":gated"))
    return gated["levels_left_before"] + 1


def block(receipt: dict, kind: str) -> dict:
    b = next(b for b in receipt["blocks"] if b["block_type"] == kind)
    on = b["gpu"]["online"]
    out = {
        "block_name": b["block_name"],
        "online_s": on["eval_ms"] / 1000,
        "online_repeats_s": [ms / 1000 for ms in b["gpu"]["online_repeats"]["eval_ms"]],
        "matvec_s": on["ops"].get("matvec_ms", 0) / 1000 if "matvec_ms" in on["ops"] else None,
        "bootstrap_s": on["ops"]["bootstrap_ms"] / 1000,
        "max_abs_error": b["errors_vs_pytorch_student"]["max_abs_error"],
        "relative_l2_error": b["errors_vs_pytorch_student"]["relative_l2_error"],
        "passed": b["passed"],
        "phases_ms": {k: v for k, v in on.get("phases", {}).items() if k.endswith("_ms")},
    }
    if kind == "mamba":
        sr = on["state_refresh"]
        out["state_refresh_event_s"] = sr["ms"] / 1000
        out["tokens_per_refresh"] = tokens_per_refresh(on)
    return out


def per_layer(p2: dict | None, p3: dict | None) -> dict | None:
    if not p2:
        return None
    m, mlp, a2 = block(p2, "mamba"), block(p2, "mlp"), block(p2, "attention")
    a3 = block(p3, "attention") if p3 else None
    refresh = LAYERS["mamba"] * m["state_refresh_event_s"] / m["tokens_per_refresh"]
    out = {"mamba": m, "mlp": mlp, "p2_attention": a2, "p3_attention": a3,
           "state_refresh_s_per_token": refresh}
    for name, attn in (("p2", a2), ("p3", a3)):
        if attn is None:
            continue
        s = LAYERS["mamba"] * m["online_s"] + LAYERS["mlp"] * mlp["online_s"] + LAYERS["attention"] * attn["online_s"]
        out[f"{name}_sum"] = {"s_per_token": s, "tok_per_s": 1 / s, "s_per_token_with_refresh": s + refresh,
                              "tok_per_s_with_refresh": 1 / (s + refresh)}
    return out


def stack(receipt: dict | None) -> dict | None:
    if not receipt:
        return None
    st = receipt["stack"]
    layers = st["layers"]
    tokens = tokens_per_refresh(layers[0]["gpu"]["online"])
    refresh = st["state_refresh"]["total_s"] / tokens
    online = st["online_total_s"]
    phase = {"eval_s": 0.0, "matvec_s": 0.0, "bootstrap_s": 0.0, "scan_s": 0.0, "transfer_device_s": 0.0}
    ranks: dict[int, dict] = {}
    measured_matvec = all("matvec_ms" in layer["gpu"]["online"]["ops"] for layer in layers)
    for layer in layers:
        on = layer["gpu"]["online"]
        phase["eval_s"] += on["eval_ms"] / 1000
        phase["matvec_s"] += on["ops"].get("matvec_ms", 0) / 1000
        phase["bootstrap_s"] += on["ops"]["bootstrap_ms"] / 1000
        phase["scan_s"] += on.get("phases", {}).get("scan_ms", 0) / 1000
        phase["transfer_device_s"] += on["ops"].get("transfer_ms", 0) / 1000
        for rk in on.get("ranks", [{"rank": 0, "jit": on["jit"], "ops": on["ops"]}]):
            r = ranks.setdefault(rk["rank"], {"jit_encode_s": 0.0, "jit_mac_s": 0.0, "diagonal_encodes": 0,
                                              "cached_pt_muls": 0, "rotations": 0, "transfer_s": 0.0,
                                              "transfer_bytes": 0.0})
            r["jit_encode_s"] += rk["jit"]["encode_ms"] / 1000
            r["jit_mac_s"] += rk["jit"]["mac_ms"] / 1000
            r["diagonal_encodes"] += rk["ops"]["diagonal_encodes"]
            r["cached_pt_muls"] += rk["ops"]["cached_pt_muls"]
            r["rotations"] += rk["ops"]["rotations"]
            r["transfer_s"] += rk["ops"].get("transfer_ms", 0) / 1000
            r["transfer_bytes"] += rk["ops"].get("transfer_bytes", 0)
    phase["other_s"] = (phase["eval_s"] - phase["matvec_s"] - phase["bootstrap_s"] - phase["scan_s"]
                        if measured_matvec else None)
    if not measured_matvec:
        phase["matvec_s"] = None
    nt = st.get("next_token", {})
    run = st["run"]
    setups = [run["setup"]] + run["setup"].get("peers", [])
    return {
        "online_s_per_token": online,
        "tok_per_s": 1 / online,
        "online_repeats_s": st["online_repeats_total_s"],
        "state_refresh_event_total_s": st["state_refresh"]["total_s"],
        "tokens_per_refresh": tokens,
        "state_refresh_s_per_token": refresh,
        "s_per_token_with_refresh": online + refresh,
        "tok_per_s_with_refresh": 1 / (online + refresh),
        "bootstraps": st["bootstraps"],
        "phases_on_gpu0_s": phase,
        "ranks": {str(k): v for k, v in sorted(ranks.items())},
        "pre_encoded": {"diagonals_gpu_encoded": sum(s.get("diagonals_gpu_encoded", 0) for s in setups),
                        "gib": sum(s.get("gpu_encoded_gib", 0) for s in setups),
                        "budget_gib_per_gpu": [s.get("budget_gib") for s in setups],
                        "online_diagonal_encodes": st["online_diagonal_encodes"],
                        "footprint": run.get("diagonal_footprint")},
        "layers_passed": st["layers_passed"],
        "final_layer_errors": layers[-1]["errors_vs_pytorch_student"],
        "next_token": {"top1": nt.get("top1"), "top5": nt.get("top5"),
                       "kl_pytorch_to_decrypted": nt.get("kl_pytorch_to_decrypted")},
        "multi_gpu": {k: receipt["multi_gpu"][k] for k in ("gpus", "peer_links", "peer_check", "shard_check",
                                                            "peers_ms") if k in receipt.get("multi_gpu", {})},
        "host_runner": receipt["host"].get("runner"),
    }


def amdahl(runs: dict) -> dict:
    """The 42-layer runs' GPU-0 wall time split into the shared part (matvecs, the Mamba scan) and GPU 0's own
    (bootstraps and the rest: norms, activations, attention stages, extracts), with the state refresh per token apart.
    The ideal rows keep the one-GPU serial part and divide the one-GPU shared part by G."""
    out = {}
    for name, r in runs.items():
        st = r["p3_42layer"]
        if not st or st["phases_on_gpu0_s"]["matvec_s"] is None:
            continue
        ph = st["phases_on_gpu0_s"]
        out[name] = {"gpus": r["gpus"], "shared_s": ph["matvec_s"] + ph["scan_s"], "matvec_s": ph["matvec_s"],
                     "scan_s": ph["scan_s"], "gpu0_only_s": ph["bootstrap_s"] + ph["other_s"],
                     "bootstrap_s": ph["bootstrap_s"], "other_s": ph["other_s"],
                     "state_refresh_s_per_token": st["state_refresh_s_per_token"]}
    one = out.get("1x_h100_this_branch")
    if one:
        for a in out.values():
            g = a["gpus"]
            a["ideal_s_with_1x_serial"] = one["gpu0_only_s"] + one["shared_s"] / g
            a["shared_speedup_vs_1x"] = one["shared_s"] / a["shared_s"]
            a["shared_efficiency"] = a["shared_speedup_vs_1x"] / g
            a["gpu0_only_vs_1x_s"] = a["gpu0_only_s"] - one["gpu0_only_s"]
        out["serial_fraction_1x"] = one["gpu0_only_s"] / (one["gpu0_only_s"] + one["shared_s"])
        out["limit_s_infinite_gpus"] = one["gpu0_only_s"]
    return out


def main() -> int:
    out: dict = {"layer_counts": LAYERS, "day1_s_per_token": DAY1_S_PER_TOKEN, "runs": {}}
    for name, spec in RUNS.items():
        p2, p3, l42 = load(spec["p2_blocks"]), load(spec["p3_attention"]), load(spec["p3_42layer"])
        if not (p2 or l42):
            continue
        out["runs"][name] = {"gpus": spec["gpus"], "source": spec["source"],
                             "receipts": {k: spec[k] for k in ("p2_blocks", "p3_attention", "p3_42layer")
                                          if load(spec[k])},
                             "per_layer": per_layer(p2, p3), "p3_42layer": stack(l42)}
    base = out["runs"]["1x_h100_d2159e6c"]
    same = out["runs"]["1x_h100_this_branch"]
    table = []
    for name, r in out["runs"].items():
        row = {"run": name, "gpus": r["gpus"]}
        pl, st = r["per_layer"], r["p3_42layer"]
        for key, src in (("p2_sum", pl and pl.get("p2_sum")), ("p3_sum", pl and pl.get("p3_sum"))):
            if src:
                row[f"{key}_s"] = src["s_per_token"]
                row[f"{key}_with_refresh_s"] = src["s_per_token_with_refresh"]
        if st:
            row["p3_42layer_s"] = st["online_s_per_token"]
            row["p3_42layer_with_refresh_s"] = st["s_per_token_with_refresh"]
            row["p3_42layer_tok_per_s"] = st["tok_per_s"]
            row["speedup_vs_day1"] = DAY1_S_PER_TOKEN / st["online_s_per_token"]
            row["speedup_vs_1x_42layer"] = base["p3_42layer"]["online_s_per_token"] / st["online_s_per_token"]
            row["speedup_vs_1x_42layer_with_refresh"] = (base["p3_42layer"]["s_per_token_with_refresh"]
                                                         / st["s_per_token_with_refresh"])
            row["scaling_efficiency_42layer"] = row["speedup_vs_1x_42layer"] / r["gpus"]
            row["speedup_vs_1x_this_branch_42layer"] = (same["p3_42layer"]["online_s_per_token"]
                                                        / st["online_s_per_token"])
            row["speedup_vs_1x_this_branch_42layer_with_refresh"] = (same["p3_42layer"]["s_per_token_with_refresh"]
                                                                     / st["s_per_token_with_refresh"])
        if pl and pl.get("p2_sum"):
            row["speedup_vs_1x_p2_sum"] = base["per_layer"]["p2_sum"]["s_per_token"] / pl["p2_sum"]["s_per_token"]
            row["speedup_vs_1x_same_container_p2_sum"] = (same["per_layer"]["p2_sum"]["s_per_token"]
                                                          / pl["p2_sum"]["s_per_token"])
            row["speedup_vs_1x_same_container_p3_sum"] = (same["per_layer"]["p3_sum"]["s_per_token"]
                                                          / pl["p3_sum"]["s_per_token"])
        table.append(row)
    out["table"] = table
    out["amdahl"] = amdahl(out["runs"])
    path = RESULTS / "multigpu_summary_h100.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for row in table:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
