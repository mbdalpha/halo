"""Markdown tables and headline numbers from a ws5_gpu_verify stack receipt (stdlib only).

    python competition/fhe_nemotron/ckks_verify/gpu/stack_table.py results/ckks/receipt_<tag>.json \
        [--exact results/ckks/receipt_<tag>-plaintext.json] [--noise results/ckks/receipt_<tag>-noise.json]

Prints the per-layer table (latency, bootstraps, just-in-time diagonals, errors against the PyTorch student, and the
same layer's error in the plaintext stand-in runs given), then the run's totals and its next-token comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _rel(receipt: dict[str, Any] | None) -> dict[int, float]:
    if receipt is None:
        return {}
    return {b["layer_index"]: b["errors_vs_pytorch_student"]["relative_l2_error"] for b in receipt["stack"]["layers"]}


def table(gpu: dict[str, Any], exact: dict[str, Any] | None, noise: dict[str, Any] | None) -> str:
    rel_exact, rel_noise = _rel(exact), _rel(noise)
    head = ["Layer", "Type", "eval s", "bootstraps", "JIT diagonals", "JIT encode + MAC ms", "max abs", "ref max abs",
            "rel L2 (H100)"]
    head += ["rel L2 (exact stand-in)"] if exact else []
    head += ["rel L2 (noise stand-in)"] if noise else []
    head += ["passes"]
    rows = ["| " + " | ".join(head) + " |", "| " + " | ".join(["--:", ":--"] + ["--:"] * (len(head) - 3) + [":--"]) + " |"]
    for b in gpu["stack"]["layers"]:
        on, e, i = b["gpu"]["online"], b["errors_vs_pytorch_student"], b["layer_index"]
        cells = [str(i), b["block_type"], f"{on['eval_ms'] / 1000:.2f}", str(on["ops"]["bootstraps"]),
                 str(on["ops"]["diagonal_encodes"]), f"{on['jit']['encode_ms']:.0f} + {on['jit']['mac_ms']:.0f}",
                 f"{e['max_abs_error']:.2e}", f"{e['ref_max_abs']:.3g}", f"{e['relative_l2_error']:.2e}"]
        cells += [f"{rel_exact[i]:.2e}"] if exact else []
        cells += [f"{rel_noise[i]:.2e}"] if noise else []
        cells += ["yes" if b["passed"] else "no"]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def summary(gpu: dict[str, Any]) -> dict[str, Any]:
    st = gpu["stack"]
    layers = st["layers"]
    by_type: dict[str, list[float]] = {}
    for b in layers:
        by_type.setdefault(b["block_type"], []).append(b["gpu"]["online"]["eval_ms"] / 1000)
    run = st.get("run", {})
    mem = run.get("memory", {})
    nt = st.get("next_token", {})
    return {
        "online_total_s": st["online_total_s"],
        "online_repeats_total_s": st["online_repeats_total_s"],
        "bootstraps": st["bootstraps"],
        "state_refresh": st["state_refresh"],
        "per_type_mean_s": {k: sum(v) / len(v) for k, v in by_type.items()},
        "per_type_count": {k: len(v) for k, v in by_type.items()},
        "layers_passed": st["layers_passed"],
        "final_layer_errors": layers[-1]["errors_vs_pytorch_student"],
        "pool_peak_in_use_gib": mem.get("pool_peak_in_use_gib"),
        "weights_device_gib": mem.get("weights_device_gib"),
        "jit_scratch_gib": mem.get("jit_scratch_gib"),
        "device_after_online": mem.get("after_online"),
        "next_token": {k: nt.get(k) for k in ("top1", "top5", "kl_pytorch_to_decrypted", "top1_logit_margin_pytorch",
                                              "decrypted_top1_agrees_with", "logits_errors")},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("receipt", type=Path)
    p.add_argument("--exact", type=Path, default=None, help="exact-arithmetic stand-in receipt of the same fixtures")
    p.add_argument("--noise", type=Path, default=None, help="noise-model stand-in receipt of the same fixtures")
    a = p.parse_args()
    load = lambda path: json.loads(path.read_text()) if path else None  # noqa: E731
    gpu = load(a.receipt)
    print(table(gpu, load(a.exact), load(a.noise)))
    print()
    print(json.dumps(summary(gpu), indent=1))


if __name__ == "__main__":
    main()
