"""CKKS levels and refreshes per token of each gate circuit, from schema.compute_ckks_budget. A partial circuit
drops the depth of the op families it holds exact (they are not in the encrypted circuit at all)."""

import json
import math
import sys

from competition.fhe_nemotron.schema import FHECircuitConfig, compute_ckks_budget

# Budget fields each op family contributes (compute_ckks_budget's per-layer breakdown).
FAMILY_FIELDS = {
    "mlp": ("relu2",),
    "mamba_silu": ("conv_silu",),
    "attn": ("attn_exp", "attn_inv"),
    "norm": ("norm",),
    "mamba_norm": ("group_norm",),
    "mamba_decay": ("mamba_decay",),
}


def budget(path: str, exact_ops: tuple[str, ...]) -> dict:
    cfg = FHECircuitConfig.load(path)
    b = compute_ckks_budget(cfg)
    dropped = sum(
        layer.get(field, 0)
        for layer in b["per_layer"].values()
        for family in exact_ops
        for field in FAMILY_FIELDS[family]
    )
    if "norm" in exact_ops:
        dropped += b["final_norm_levels"]
    levels = b["total_ckks_levels"] - dropped
    return {
        "path": path,
        "preset": cfg.preset,
        "mamba_decay_mode": cfg.mamba_decay_mode,
        "plaintext_prefix_tokens": cfg.plaintext_prefix_tokens,
        "exact_ops": list(exact_ops),
        "full_circuit_levels": b["total_ckks_levels"],
        "full_circuit_refreshes_per_token": b["estimated_refreshes_per_token"],
        "levels_of_polynomial_ops_kept": levels,
        "refreshes_per_token_kept": math.ceil(levels / cfg.usable_levels_per_refresh),
    }


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path, _, exact = arg.partition(":")
        print(json.dumps(budget(path, tuple(op for op in exact.split(",") if op))))
