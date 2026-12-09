"""CKKS levels and refreshes per token of each gate circuit, from schema.compute_ckks_budget. A partial circuit
drops the depth of the op families it holds exact (they are not in the encrypted circuit at all).

    python ckks_budget.py <circuit.json>[:op,op] ...

Without ``:op,op`` the circuit's own ``exact_ops`` apply."""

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


def budget(path: str, exact_ops: tuple[str, ...] | None) -> dict:
    cfg = FHECircuitConfig.load(path)
    exact_ops = tuple(cfg.exact_ops) if exact_ops is None else exact_ops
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
        "attn_mode": cfg.attn_mode,
        "plaintext_prefix_tokens": cfg.plaintext_prefix_tokens,
        "exact_ops": list(exact_ops),
        "full_circuit_levels": b["total_ckks_levels"],
        "full_circuit_refreshes_per_token": b["estimated_refreshes_per_token"],
        "levels_of_polynomial_ops_kept": levels,
        "refreshes_per_token_kept": math.ceil(levels / cfg.usable_levels_per_refresh),
        "levels_by_block_type": b["levels_by_block_type"],
        "per_layer_example": {bt: next(v for v in b["per_layer"].values() if v["block_type"] == bt)
                              for bt in ("mamba", "mlp", "attention")},
    }


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path, sep, exact = arg.partition(":")
        print(json.dumps(budget(path, tuple(op for op in exact.split(",") if op) if sep else None)))
