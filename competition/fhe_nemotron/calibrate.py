"""Fit a calibrated ``FHECircuitConfig`` per preset from an activation profile written by ``profile_activations.py``.

    python competition/fhe_nemotron/calibrate.py <profile.json> --out-dir <dir> [--presets strict medium relaxed]

Every polynomial domain is the profile's ``[q_lo, q_hi]`` quantile range of that op's input, widened by ``margin``.
Needs no model: the profile carries each layer's geometry, ``A_log`` and ``time_step_limit``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from competition.fhe_nemotron.schema import (
    PRESETS,
    ActPolyConfig,
    AttentionPolyConfig,
    FHECircuitConfig,
    GroupNormPolyConfig,
    LayerPolyConfig,
    MambaDecayPolyConfig,
    NormPolyConfig,
    _np_inv,
    _np_relu2,
    _np_rsqrt,
    _np_silu,
    fit_attention_exp_chebyshev,
    fit_chebyshev_1d,
    fit_mamba_decay_chebyshev,
)


def _range(stats: dict, coverage: str, margin: float) -> tuple[float, float]:
    """``[lo, hi]`` of a quantile record at ``coverage`` (``"minmax"`` or a quantile key), widened by ``margin``
    of its width on each side."""
    if coverage == "minmax":
        lo, hi = stats["min"], stats["max"]
    else:
        lo, hi = stats["q"][f"lo_{coverage}"], stats["q"][f"hi_{coverage}"]
    pad = margin * (hi - lo)
    return float(lo - pad), float(hi + pad)


def _positive_range(stats: dict, coverage: str, margin: float) -> tuple[float, float]:
    """A multiplicative ``[lo / (1 + margin), hi * (1 + margin)]`` range for a strictly positive input (variances,
    softmax denominators), whose spread is a ratio rather than a width."""
    lo, hi = (stats["min"], stats["max"]) if coverage == "minmax" else (
        stats["q"][f"lo_{coverage}"], stats["q"][f"hi_{coverage}"])
    return float(lo) / (1.0 + margin), float(hi) * (1.0 + margin)


def _bound(stats: dict, coverage: str, margin: float) -> float:
    lo, hi = _range(stats, coverage, 0.0)
    return float(max(abs(lo), abs(hi)) * (1.0 + margin))


def _norm(stats: dict, deg: int, coverage: str, margin: float) -> NormPolyConfig:
    lo, hi = _positive_range(stats, coverage, margin)
    return NormPolyConfig(deg=deg, v_min=lo, v_max=hi, cheb_coeffs=fit_chebyshev_1d(_np_rsqrt, lo, hi, deg))


def _act(stats: dict, fn, deg: int, coverage: str, margin: float) -> ActPolyConfig:
    bound = _bound(stats, coverage, margin)
    return ActPolyConfig(deg=deg, bound=bound, cheb_coeffs=fit_chebyshev_1d(fn, -bound, bound, deg))


def build_calibrated_config(
    profile: dict,
    preset: str,
    *,
    coverage: str = "1e-4",
    margin: float = 0.05,
    attn_mode: str = "bounded_poly_exp",
    mamba_decay_mode: str = "poly_selective",
) -> FHECircuitConfig:
    """One preset's circuit: degrees from ``PRESETS[preset]``, domains from ``profile``."""
    spec = PRESETS[preset]
    layers: dict[str, LayerPolyConfig] = {}
    for key, layer in profile["layers"].items():
        norm = _norm(layer["norm_v"], spec.norm_deg, coverage, margin)
        if layer["block_type"] == "mlp":
            layers[key] = LayerPolyConfig(
                block_type="mlp", norm=norm, relu2=_act(layer["relu2_x"], _np_relu2, spec.relu2_deg, coverage, margin)
            )
        elif layer["block_type"] == "mamba":
            groups = [_positive_range(g, coverage, margin) for g in layer["group_norm_v"]]
            u_ranges = [_range(h, coverage, margin) for h in layer["decay_u"]]
            lo_lim, hi_lim = layer["time_step_limit"]
            dt_limit = (max(lo_lim, 0.0), hi_lim if math.isfinite(hi_lim) else math.inf)
            if mamba_decay_mode == "poly_selective":
                dt_c, da_c = fit_mamba_decay_chebyshev(
                    np.asarray(layer["A_log"]), [r[0] for r in u_ranges], [r[1] for r in u_ranges],
                    spec.mamba_decay_deg, dt_limit=dt_limit,
                )
                decay = MambaDecayPolyConfig(
                    mode="poly_selective", deg=spec.mamba_decay_deg, u_min=[r[0] for r in u_ranges],
                    u_max=[r[1] for r in u_ranges], dt_cheb_coeffs=dt_c, dA_cheb_coeffs=da_c,
                )
            else:
                decay = MambaDecayPolyConfig(mode="static", deg=0)
            layers[key] = LayerPolyConfig(
                block_type="mamba",
                norm=norm,
                conv_silu=_act(layer["conv_silu_x"], _np_silu, spec.silu_deg, coverage, margin),
                gate_silu=_act(layer["gate_silu_x"], _np_silu, spec.silu_deg, coverage, margin),
                mamba_decay=decay,
                group_norm=GroupNormPolyConfig(
                    deg=spec.norm_deg,
                    v_min=[g[0] for g in groups],
                    v_max=[g[1] for g in groups],
                    cheb_coeffs=[fit_chebyshev_1d(_np_rsqrt, g[0], g[1], spec.norm_deg) for g in groups],
                ),
            )
        else:
            layers[key] = LayerPolyConfig(block_type="attention", norm=norm, attn=_attention(layer, spec, attn_mode,
                                                                                            coverage, margin))
    cfg = FHECircuitConfig(
        final_norm=_norm(profile["final_norm_v"], spec.norm_deg, coverage, margin),
        layers=layers,
        base_model=profile["model"],
        base_revision=profile["revision"],
        preset=preset,
        mamba_decay_mode=mamba_decay_mode,
        attn_mode=attn_mode,
    )
    cfg.refresh_summary()
    cfg.validate()
    return cfg


def _attention(layer: dict, spec, attn_mode: str, coverage: str, margin: float) -> AttentionPolyConfig:
    """Per head: the shift ``m`` is the head's high quantile of a query row's max logit, so ``s - m <= 0`` for nearly
    every allowed logit; the denominator range is ``exp(logsumexp - m)`` over the rows."""
    big_b = spec.attn_logit_range_B
    exp_deg = spec.power_relu2_deg if attn_mode == "power_relu2" else spec.attn_exp_deg
    exp_coeffs = fit_attention_exp_chebyshev(attn_mode, big_b, exp_deg)
    shifts, z_lo, z_hi, inv = [], [], [], []
    for head in layer["attn_heads"]:
        m = _range(head["row_max"], coverage, 0.0)[1]
        if attn_mode == "bounded_poly_exp":
            lse_lo, lse_hi = _range(head["row_lse"], coverage, 0.0)
            lo, hi = math.exp(lse_lo - m) / (1.0 + margin), math.exp(lse_hi - m) * (1.0 + margin)
        else:
            lo, hi = _positive_range(head["relu2_z"], coverage, margin)
        lo = max(lo, 1e-3)
        shifts.append(m)
        z_lo.append(lo)
        z_hi.append(hi)
        inv.append(fit_chebyshev_1d(_np_inv, lo, hi, spec.attn_inv_deg))
    return AttentionPolyConfig(
        mode=attn_mode, shift_m=shifts, logit_range_B=big_b, exp_deg=exp_deg, exp_cheb_coeffs=exp_coeffs,
        inv_deg=spec.attn_inv_deg, inv_sum_min=z_lo, inv_sum_max=z_hi, inv_cheb_coeffs=inv,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("profile", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--presets", nargs="+", default=list(PRESETS))
    parser.add_argument("--coverage", default="1e-4")
    parser.add_argument("--margin", type=float, default=0.05)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    for preset in args.presets:
        cfg = build_calibrated_config(profile, preset, coverage=args.coverage, margin=args.margin)
        path = cfg.save(args.out_dir / f"fhe_circuit_config_{preset}.json")
        print(json.dumps({"preset": preset, "path": str(path), **cfg.summary.to_dict()}))


if __name__ == "__main__":
    main()
