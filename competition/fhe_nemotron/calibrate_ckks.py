"""Fit a calibrated ``fhe_circuit_config.json`` per preset from ``profile_activations.py`` telemetry.

    python competition/fhe_nemotron/calibrate_ckks.py activation_telemetry.json --out-dir <dir> \\
        [--presets strict medium relaxed] [--coverage 0.5] [--margin 0.1] [--target-var-ratio 6]

Every polynomial domain is the profiled input's ``[p_c, p_(100-c)]`` percentile range (``--coverage c``; ``0`` takes
min and max), widened by ``margin``: multiplicatively for a positive input (variances, softmax denominators), by a
fraction of the width for ``u``, and symmetrically for SiLU and ReLU^2 inputs. ``--target-var-ratio`` narrows each
norm's ``[v_min, v_max]`` to that ratio around the median variance, the training target ``L_var`` pulls towards.
Needs no model: the telemetry carries each Mamba layer's ``A_log`` and ``time_step_limit``.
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
    PresetSpec,
    _np_inv,
    _np_relu2,
    _np_rsqrt,
    _np_silu,
    fit_attention_exp_chebyshev,
    fit_chebyshev_1d,
    fit_mamba_decay_chebyshev,
    np_dt,
)


class Domains:
    """Turns percentile records into polynomial domains at one coverage and margin."""

    def __init__(
        self, coverage: str, margin: float, target_var_ratio: float | None, norm_coverage: str | None = None
    ) -> None:
        self.coverage = coverage
        self.norm_coverage = coverage if norm_coverage is None else norm_coverage
        self.margin = margin
        self.target_var_ratio = target_var_ratio

    def ends(self, stats: dict, coverage: str | None = None) -> tuple[float, float]:
        c = self.coverage if coverage is None else coverage
        if float(c) == 0.0:
            return float(stats["min"]), float(stats["max"])
        return float(stats["pct"][c]), float(stats["pct"][f"{100.0 - float(c):g}"])

    def positive(self, stats: dict, coverage: str | None = None) -> tuple[float, float]:
        lo, hi = self.ends(stats, coverage)
        return lo * (1.0 - self.margin), hi * (1.0 + self.margin)

    def variance(self, stats: dict) -> tuple[float, float]:
        lo, hi = self.positive(stats, self.norm_coverage)
        if self.target_var_ratio is None or hi / lo <= self.target_var_ratio:
            return lo, hi
        mid = float(stats["pct"]["50"])
        half = math.sqrt(self.target_var_ratio)
        return mid / half, mid * half

    def symmetric(self, stats: dict) -> float:
        lo, hi = self.ends(stats)
        return max(abs(lo), abs(hi)) * (1.0 + self.margin)

    def interval(self, stats: dict) -> tuple[float, float]:
        lo, hi = self.ends(stats)
        pad = self.margin * (hi - lo)
        return lo - pad, hi + pad


def _norm(stats: dict, deg: int, dom: Domains) -> NormPolyConfig:
    lo, hi = dom.variance(stats)
    return NormPolyConfig(deg=deg, v_min=lo, v_max=hi, cheb_coeffs=fit_chebyshev_1d(_np_rsqrt, lo, hi, deg))


def _act(stats: dict, fn, deg: int, dom: Domains) -> ActPolyConfig:
    bound = dom.symmetric(stats)
    return ActPolyConfig(deg=deg, bound=bound, cheb_coeffs=fit_chebyshev_1d(fn, -bound, bound, deg))


def _mamba_decay(layer: dict, spec: PresetSpec, mode: str, dom: Domains) -> MambaDecayPolyConfig:
    limit = tuple(layer["time_step_limit"])
    if mode == "static":
        a_vals = -np.exp(np.asarray(layer["A_log"], dtype=np.float64))
        dt = np_dt(np.asarray(layer["dt_bias"], dtype=np.float64), limit)
        return MambaDecayPolyConfig(mode="static", deg=0, static_dt=dt.tolist(), static_dA=np.exp(a_vals * dt).tolist())
    ranges = [dom.interval(h) for h in layer["decay_u"]]
    u_min, u_max = [r[0] for r in ranges], [r[1] for r in ranges]
    dt_c, da_c = fit_mamba_decay_chebyshev(
        np.asarray(layer["A_log"]), u_min, u_max, spec.mamba_decay_deg, dt_limit=limit
    )
    return MambaDecayPolyConfig(
        mode="poly_selective", deg=spec.mamba_decay_deg, u_min=u_min, u_max=u_max, dt_cheb_coeffs=dt_c,
        dA_cheb_coeffs=da_c,
    )


def _attention(layer: dict, spec: PresetSpec, mode: str, dom: Domains) -> AttentionPolyConfig:
    """Per head the shift ``m`` is the high end of the row-max range, so ``s - m <= 0`` for the covered rows, and the
    denominator range is ``exp(row_lse - m)`` over the covered rows."""
    if mode != "bounded_poly_exp":
        raise ValueError(f"attn_mode {mode!r} needs a denominator profile this telemetry does not record")
    big_b = spec.attn_logit_range_B
    shifts, z_lo, z_hi, inv = [], [], [], []
    for row_max, row_lse in zip(layer["row_max"], layer["row_lse"]):
        m = dom.ends(row_max)[1]
        lse_lo, lse_hi = dom.ends(row_lse)
        lo, hi = math.exp(lse_lo - m) * (1.0 - dom.margin), math.exp(lse_hi - m) * (1.0 + dom.margin)
        shifts.append(m)
        z_lo.append(lo)
        z_hi.append(hi)
        inv.append(fit_chebyshev_1d(_np_inv, lo, hi, spec.attn_inv_deg))
    return AttentionPolyConfig(
        mode=mode, shift_m=shifts, logit_range_B=big_b, exp_deg=spec.attn_exp_deg,
        exp_cheb_coeffs=fit_attention_exp_chebyshev(mode, big_b, spec.attn_exp_deg), inv_deg=spec.attn_inv_deg,
        inv_sum_min=z_lo, inv_sum_max=z_hi, inv_cheb_coeffs=inv,
    )


def build_calibrated_config(
    telemetry: dict,
    preset: str,
    *,
    coverage: str = "0.5",
    norm_coverage: str | None = None,
    margin: float = 0.1,
    target_var_ratio: float | None = None,
    mamba_decay_mode: str = "poly_selective",
    attn_mode: str = "bounded_poly_exp",
) -> FHECircuitConfig:
    """One preset's circuit: degrees from ``PRESETS[preset]``, domains from ``telemetry``."""
    spec = PRESETS[preset]
    dom = Domains(coverage, margin, target_var_ratio, norm_coverage)
    layers: dict[str, LayerPolyConfig] = {}
    for key, layer in telemetry["layers"].items():
        norm = _norm(layer["norm_v"], spec.norm_deg, dom)
        bt = layer["block_type"]
        if bt == "mlp":
            layers[key] = LayerPolyConfig(block_type="mlp", norm=norm, relu2=_act(layer["relu2_x"], _np_relu2,
                                                                                    spec.relu2_deg, dom))
        elif bt == "mamba":
            groups = [dom.variance(g) for g in layer["group_norm_v"]]
            layers[key] = LayerPolyConfig(
                block_type="mamba",
                norm=norm,
                conv_silu=_act(layer["conv_silu_x"], _np_silu, spec.silu_deg, dom),
                gate_silu=_act(layer["gate_silu_x"], _np_silu, spec.silu_deg, dom),
                mamba_decay=_mamba_decay(layer, spec, mamba_decay_mode, dom),
                group_norm=GroupNormPolyConfig(
                    deg=spec.norm_deg,
                    v_min=[g[0] for g in groups],
                    v_max=[g[1] for g in groups],
                    cheb_coeffs=[fit_chebyshev_1d(_np_rsqrt, g[0], g[1], spec.norm_deg) for g in groups],
                ),
            )
        else:
            layers[key] = LayerPolyConfig(block_type="attention", norm=norm, attn=_attention(layer, spec, attn_mode,
                                                                                            dom))
    cfg = FHECircuitConfig(
        final_norm=_norm(telemetry["final_norm_v"], spec.norm_deg, dom),
        layers=layers,
        base_model=telemetry["model"],
        base_revision=telemetry["revision"],
        preset=preset,
        mamba_decay_mode=mamba_decay_mode,
        attn_mode=attn_mode,
        # The profile left these positions out, so the circuit must run them exactly too.
        plaintext_prefix_tokens=int(telemetry.get("skip_positions", 0)),
    )
    cfg.refresh_summary()
    cfg.validate()
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--presets", nargs="+", default=list(PRESETS))
    parser.add_argument("--coverage", default="0.5", help="percentile c: domain [p_c, p_(100-c)]; 0 = min..max")
    parser.add_argument("--norm-coverage", help="coverage for norm variances (default: --coverage)")
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--target-var-ratio", type=float)
    parser.add_argument("--mamba-decay-mode", default="poly_selective", choices=("poly_selective", "static"))
    parser.add_argument("--attn-mode", default="bounded_poly_exp", choices=("bounded_poly_exp", "power_relu2"))
    parser.add_argument("--suffix", default="", help="appended to fhe_circuit_config_<preset>")
    args = parser.parse_args()
    telemetry = json.loads(args.telemetry.read_text())
    for preset in args.presets:
        cfg = build_calibrated_config(
            telemetry, preset, coverage=args.coverage, norm_coverage=args.norm_coverage, margin=args.margin,
            target_var_ratio=args.target_var_ratio,
            mamba_decay_mode=args.mamba_decay_mode, attn_mode=args.attn_mode,
        )
        path = cfg.save(args.out_dir / f"fhe_circuit_config_{preset}{args.suffix}.json")
        print(json.dumps({"preset": preset, "path": str(path), **cfg.summary.to_dict()}))


if __name__ == "__main__":
    main()
