"""Frozen FHE circuit configuration schema, CKKS presets, budget accounting, and Chebyshev utilities.

Matches Section 3.6 and Section 4.1 of ``fhe_nemotron_master_spec.md`` for
``nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`` (42 layers: 21 Mamba-2, 17 ReLU^2 MLP, 4 NoPE Attention).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

SCHEMA_VERSION = 1
DEFAULT_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
DEFAULT_BASE_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
DEFAULT_RING_DEGREE = 65536
DEFAULT_USABLE_LEVELS_PER_REFRESH = 11

VALID_BLOCK_TYPES = ("mamba", "mlp", "attention")
VALID_MAMBA_DECAY_MODES = ("poly_selective", "static")
VALID_ATTN_MODES = ("bounded_poly_exp", "power_relu2", "pow_exp", "sq_poly")
# sq_poly weighs a key by g(u)^2, never negative for any input; g approximates the kernel's square root.
VALID_SQ_POLY_KERNELS = ("affine", "relu", "exp")
# u = s - m_h, or s - s_first - m_h with s_first the row's score on its first allowed key.
VALID_ATTN_SHIFT_MODES = ("static", "first_key")
# How attention divides by its row sum Z: a Chebyshev 1/Z, a plaintext 1/(a_h + b_h * n) of the public count n of
# keys the row may attend to (no division in the circuit), count_inv, a Chebyshev 1/z of z = Z / (a_h + b_h * n)
# rescaled by that plaintext factor, or staged (sq_poly only): t = g / (a_h + b_h * n), then per squaring t = t^2 and
# t = t / sum(t) by a per-stage Chebyshev 1/z, so every divisor is the sum of squares of a near-distribution, inside
# [1/n, 1] however far the logits spread.
VALID_ATTN_NORM_MODES = ("poly_inv", "static_count", "count_inv", "staged")
# The circuit's op families, each named by the polynomial module that implements it (patch_student.op_family).
OP_FAMILIES = ("mlp", "norm", "attn", "mamba_silu", "mamba_norm", "mamba_decay")
# Where an RMSNorm sits: the pre-norm of a block of each type, the Mamba-2 gated group norm, or the final norm
# (FHECircuitController.norm_sites).
NORM_SITES = (*VALID_BLOCK_TYPES, "group", "final")


@dataclass(frozen=True)
class PresetSpec:
    """Standardized 128-bit CKKS polynomial degree budget (Section 3.6)."""

    name: str
    relu2_deg: int
    silu_deg: int
    mamba_decay_deg: int
    norm_deg: int
    attn_exp_deg: int
    attn_inv_deg: int
    attn_logit_range_B: float
    default_act_bound: float
    target_norm_var_ratio: float
    power_relu2_deg: int = 2


PRESETS: dict[str, PresetSpec] = {
    "strict": PresetSpec(
        name="strict",
        relu2_deg=3,
        silu_deg=4,
        mamba_decay_deg=4,
        norm_deg=3,
        attn_exp_deg=4,
        attn_inv_deg=7,
        attn_logit_range_B=8.0,
        default_act_bound=6.0,
        target_norm_var_ratio=5.0,
        power_relu2_deg=2,
    ),
    "medium": PresetSpec(
        name="medium",
        relu2_deg=4,
        silu_deg=4,
        mamba_decay_deg=7,
        norm_deg=7,
        attn_exp_deg=7,
        attn_inv_deg=7,
        attn_logit_range_B=12.0,
        default_act_bound=6.0,
        target_norm_var_ratio=10.0,
        power_relu2_deg=2,
    ),
    "relaxed": PresetSpec(
        name="relaxed",
        relu2_deg=7,
        silu_deg=6,
        mamba_decay_deg=7,
        norm_deg=15,
        attn_exp_deg=15,
        attn_inv_deg=15,
        attn_logit_range_B=16.0,
        default_act_bound=6.0,
        target_norm_var_ratio=25.0,
        power_relu2_deg=2,
    ),
}


# ---------------------------------------------------------------------------
# Pure Chebyshev fitting & evaluation utilities
# ---------------------------------------------------------------------------


def fit_chebyshev_1d(
    fn: Callable[[np.ndarray], np.ndarray],
    lo: float,
    hi: float,
    deg: int,
    *,
    oversample: int = 16,
) -> list[float]:
    """Fit degree-``deg`` Chebyshev coefficients ``c_0..c_deg`` of ``fn(x)`` on ``[lo, hi]``.

    Uses Gauss-Chebyshev nodes of the first kind:
        ``t_j = cos((j + 0.5) * pi / M)``, ``x_j = 0.5 * (hi - lo) * t_j + 0.5 * (hi + lo)``,
    where ``M = (deg + 1) * oversample``. Default ``oversample=16`` eliminates aliasing error
    via discrete Chebyshev projection (strictly lower max error than ``oversample=1`` nodal
    interpolation on ``ReLU^2``, ``SiLU``, ``rsqrt``, ``exp``, and ``1/z``).
    """
    if deg < 0:
        raise ValueError(f"Chebyshev degree must be >= 0, got {deg}")
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"Invalid Chebyshev interval [{lo}, {hi}]: requires finite lo < hi")
    if oversample < 1:
        raise ValueError(f"oversample must be >= 1, got {oversample}")

    m = (deg + 1) * oversample
    j = np.arange(m, dtype=np.float64)
    theta = (j + 0.5) * np.pi / m
    t = np.cos(theta)
    x = 0.5 * (hi - lo) * t + 0.5 * (hi + lo)
    y = np.asarray(fn(x), dtype=np.float64)
    if y.shape != x.shape:
        y = np.broadcast_to(y, x.shape).astype(np.float64, copy=False)
    if not np.all(np.isfinite(y)):
        raise ValueError(f"Non-finite target values encountered when fitting Chebyshev on [{lo}, {hi}]")

    coeffs = np.empty(deg + 1, dtype=np.float64)
    coeffs[0] = float(np.mean(y))
    if deg > 0:
        k = np.arange(1, deg + 1, dtype=np.float64)[:, None]
        coeffs[1:] = (2.0 / m) * (np.cos(k * theta[None, :]) @ y)
    return [float(c) for c in coeffs]


def eval_chebyshev_torch(
    x: torch.Tensor,
    lo: float | torch.Tensor,
    hi: float | torch.Tensor,
    coeffs: Sequence[float] | torch.Tensor,
    *,
    cast_back: bool = True,
) -> torch.Tensor:
    """Evaluate Chebyshev series ``sum_{k=0}^d c_k T_k((2x - (hi+lo))/(hi-lo))`` via Clenshaw in fp32.

    Supports both scalar bounds with 1-D ``coeffs`` ``[d + 1]`` and batched per-head / per-group
    bounds where ``lo``, ``hi``, and ``coeffs[..., k]`` are broadcastable to ``x.shape``.
    """
    orig_dtype = x.dtype
    x_f = x.to(torch.float32)

    if isinstance(coeffs, torch.Tensor):
        c_t = coeffs.to(device=x_f.device, dtype=torch.float32)
    else:
        c_t = torch.as_tensor(coeffs, device=x_f.device, dtype=torch.float32)

    if c_t.ndim == 0 or c_t.shape[-1] == 0:
        raise ValueError(f"coeffs must have shape (..., deg + 1) with deg >= 0, got {tuple(c_t.shape)}")

    deg = c_t.shape[-1] - 1
    if deg == 0:
        out = torch.zeros_like(x_f) + c_t[..., 0]
        return out.to(orig_dtype) if cast_back else out

    if isinstance(lo, torch.Tensor):
        lo_t = lo.to(device=x_f.device, dtype=torch.float32)
    else:
        lo_t = float(lo)
    if isinstance(hi, torch.Tensor):
        hi_t = hi.to(device=x_f.device, dtype=torch.float32)
    else:
        hi_t = float(hi)

    t = (2.0 * x_f - (hi_t + lo_t)) / (hi_t - lo_t)
    if c_t.ndim == 1 and t.requires_grad and not c_t.requires_grad and torch.is_grad_enabled():
        out = _ChebyshevSeries.apply(t, c_t)
    else:
        out = _series(t, c_t)
    return out.to(orig_dtype) if cast_back else out


def _series(t: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
    fused = _fused_clenshaw() if (c_t.ndim == 1 and t.is_cuda) else None
    return (fused or _clenshaw)(t, c_t)


def chebyshev_derivative(c_t: torch.Tensor) -> torch.Tensor:
    """Coefficients of d/dt of the series ``c_t`` (one degree lower): ``d_m = sum 2 j c_j`` over ``j > m`` with
    ``j - m`` odd, halved at ``m = 0``."""
    n = c_t.shape[-1] - 1
    if n == 0:
        return torch.zeros_like(c_t)
    m = torch.arange(n, device=c_t.device)[:, None]
    j = torch.arange(n + 1, device=c_t.device)[None, :]
    weights = torch.where((j > m) & ((j - m) % 2 == 1), 2.0 * j, 0.0).to(c_t.dtype)
    weights[0] *= 0.5
    return weights @ c_t


class _ChebyshevSeries(torch.autograd.Function):
    """A fixed Chebyshev series whose forward also evaluates the derivative series and saves only that. Autograd
    through Clenshaw keeps two tensors per degree, too many for degree-31 activations on 1024-token rows; the
    derivative is evaluated in forward so the fused kernel never runs on autograd's backward thread."""

    @staticmethod
    def forward(ctx, t: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(_series(t, chebyshev_derivative(c_t)))
        return _series(t, c_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (slope,) = ctx.saved_tensors
        return grad * slope, None


def _clenshaw(t: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
    two_t = 2.0 * t
    b_k1 = torch.zeros_like(t)
    b_k2 = torch.zeros_like(t)
    for k in range(c_t.shape[-1] - 1, 0, -1):
        b_k = two_t * b_k1 - b_k2 + c_t[..., k]
        b_k2 = b_k1
        b_k1 = b_k
    return t * b_k1 - b_k2 + c_t[..., 0]


@functools.cache
def _fused_clenshaw() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None:
    """``_clenshaw`` compiled into one elementwise kernel when ``FHE_FUSED_CHEBYSHEV=1``. Eager Clenshaw makes ``deg``
    passes over the activations, which at degree 127 dominates a forward; the fused kernel computes the same fp32
    recurrence."""
    if os.environ.get("FHE_FUSED_CHEBYSHEV") != "1":
        return None
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    return torch.compile(_clenshaw, dynamic=True)


def _np_relu2(u: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, u) ** 2


def _np_silu(u: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid * u
    pos = u >= 0.0
    out = np.empty_like(u, dtype=np.float64)
    out[pos] = u[pos] / (1.0 + np.exp(-u[pos]))
    exp_u = np.exp(u[~pos])
    out[~pos] = u[~pos] * exp_u / (1.0 + exp_u)
    return out


def _np_softplus(u: np.ndarray) -> np.ndarray:
    return np.where(u > 20.0, u, np.log1p(np.exp(np.clip(u, -80.0, 20.0))))


def np_dt(u: np.ndarray, time_step_limit: Sequence[float]) -> np.ndarray:
    """The teacher's Mamba-2 step ``clamp(softplus(u), *time_step_limit)``; the stock limit ``(0, inf)`` is a no-op."""
    return np.clip(_np_softplus(u), float(time_step_limit[0]), float(time_step_limit[1]))


def _np_rsqrt(v: np.ndarray) -> np.ndarray:
    return 1.0 / np.sqrt(v)


def _np_inv(z: np.ndarray) -> np.ndarray:
    return 1.0 / z


# ---------------------------------------------------------------------------
# Circuit configuration dataclasses (Section 4.1)
# ---------------------------------------------------------------------------


@dataclass
class NormPolyConfig:
    """``v^-1/2`` as a Chebyshev series in ``v`` on ``[v_min, v_max]``, then ``newton_steps`` Newton steps
    ``y <- y (3 - v y^2) / 2`` (each bounded while ``sqrt(v) y < sqrt(3)``)."""

    deg: int
    v_min: float
    v_max: float
    cheb_coeffs: list[float]
    newton_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "deg": int(self.deg),
            "v_min": float(self.v_min),
            "v_max": float(self.v_max),
            "cheb_coeffs": [float(c) for c in self.cheb_coeffs],
        }
        if self.newton_steps:
            data["newton_steps"] = int(self.newton_steps)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormPolyConfig:
        return cls(
            deg=int(data["deg"]),
            v_min=float(data["v_min"]),
            v_max=float(data["v_max"]),
            cheb_coeffs=[float(c) for c in data["cheb_coeffs"]],
            newton_steps=int(data.get("newton_steps", 0)),
        )

    def validate(self, ctx: str = "norm") -> None:
        if self.deg < 0 or self.newton_steps < 0:
            raise ValueError(f"{ctx}: deg and newton_steps must be >= 0, got {self.deg}, {self.newton_steps}")
        if not (math.isfinite(self.v_min) and math.isfinite(self.v_max) and 0.0 < self.v_min < self.v_max):
            raise ValueError(f"{ctx}: requires 0 < v_min < v_max, got [{self.v_min}, {self.v_max}]")
        if len(self.cheb_coeffs) != self.deg + 1:
            raise ValueError(f"{ctx}: expected {self.deg + 1} cheb_coeffs, got {len(self.cheb_coeffs)}")
        if not all(math.isfinite(c) for c in self.cheb_coeffs):
            raise ValueError(f"{ctx}: non-finite cheb_coeffs")


@dataclass
class GroupNormPolyConfig:
    deg: int
    v_min: list[float]
    v_max: list[float]
    cheb_coeffs: list[list[float]]
    newton_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "deg": int(self.deg),
            "v_min": [float(v) for v in self.v_min],
            "v_max": [float(v) for v in self.v_max],
            "cheb_coeffs": [[float(c) for c in row] for row in self.cheb_coeffs],
        }
        if self.newton_steps:
            data["newton_steps"] = int(self.newton_steps)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroupNormPolyConfig:
        v_min = [float(v) for v in data["v_min"]]
        v_max = [float(v) for v in data["v_max"]]
        raw_coeffs = data["cheb_coeffs"]
        if raw_coeffs and not isinstance(raw_coeffs[0], (list, tuple)):
            # Broadcast shared 1-D coefficients across groups if provided that way.
            coeffs = [[float(c) for c in raw_coeffs] for _ in range(len(v_min))]
        else:
            coeffs = [[float(c) for c in row] for row in raw_coeffs]
        return cls(deg=int(data["deg"]), v_min=v_min, v_max=v_max, cheb_coeffs=coeffs,
                   newton_steps=int(data.get("newton_steps", 0)))

    def validate(self, ctx: str = "group_norm") -> None:
        if self.deg < 0 or self.newton_steps < 0:
            raise ValueError(f"{ctx}: deg and newton_steps must be >= 0, got {self.deg}, {self.newton_steps}")
        n = len(self.v_min)
        if n == 0 or len(self.v_max) != n or len(self.cheb_coeffs) != n:
            raise ValueError(
                f"{ctx}: mismatched group lengths v_min={len(self.v_min)}, "
                f"v_max={len(self.v_max)}, cheb_coeffs={len(self.cheb_coeffs)}"
            )
        for g in range(n):
            lo, hi = self.v_min[g], self.v_max[g]
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError(f"{ctx}[group {g}]: requires 0 < v_min < v_max, got [{lo}, {hi}]")
            if len(self.cheb_coeffs[g]) != self.deg + 1:
                raise ValueError(f"{ctx}[group {g}]: expected {self.deg + 1} cheb_coeffs, got {len(self.cheb_coeffs[g])}")
            if not all(math.isfinite(c) for c in self.cheb_coeffs[g]):
                raise ValueError(f"{ctx}[group {g}]: non-finite cheb_coeffs")


@dataclass
class ActPolyConfig:
    deg: int
    bound: float
    cheb_coeffs: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "deg": int(self.deg),
            "bound": float(self.bound),
            "cheb_coeffs": [float(c) for c in self.cheb_coeffs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActPolyConfig:
        return cls(
            deg=int(data["deg"]),
            bound=float(data["bound"]),
            cheb_coeffs=[float(c) for c in data["cheb_coeffs"]],
        )

    def validate(self, ctx: str = "act") -> None:
        if self.deg < 0:
            raise ValueError(f"{ctx}: deg must be >= 0, got {self.deg}")
        if not (math.isfinite(self.bound) and self.bound > 0.0):
            raise ValueError(f"{ctx}: bound must be finite > 0, got {self.bound}")
        if len(self.cheb_coeffs) != self.deg + 1:
            raise ValueError(f"{ctx}: expected {self.deg + 1} cheb_coeffs, got {len(self.cheb_coeffs)}")
        if not all(math.isfinite(c) for c in self.cheb_coeffs):
            raise ValueError(f"{ctx}: non-finite cheb_coeffs")


@dataclass
class MambaDecayPolyConfig:
    mode: str = "poly_selective"
    deg: int = 7
    u_min: list[float] = field(default_factory=list)
    u_max: list[float] = field(default_factory=list)
    dt_cheb_coeffs: list[list[float]] = field(default_factory=list)
    dA_cheb_coeffs: list[list[float]] = field(default_factory=list)
    static_dt: list[float] | None = None
    static_dA: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": str(self.mode),
            "deg": int(self.deg),
            "u_min": [float(v) for v in self.u_min],
            "u_max": [float(v) for v in self.u_max],
            "dt_cheb_coeffs": [[float(c) for c in row] for row in self.dt_cheb_coeffs],
            "dA_cheb_coeffs": [[float(c) for c in row] for row in self.dA_cheb_coeffs],
            "static_dt": None if self.static_dt is None else [float(v) for v in self.static_dt],
            "static_dA": None if self.static_dA is None else [float(v) for v in self.static_dA],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MambaDecayPolyConfig:
        return cls(
            mode=str(data.get("mode", "poly_selective")),
            deg=int(data.get("deg", 7)),
            u_min=[float(v) for v in data.get("u_min", [])],
            u_max=[float(v) for v in data.get("u_max", [])],
            dt_cheb_coeffs=[[float(c) for c in row] for row in data.get("dt_cheb_coeffs", [])],
            dA_cheb_coeffs=[[float(c) for c in row] for row in data.get("dA_cheb_coeffs", [])],
            static_dt=None if data.get("static_dt") is None else [float(v) for v in data["static_dt"]],
            static_dA=None if data.get("static_dA") is None else [float(v) for v in data["static_dA"]],
        )

    def validate(self, ctx: str = "mamba_decay") -> None:
        if self.mode not in VALID_MAMBA_DECAY_MODES:
            raise ValueError(f"{ctx}: invalid mode {self.mode!r}, expected one of {VALID_MAMBA_DECAY_MODES}")
        if self.mode == "poly_selective":
            if self.deg < 0:
                raise ValueError(f"{ctx}: deg must be >= 0, got {self.deg}")
            h = len(self.u_min)
            if h == 0 or len(self.u_max) != h or len(self.dt_cheb_coeffs) != h or len(self.dA_cheb_coeffs) != h:
                raise ValueError(
                    f"{ctx}: mismatched head counts u_min={len(self.u_min)}, u_max={len(self.u_max)}, "
                    f"dt_cheb_coeffs={len(self.dt_cheb_coeffs)}, dA_cheb_coeffs={len(self.dA_cheb_coeffs)}"
                )
            for idx in range(h):
                lo, hi = self.u_min[idx], self.u_max[idx]
                if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                    raise ValueError(f"{ctx}[head {idx}]: requires finite u_min < u_max, got [{lo}, {hi}]")
                if len(self.dt_cheb_coeffs[idx]) != self.deg + 1:
                    raise ValueError(f"{ctx}[head {idx}]: dt_cheb_coeffs length != {self.deg + 1}")
                if len(self.dA_cheb_coeffs[idx]) != self.deg + 1:
                    raise ValueError(f"{ctx}[head {idx}]: dA_cheb_coeffs length != {self.deg + 1}")
                if not all(math.isfinite(c) for c in self.dt_cheb_coeffs[idx]):
                    raise ValueError(f"{ctx}[head {idx}]: non-finite dt_cheb_coeffs")
                if not all(math.isfinite(c) for c in self.dA_cheb_coeffs[idx]):
                    raise ValueError(f"{ctx}[head {idx}]: non-finite dA_cheb_coeffs")
        else:
            if (self.static_dt is None) != (self.static_dA is None):
                raise ValueError(f"{ctx}: static_dt and static_dA must both be set or both be None")
            if self.static_dt is not None and self.static_dA is not None:
                if len(self.static_dt) == 0 or len(self.static_dt) != len(self.static_dA):
                    raise ValueError(f"{ctx}: static_dt and static_dA must have equal non-zero length")
                if not all(math.isfinite(v) and v > 0.0 for v in self.static_dt):
                    raise ValueError(f"{ctx}: static_dt entries must be finite > 0")
                # exp(A * dt) underflows to 0 for a head whose step fully resets its state.
                if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in self.static_dA):
                    raise ValueError(f"{ctx}: static_dA entries must be finite in [0, 1]")


@dataclass
class AttentionPolyConfig:
    """``pow_exp`` weighs a key by ``(1 + (s - m)/n)^n`` with ``n = exp_deg`` a power of two: ``log2 n`` squarings,
    never negative, and inside ``[0, 1]`` for ``s - m`` in ``[-2n, 0]``. ``exp_cheb_coeffs`` holds the same polynomial
    in the Chebyshev basis on ``[-B, 0]``. ``sq_poly`` weighs a key by ``g_h(u)^(2^squarings)``, never negative, with
    ``g_h`` a per-head Chebyshev series of degree ``exp_deg`` on ``[g_lo_h, g_hi_h]`` and ``u`` set by ``shift_mode``;
    ``kernel`` (``VALID_SQ_POLY_KERNELS``) names its target: ``affine`` ``u^2``, ``relu`` ``max(u, 0)^2`` (one
    squaring each) and ``exp`` ``exp(u)`` from ``g ~ exp(u / 2^squarings)``. ``norm_mode`` says how the row is divided
    by its sum (``VALID_ATTN_NORM_MODES``), refined by ``inv_newton`` Newton steps ``y (2 - z y)``; ``staged`` keeps
    one ``1/z`` series per squaring and head in ``stage_lo``, ``stage_hi`` and ``stage_coeffs``."""

    mode: str = "bounded_poly_exp"
    shift_m: list[float] = field(default_factory=list)
    logit_range_B: float = 12.0
    exp_deg: int = 7
    exp_cheb_coeffs: list[float] = field(default_factory=list)
    inv_deg: int = 7
    inv_sum_min: list[float] = field(default_factory=list)
    inv_sum_max: list[float] = field(default_factory=list)
    inv_cheb_coeffs: list[list[float]] = field(default_factory=list)
    norm_mode: str = "poly_inv"
    z_intercept: list[float] = field(default_factory=list)
    z_slope: list[float] = field(default_factory=list)
    inv_newton: int = 0
    kernel: str = ""
    squarings: int = 1
    shift_mode: str = "static"
    g_lo: list[float] = field(default_factory=list)
    g_hi: list[float] = field(default_factory=list)
    g_coeffs: list[list[float]] = field(default_factory=list)
    stage_lo: list[list[float]] = field(default_factory=list)
    stage_hi: list[list[float]] = field(default_factory=list)
    stage_coeffs: list[list[list[float]]] = field(default_factory=list)

    @property
    def counts_keys(self) -> bool:
        """Whether the row scale ``1/(a_h + b_h n)`` of the public key count enters the normalization."""
        return self.norm_mode in ("static_count", "count_inv", "staged")

    @property
    def fits_inverse(self) -> bool:
        """Whether a Chebyshev ``1/z`` (``inv_*``) enters the normalization."""
        return self.norm_mode in ("poly_inv", "count_inv")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "mode": str(self.mode),
            "shift_m": [float(v) for v in self.shift_m],
            "logit_range_B": float(self.logit_range_B),
            "exp_deg": int(self.exp_deg),
            "exp_cheb_coeffs": [float(c) for c in self.exp_cheb_coeffs],
            "inv_deg": int(self.inv_deg),
            "inv_sum_min": [float(v) for v in self.inv_sum_min],
            "inv_sum_max": [float(v) for v in self.inv_sum_max],
            "inv_cheb_coeffs": [[float(c) for c in row] for row in self.inv_cheb_coeffs],
        }
        if self.norm_mode != "poly_inv":
            data["norm_mode"] = str(self.norm_mode)
            data["z_intercept"] = [float(v) for v in self.z_intercept]
            data["z_slope"] = [float(v) for v in self.z_slope]
        if self.inv_newton:
            data["inv_newton"] = int(self.inv_newton)
        if self.mode == "sq_poly":
            data["kernel"] = str(self.kernel)
            data["squarings"] = int(self.squarings)
            data["shift_mode"] = str(self.shift_mode)
            data["g_lo"] = [float(v) for v in self.g_lo]
            data["g_hi"] = [float(v) for v in self.g_hi]
            data["g_coeffs"] = [[float(c) for c in row] for row in self.g_coeffs]
        if self.norm_mode == "staged":
            data["stage_lo"] = [[float(v) for v in row] for row in self.stage_lo]
            data["stage_hi"] = [[float(v) for v in row] for row in self.stage_hi]
            data["stage_coeffs"] = [[[float(c) for c in head] for head in stage] for stage in self.stage_coeffs]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttentionPolyConfig:
        shift_m = [float(v) for v in data["shift_m"]]
        raw_inv = data["inv_cheb_coeffs"]
        if raw_inv and not isinstance(raw_inv[0], (list, tuple)):
            inv_coeffs = [[float(c) for c in raw_inv] for _ in range(len(shift_m))]
        else:
            inv_coeffs = [[float(c) for c in row] for row in raw_inv]
        return cls(
            mode=str(data.get("mode", "bounded_poly_exp")),
            shift_m=shift_m,
            logit_range_B=float(data["logit_range_B"]),
            exp_deg=int(data["exp_deg"]),
            exp_cheb_coeffs=[float(c) for c in data["exp_cheb_coeffs"]],
            inv_deg=int(data["inv_deg"]),
            inv_sum_min=[float(v) for v in data["inv_sum_min"]],
            inv_sum_max=[float(v) for v in data["inv_sum_max"]],
            inv_cheb_coeffs=inv_coeffs,
            norm_mode=str(data.get("norm_mode", "poly_inv")),
            z_intercept=[float(v) for v in data.get("z_intercept", [])],
            z_slope=[float(v) for v in data.get("z_slope", [])],
            inv_newton=int(data.get("inv_newton", 0)),
            kernel=str(data.get("kernel", "")),
            squarings=int(data.get("squarings", 1)),
            shift_mode=str(data.get("shift_mode", "static")),
            g_lo=[float(v) for v in data.get("g_lo", [])],
            g_hi=[float(v) for v in data.get("g_hi", [])],
            g_coeffs=[[float(c) for c in row] for row in data.get("g_coeffs", [])],
            stage_lo=[[float(v) for v in row] for row in data.get("stage_lo", [])],
            stage_hi=[[float(v) for v in row] for row in data.get("stage_hi", [])],
            stage_coeffs=[[[float(c) for c in head] for head in stage] for stage in data.get("stage_coeffs", [])],
        )

    def validate(self, ctx: str = "attn") -> None:
        if self.mode not in VALID_ATTN_MODES:
            raise ValueError(f"{ctx}: invalid mode {self.mode!r}, expected one of {VALID_ATTN_MODES}")
        if self.norm_mode not in VALID_ATTN_NORM_MODES:
            raise ValueError(f"{ctx}: invalid norm_mode {self.norm_mode!r}, expected one of {VALID_ATTN_NORM_MODES}")
        if self.shift_mode not in VALID_ATTN_SHIFT_MODES:
            raise ValueError(f"{ctx}: invalid shift_mode {self.shift_mode!r}, expected one of {VALID_ATTN_SHIFT_MODES}")
        if self.inv_newton < 0:
            raise ValueError(f"{ctx}: inv_newton must be >= 0, got {self.inv_newton}")
        if not (math.isfinite(self.logit_range_B) and self.logit_range_B > 0.0):
            raise ValueError(f"{ctx}: logit_range_B must be finite > 0, got {self.logit_range_B}")
        h = len(self.shift_m)
        if h == 0 or not all(math.isfinite(m) for m in self.shift_m):
            raise ValueError(f"{ctx}: shift_m must be non-empty and finite")
        if self.mode == "sq_poly":
            self._validate_sq_poly(ctx, h)
        else:
            if self.shift_mode != "static":
                raise ValueError(f"{ctx}: shift_mode {self.shift_mode!r} needs mode 'sq_poly'")
            if self.exp_deg < 0 or len(self.exp_cheb_coeffs) != self.exp_deg + 1:
                raise ValueError(f"{ctx}: exp_cheb_coeffs length must equal exp_deg + 1 ({self.exp_deg + 1})")
            if self.mode == "pow_exp" and (self.exp_deg < 2 or self.exp_deg & (self.exp_deg - 1)):
                raise ValueError(f"{ctx}: pow_exp needs exp_deg a power of two >= 2, got {self.exp_deg}")
            if not all(math.isfinite(c) for c in self.exp_cheb_coeffs):
                raise ValueError(f"{ctx}: non-finite exp_cheb_coeffs")
        if self.counts_keys:
            if len(self.z_intercept) != h or len(self.z_slope) != h:
                raise ValueError(f"{ctx}: {self.norm_mode} needs {h} z_intercept and z_slope entries")
            for idx, (a, b) in enumerate(zip(self.z_intercept, self.z_slope)):
                if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b >= 0.0):
                    raise ValueError(f"{ctx}[head {idx}]: {self.norm_mode} needs a > 0 and b >= 0, got a={a}, b={b}")
        if self.norm_mode == "staged":
            self._validate_stages(ctx, h)
        if not self.fits_inverse:
            return
        if self.inv_deg < 0:
            raise ValueError(f"{ctx}: inv_deg must be >= 0, got {self.inv_deg}")
        if len(self.inv_sum_min) != h or len(self.inv_sum_max) != h or len(self.inv_cheb_coeffs) != h:
            raise ValueError(
                f"{ctx}: mismatched head counts shift_m={len(self.shift_m)}, "
                f"inv_sum_min={len(self.inv_sum_min)}, inv_sum_max={len(self.inv_sum_max)}, "
                f"inv_cheb_coeffs={len(self.inv_cheb_coeffs)}"
            )
        for idx in range(h):
            lo, hi = self.inv_sum_min[idx], self.inv_sum_max[idx]
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError(f"{ctx}[head {idx}]: requires 0 < inv_sum_min < inv_sum_max, got [{lo}, {hi}]")
            if len(self.inv_cheb_coeffs[idx]) != self.inv_deg + 1:
                raise ValueError(f"{ctx}[head {idx}]: inv_cheb_coeffs length != {self.inv_deg + 1}")
            if not all(math.isfinite(c) for c in self.inv_cheb_coeffs[idx]):
                raise ValueError(f"{ctx}[head {idx}]: non-finite inv_cheb_coeffs")

    def _validate_stages(self, ctx: str, h: int) -> None:
        if self.mode != "sq_poly":
            raise ValueError(f"{ctx}: norm_mode 'staged' needs mode 'sq_poly'")
        stages = (self.stage_lo, self.stage_hi, self.stage_coeffs)
        if any(len(x) != self.squarings for x in stages) or any(len(row) != h for x in stages for row in x):
            raise ValueError(f"{ctx}: staged needs {self.squarings} stages x {h} heads of stage_lo, stage_hi, stage_coeffs")
        for j in range(self.squarings):
            for idx in range(h):
                lo, hi, coeffs = self.stage_lo[j][idx], self.stage_hi[j][idx], self.stage_coeffs[j][idx]
                if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
                    raise ValueError(f"{ctx}[stage {j}, head {idx}]: requires 0 < stage_lo < stage_hi, got [{lo}, {hi}]")
                if len(coeffs) != self.inv_deg + 1 or not all(math.isfinite(c) for c in coeffs):
                    raise ValueError(f"{ctx}[stage {j}, head {idx}]: stage_coeffs needs {self.inv_deg + 1} finite values")

    def _validate_sq_poly(self, ctx: str, h: int) -> None:
        if self.kernel not in VALID_SQ_POLY_KERNELS:
            raise ValueError(f"{ctx}: invalid kernel {self.kernel!r}, expected one of {VALID_SQ_POLY_KERNELS}")
        if self.exp_deg < 1 or self.squarings < 1:
            raise ValueError(f"{ctx}: sq_poly needs exp_deg >= 1 and squarings >= 1, got {self.exp_deg}, {self.squarings}")
        if len(self.g_lo) != h or len(self.g_hi) != h or len(self.g_coeffs) != h:
            raise ValueError(f"{ctx}: sq_poly needs {h} g_lo, g_hi and g_coeffs entries")
        for idx in range(h):
            lo, hi = self.g_lo[idx], self.g_hi[idx]
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"{ctx}[head {idx}]: sq_poly requires g_lo < g_hi, got [{lo}, {hi}]")
            if len(self.g_coeffs[idx]) != self.exp_deg + 1:
                raise ValueError(f"{ctx}[head {idx}]: g_coeffs length != {self.exp_deg + 1}")
            if not all(math.isfinite(c) for c in self.g_coeffs[idx]):
                raise ValueError(f"{ctx}[head {idx}]: non-finite g_coeffs")


@dataclass
class LayerPolyConfig:
    block_type: str
    norm: NormPolyConfig
    # Mamba-2 fields
    conv_silu: ActPolyConfig | None = None
    gate_silu: ActPolyConfig | None = None
    mamba_decay: MambaDecayPolyConfig | None = None
    group_norm: GroupNormPolyConfig | None = None
    # MLP fields
    relu2: ActPolyConfig | None = None
    # Attention fields
    attn: AttentionPolyConfig | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "block_type": self.block_type,
            "norm": self.norm.to_dict(),
        }
        if self.block_type == "mamba":
            if self.conv_silu is not None:
                out["conv_silu"] = self.conv_silu.to_dict()
            if self.gate_silu is not None:
                out["gate_silu"] = self.gate_silu.to_dict()
            if self.mamba_decay is not None:
                out["mamba_decay"] = self.mamba_decay.to_dict()
            if self.group_norm is not None:
                out["group_norm"] = self.group_norm.to_dict()
        elif self.block_type == "mlp":
            if self.relu2 is not None:
                out["relu2"] = self.relu2.to_dict()
        elif self.block_type == "attention":
            if self.attn is not None:
                out["attn"] = self.attn.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerPolyConfig:
        bt = str(data["block_type"])
        return cls(
            block_type=bt,
            norm=NormPolyConfig.from_dict(data["norm"]),
            conv_silu=ActPolyConfig.from_dict(data["conv_silu"]) if "conv_silu" in data and data["conv_silu"] is not None else None,
            gate_silu=ActPolyConfig.from_dict(data["gate_silu"]) if "gate_silu" in data and data["gate_silu"] is not None else None,
            mamba_decay=(
                MambaDecayPolyConfig.from_dict(data["mamba_decay"])
                if "mamba_decay" in data and data["mamba_decay"] is not None
                else None
            ),
            group_norm=(
                GroupNormPolyConfig.from_dict(data["group_norm"])
                if "group_norm" in data and data["group_norm"] is not None
                else None
            ),
            relu2=ActPolyConfig.from_dict(data["relu2"]) if "relu2" in data and data["relu2"] is not None else None,
            attn=AttentionPolyConfig.from_dict(data["attn"]) if "attn" in data and data["attn"] is not None else None,
        )

    def validate(self, layer_key: str) -> None:
        if self.block_type not in VALID_BLOCK_TYPES:
            raise ValueError(f"layer {layer_key}: invalid block_type {self.block_type!r}")
        self.norm.validate(f"layer {layer_key}.norm")
        if self.block_type == "mamba":
            if self.conv_silu is None or self.gate_silu is None or self.mamba_decay is None or self.group_norm is None:
                raise ValueError(
                    f"layer {layer_key}: mamba layer requires conv_silu, gate_silu, mamba_decay, and group_norm"
                )
            self.conv_silu.validate(f"layer {layer_key}.conv_silu")
            self.gate_silu.validate(f"layer {layer_key}.gate_silu")
            self.mamba_decay.validate(f"layer {layer_key}.mamba_decay")
            self.group_norm.validate(f"layer {layer_key}.group_norm")
        elif self.block_type == "mlp":
            if self.relu2 is None:
                raise ValueError(f"layer {layer_key}: mlp layer requires relu2")
            self.relu2.validate(f"layer {layer_key}.relu2")
        elif self.block_type == "attention":
            if self.attn is None:
                raise ValueError(f"layer {layer_key}: attention layer requires attn")
            self.attn.validate(f"layer {layer_key}.attn")


@dataclass
class CircuitSummary:
    total_ckks_levels: int = 0
    estimated_refreshes_per_token: int = 0
    median_norm_var_ratio: float = 0.0
    p99_norm_var_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ckks_levels": int(self.total_ckks_levels),
            "estimated_refreshes_per_token": int(self.estimated_refreshes_per_token),
            "median_norm_var_ratio": float(self.median_norm_var_ratio),
            "p99_norm_var_ratio": float(self.p99_norm_var_ratio),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CircuitSummary:
        return cls(
            total_ckks_levels=int(data.get("total_ckks_levels", 0)),
            estimated_refreshes_per_token=int(data.get("estimated_refreshes_per_token", 0)),
            median_norm_var_ratio=float(data.get("median_norm_var_ratio", 0.0)),
            p99_norm_var_ratio=float(data.get("p99_norm_var_ratio", 0.0)),
        )


@dataclass
class FHECircuitConfig:
    final_norm: NormPolyConfig
    layers: dict[str, LayerPolyConfig]
    schema_version: int = SCHEMA_VERSION
    base_model: str = DEFAULT_BASE_MODEL
    base_revision: str = DEFAULT_BASE_REVISION
    preset: str = "medium"
    poly_alpha: float = 1.0
    mamba_decay_mode: str = "poly_selective"
    attn_mode: str = "bounded_poly_exp"
    ring_degree: int = DEFAULT_RING_DEGREE
    usable_levels_per_refresh: int = DEFAULT_USABLE_LEVELS_PER_REFRESH
    calibration_digest_sha256: str = ""
    summary: CircuitSummary = field(default_factory=CircuitSummary)
    learnable_poly_coeffs: bool = False
    gamma_span: float = 0.1
    # Leading positions evaluated exactly in plaintext: a public prefix (BOS or the chat template's opening tokens)
    # whose states depend on no user input, so the server precomputes them and encrypts only what follows.
    plaintext_prefix_tokens: int = 0
    # Op families a partial circuit leaves exact: not in the encrypted circuit, so they carry no CKKS cost.
    exact_ops: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        sorted_layer_keys = sorted(self.layers.keys(), key=lambda k: int(k))
        data: dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "base_model": str(self.base_model),
            "base_revision": str(self.base_revision),
            "preset": str(self.preset),
            "poly_alpha": float(self.poly_alpha),
            "mamba_decay_mode": str(self.mamba_decay_mode),
            "attn_mode": str(self.attn_mode),
            "ring_degree": int(self.ring_degree),
            "usable_levels_per_refresh": int(self.usable_levels_per_refresh),
            "calibration_digest_sha256": str(self.calibration_digest_sha256),
            "summary": self.summary.to_dict(),
            "layers": {k: self.layers[k].to_dict() for k in sorted_layer_keys},
            "final_norm": self.final_norm.to_dict(),
        }
        if self.learnable_poly_coeffs:
            data["learnable_poly_coeffs"] = True
        if self.gamma_span != 0.1:
            data["gamma_span"] = float(self.gamma_span)
        if self.plaintext_prefix_tokens:
            data["plaintext_prefix_tokens"] = int(self.plaintext_prefix_tokens)
        if self.exact_ops:
            data["exact_ops"] = sorted(self.exact_ops)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FHECircuitConfig:
        layers = {str(k): LayerPolyConfig.from_dict(v) for k, v in data["layers"].items()}
        summary = CircuitSummary.from_dict(data["summary"]) if "summary" in data and data["summary"] is not None else CircuitSummary()
        cfg = cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            base_model=str(data.get("base_model", DEFAULT_BASE_MODEL)),
            base_revision=str(data.get("base_revision", DEFAULT_BASE_REVISION)),
            preset=str(data.get("preset", "medium")),
            poly_alpha=float(data.get("poly_alpha", 1.0)),
            mamba_decay_mode=str(data.get("mamba_decay_mode", "poly_selective")),
            attn_mode=str(data.get("attn_mode", "bounded_poly_exp")),
            ring_degree=int(data.get("ring_degree", DEFAULT_RING_DEGREE)),
            usable_levels_per_refresh=int(data.get("usable_levels_per_refresh", DEFAULT_USABLE_LEVELS_PER_REFRESH)),
            calibration_digest_sha256=str(data.get("calibration_digest_sha256", "")),
            summary=summary,
            layers=layers,
            final_norm=NormPolyConfig.from_dict(data["final_norm"]),
            learnable_poly_coeffs=bool(data.get("learnable_poly_coeffs", False)),
            gamma_span=float(data.get("gamma_span", 0.1)),
            plaintext_prefix_tokens=int(data.get("plaintext_prefix_tokens", 0)),
            exact_ops=[str(op) for op in data.get("exact_ops", [])],
        )
        cfg.validate()
        return cfg

    def compute_digest(self) -> str:
        """Deterministic SHA-256 digest over circuit structure and calibrated polynomial coefficients."""
        payload = self.to_dict()
        payload.pop("calibration_digest_sha256", None)
        payload.pop("summary", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def refresh_summary(self) -> CircuitSummary:
        """Recompute CKKS depth/refresh budget and variance-ratio summary statistics."""
        budget = compute_ckks_budget(self)
        ratios: list[float] = [self.final_norm.v_max / self.final_norm.v_min]
        for key in sorted(self.layers.keys(), key=lambda k: int(k)):
            layer = self.layers[key]
            ratios.append(layer.norm.v_max / layer.norm.v_min)
            if layer.group_norm is not None:
                for lo, hi in zip(layer.group_norm.v_min, layer.group_norm.v_max):
                    ratios.append(hi / lo)
        arr = np.asarray(ratios, dtype=np.float64)
        self.summary = CircuitSummary(
            total_ckks_levels=int(budget["total_ckks_levels"]),
            estimated_refreshes_per_token=int(budget["estimated_refreshes_per_token"]),
            median_norm_var_ratio=float(np.median(arr)),
            p99_norm_var_ratio=float(np.percentile(arr, 99)),
        )
        self.calibration_digest_sha256 = self.compute_digest()
        return self.summary

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version {self.schema_version}, expected {SCHEMA_VERSION}")
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown preset {self.preset!r}, expected one of {tuple(PRESETS.keys())}")
        if not (0.0 <= self.poly_alpha <= 1.0):
            raise ValueError(f"poly_alpha must be in [0, 1], got {self.poly_alpha}")
        if self.mamba_decay_mode not in VALID_MAMBA_DECAY_MODES:
            raise ValueError(f"Invalid mamba_decay_mode {self.mamba_decay_mode!r}")
        if self.attn_mode not in VALID_ATTN_MODES:
            raise ValueError(f"Invalid attn_mode {self.attn_mode!r}")
        if self.ring_degree <= 0 or (self.ring_degree & (self.ring_degree - 1)) != 0:
            raise ValueError(f"ring_degree must be a positive power of 2, got {self.ring_degree}")
        if self.usable_levels_per_refresh <= 0:
            raise ValueError(f"usable_levels_per_refresh must be > 0, got {self.usable_levels_per_refresh}")
        if self.plaintext_prefix_tokens < 0:
            raise ValueError(f"plaintext_prefix_tokens must be >= 0, got {self.plaintext_prefix_tokens}")
        unknown = set(self.exact_ops) - set(OP_FAMILIES)
        if unknown:
            raise ValueError(f"exact_ops {sorted(unknown)} are not op families; expected a subset of {OP_FAMILIES}")
        if not self.layers:
            raise ValueError("layers must be non-empty")
        for key, layer in self.layers.items():
            try:
                int(key)
            except ValueError as exc:
                raise ValueError(f"Layer key must be an integer string, got {key!r}") from exc
            layer.validate(key)
        self.final_norm.validate("final_norm")

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False) + "\n"

    def save(self, path: str | Path) -> Path:
        self.validate()
        if not self.calibration_digest_sha256 or self.summary.total_ckks_levels == 0:
            self.refresh_summary()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json(indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> FHECircuitConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# CKKS Multiplicative Depth & Refresh Accounting (Section 3.6)
# ---------------------------------------------------------------------------


def poly_ckks_depth(deg: int) -> int:
    """Paterson-Stockmeyer / BSGS CKKS multiplicative depth for a degree-``deg`` polynomial."""
    if deg <= 0:
        return 0
    if deg == 1:
        return 1
    return int(math.ceil(math.log2(deg)))


def norm_ckks_levels(deg: int, newton_steps: int = 0) -> int:
    """CKKS levels for PolyRMSNorm (Section 3.4: deg 3 -> 3, deg 7 -> 4, deg 15 -> 5), plus 3 per Newton step
    (``y^2``, ``v y^2``, ``y (3 - v y^2)``). A degree-0 norm without Newton steps is a static plaintext scale, folded with
    the norm weight into the next linear layer's plaintext matrix: no level."""
    if deg == 0 and newton_steps == 0:
        return 0
    return poly_ckks_depth(deg) + 3 * newton_steps + 1


def attention_kernel_levels(attn: AttentionPolyConfig) -> tuple[int, int]:
    """``(kernel, normalization)`` CKKS levels of one attention layer's softmax replacement.

    The older modes keep their historical count: the kernel's polynomial depth, and the depth of the ``1/Z`` series (or
    one plaintext multiply for ``static_count``). ``sq_poly`` counts every level on the path: ``g``'s depth (an affine
    ``g`` folds its scale into ``q_proj``: none) plus the square; then the plaintext count scale (``count_inv``), the
    ``1/z`` series, 2 per Newton step and the final multiply of the weights by ``1/Z``. Subtracting the first key's score
    (``first_key``) costs none: that key sits in the plaintext prefix, so its score is a plaintext-weight inner product
    computed beside ``q k^T``. ``staged`` moves the squarings into the normalization: the count scale, then per stage
    the square, the ``1/z`` series, 2 per Newton step and the multiply."""
    if attn.mode != "sq_poly":
        inv_l = 1 if attn.norm_mode == "static_count" else poly_ckks_depth(attn.inv_deg)
        return poly_ckks_depth(attn.exp_deg), inv_l
    g_l = 0 if attn.exp_deg <= 1 else poly_ckks_depth(attn.exp_deg)
    if attn.norm_mode == "staged":
        return g_l, 1 + attn.squarings * (2 + poly_ckks_depth(attn.inv_deg) + 2 * attn.inv_newton)
    kernel_l = g_l + attn.squarings
    if attn.norm_mode == "static_count":
        return kernel_l, 1
    count_l = 1 if attn.counts_keys else 0
    return kernel_l, count_l + poly_ckks_depth(attn.inv_deg) + 2 * attn.inv_newton + 1


def compute_ckks_budget(cfg: FHECircuitConfig) -> dict[str, Any]:
    """Compute exact per-layer and total CKKS multiplicative levels and estimated refreshes/token.

    Uses Paterson-Stockmeyer polynomial depth ``ceil(log2(deg))`` and ring parameters
    ``cfg.ring_degree`` (default N=65,536 -> 32,768 real slots) with
    ``cfg.usable_levels_per_refresh`` (default 11).
    """
    per_layer: dict[str, dict[str, Any]] = {}
    counts = {"mamba": 0, "mlp": 0, "attention": 0}
    subtotal_by_type = {"mamba": 0, "mlp": 0, "attention": 0}

    for key in sorted(cfg.layers.keys(), key=lambda k: int(k)):
        layer = cfg.layers[key]
        bt = layer.block_type
        counts[bt] += 1

        if bt == "mamba":
            assert layer.conv_silu is not None
            assert layer.gate_silu is not None
            assert layer.mamba_decay is not None
            assert layer.group_norm is not None
            pre_norm_l = norm_ckks_levels(layer.norm.deg, layer.norm.newton_steps)
            in_proj_l = 1
            conv1d_l = 1
            conv_silu_l = poly_ckks_depth(layer.conv_silu.deg)
            if layer.mamba_decay.mode == "static":
                decay_l = 0
                ssm_l = 2  # plaintext dA/dt scaling + B*x + state@C
            else:
                decay_l = poly_ckks_depth(layer.mamba_decay.deg)
                ssm_l = 3  # B*x, Q_h*(B*x) / P_h*h, state@C
            gate_mul_l = 1  # gate_silu runs in parallel with conv+SSM, then y * silu(z)
            group_norm_l = norm_ckks_levels(layer.group_norm.deg, layer.group_norm.newton_steps)
            out_proj_l = 1
            total_l = (
                pre_norm_l
                + in_proj_l
                + conv1d_l
                + conv_silu_l
                + decay_l
                + ssm_l
                + gate_mul_l
                + group_norm_l
                + out_proj_l
            )
            breakdown = {
                "block_type": bt,
                "norm": pre_norm_l,
                "in_proj": in_proj_l,
                "conv1d": conv1d_l,
                "conv_silu": conv_silu_l,
                "gate_silu_parallel": poly_ckks_depth(layer.gate_silu.deg),
                "mamba_decay": decay_l,
                "ssm_recurrence": ssm_l,
                "gate_mul": gate_mul_l,
                "group_norm": group_norm_l,
                "out_proj": out_proj_l,
                "total_levels": total_l,
            }
        elif bt == "mlp":
            assert layer.relu2 is not None
            pre_norm_l = norm_ckks_levels(layer.norm.deg, layer.norm.newton_steps)
            up_proj_l = 1
            relu2_l = poly_ckks_depth(layer.relu2.deg)
            down_proj_l = 1
            total_l = pre_norm_l + up_proj_l + relu2_l + down_proj_l
            breakdown = {
                "block_type": bt,
                "norm": pre_norm_l,
                "up_proj": up_proj_l,
                "relu2": relu2_l,
                "down_proj": down_proj_l,
                "total_levels": total_l,
            }
        elif bt == "attention":
            assert layer.attn is not None
            pre_norm_l = norm_ckks_levels(layer.norm.deg, layer.norm.newton_steps)
            qkv_proj_l = 1
            qk_matmul_l = 1
            exp_l, inv_l = attention_kernel_levels(layer.attn)
            av_matmul_l = 1
            o_proj_l = 1
            total_l = pre_norm_l + qkv_proj_l + qk_matmul_l + exp_l + inv_l + av_matmul_l + o_proj_l
            breakdown = {
                "block_type": bt,
                "norm": pre_norm_l,
                "qkv_proj": qkv_proj_l,
                "qk_matmul": qk_matmul_l,
                "attn_exp": exp_l,
                "attn_inv": inv_l,
                "av_matmul": av_matmul_l,
                "o_proj": o_proj_l,
                "total_levels": total_l,
            }
        else:
            raise ValueError(f"Unsupported block_type {bt!r}")

        per_layer[key] = breakdown
        subtotal_by_type[bt] += total_l

    final_norm_l = norm_ckks_levels(cfg.final_norm.deg, cfg.final_norm.newton_steps)
    lm_head_l = 1
    total_levels = sum(subtotal_by_type.values()) + final_norm_l + lm_head_l
    refreshes = int(math.ceil(total_levels / cfg.usable_levels_per_refresh))

    return {
        "preset": cfg.preset,
        "ring_degree": cfg.ring_degree,
        "slots": cfg.ring_degree // 2,
        "usable_levels_per_refresh": cfg.usable_levels_per_refresh,
        "layer_counts": counts,
        "levels_by_block_type": subtotal_by_type,
        "final_norm_levels": final_norm_l,
        "lm_head_levels": lm_head_l,
        "per_layer": per_layer,
        "total_ckks_levels": total_levels,
        "estimated_refreshes_per_token": refreshes,
    }


# ---------------------------------------------------------------------------
# Default / Synthetic Config Builder (inspects any NemotronHForCausalLM)
# ---------------------------------------------------------------------------


def _infer_block_type(layer: nn.Module) -> str:
    mixer = getattr(layer, "mixer", None)
    if mixer is not None:
        if hasattr(mixer, "in_proj") and hasattr(mixer, "conv1d") and hasattr(mixer, "A_log"):
            return "mamba"
        if hasattr(mixer, "q_proj") and hasattr(mixer, "k_proj") and hasattr(mixer, "v_proj"):
            return "attention"
        if hasattr(mixer, "up_proj") and hasattr(mixer, "down_proj") and not hasattr(mixer, "experts"):
            return "mlp"
    bt = str(getattr(layer, "block_type", "")).lower()
    if bt in ("mamba", "linear_attention"):
        return "mamba"
    if bt in ("attention", "full_attention"):
        return "attention"
    if bt == "mlp":
        return "mlp"
    raise ValueError(f"Cannot infer Nemotron-H block type for layer {type(layer).__name__} (block_type={bt!r})")


def _find_layers_container(model: nn.Module) -> nn.Module:
    for candidate in (
        getattr(model, "backbone", None),
        getattr(model, "model", None),
        getattr(getattr(model, "language_model", None), "backbone", None),
        getattr(getattr(model, "language_model", None), "model", None),
        model,
    ):
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate
    raise ValueError(f"Could not locate Nemotron-H backbone with `.layers` on {type(model).__name__}")


def resolve_time_step_limit(mixer: nn.Module) -> tuple[float, float]:
    """The mixer's forward clamp on ``dt``. ``time_step_min``/``time_step_max`` only set the ``dt_bias`` init range."""
    lo, hi = mixer.time_step_limit
    return float(lo), float(hi)


def fit_mamba_decay_chebyshev(
    A_log: torch.Tensor | np.ndarray,
    u_min: Sequence[float],
    u_max: Sequence[float],
    deg: int,
    *,
    dt_limit: tuple[float, float] = (0.0, math.inf),
) -> tuple[list[list[float]], list[list[float]]]:
    """Fit per-head Chebyshev polynomials ``Q_h(u) ≈ dt_h(u)`` and ``P_h(u) ≈ exp(A_h * dt_h(u))``.

    ``dt_h(u) = clamp(softplus(u), *dt_limit)``, the teacher's own ``time_step_limit`` (stock ``(0, inf)``).
    """
    a_log_np = A_log.detach().float().cpu().numpy() if isinstance(A_log, torch.Tensor) else np.asarray(A_log, dtype=np.float64)
    a_vals = -np.exp(a_log_np.astype(np.float64))

    dt_coeffs_all: list[list[float]] = []
    dA_coeffs_all: list[list[float]] = []
    for h in range(len(a_vals)):
        lo, hi = float(u_min[h]), float(u_max[h])
        a_h = float(a_vals[h])

        def _dt_fn(u: np.ndarray) -> np.ndarray:
            return np_dt(u, dt_limit)

        def _dA_fn(u: np.ndarray, _a: float = a_h) -> np.ndarray:
            return np.exp(_a * np_dt(u, dt_limit))

        dt_coeffs_all.append(fit_chebyshev_1d(_dt_fn, lo, hi, deg))
        dA_coeffs_all.append(fit_chebyshev_1d(_dA_fn, lo, hi, deg))
    return dt_coeffs_all, dA_coeffs_all


def fit_attention_exp_chebyshev(mode: str, logit_range_B: float, exp_deg: int) -> list[float]:
    """Fit Chebyshev approximation on ``[-B, 0]`` for ``bounded_poly_exp`` or ``power_relu2``."""
    b_val = float(logit_range_B)
    if mode == "bounded_poly_exp":
        return fit_chebyshev_1d(np.exp, -b_val, 0.0, exp_deg)
    if mode == "power_relu2":
        # Non-negative quadratic / ReLU^2 kernel over shifted logits u = s - m in [-B, 0].
        return fit_chebyshev_1d(lambda u: (np.maximum(0.0, u + b_val) / b_val) ** 2, -b_val, 0.0, exp_deg)
    if mode == "pow_exp":
        # A degree-n polynomial: its degree-n projection is exact.
        return fit_chebyshev_1d(lambda u: (1.0 + u / exp_deg) ** exp_deg, -b_val, 0.0, exp_deg)
    raise ValueError(f"Unknown attention mode {mode!r}")


def build_default_fhe_config(
    model: nn.Module,
    *,
    preset: str = "medium",
    mamba_decay_mode: str = "poly_selective",
    attn_mode: str = "bounded_poly_exp",
    poly_alpha: float = 1.0,
    norm_v_range: tuple[float, float] = (0.2, 2.0),
    act_bound: float | None = None,
    u_half_width: float = 3.0,
    attn_shift_m: float = 0.0,
    attn_inv_sum_range: tuple[float, float] = (0.5, 32.0),
    learnable_poly_coeffs: bool = False,
    gamma_span: float = 0.1,
) -> FHECircuitConfig:
    """Construct a valid Chebyshev-fitted ``FHECircuitConfig`` matching ``model``'s exact geometry.

    Useful for unit tests, initialization prior to calibration, and synthetic tiny models.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}, expected one of {tuple(PRESETS.keys())}")
    spec = PRESETS[preset]
    bound = float(spec.default_act_bound if act_bound is None else act_bound)

    backbone = _find_layers_container(model)
    norm_lo, norm_hi = float(norm_v_range[0]), float(norm_v_range[1])
    norm_coeffs = fit_chebyshev_1d(_np_rsqrt, norm_lo, norm_hi, spec.norm_deg)
    relu2_coeffs = fit_chebyshev_1d(_np_relu2, -bound, bound, spec.relu2_deg)
    silu_coeffs = fit_chebyshev_1d(_np_silu, -bound, bound, spec.silu_deg)

    exp_deg = spec.power_relu2_deg if attn_mode == "power_relu2" else spec.attn_exp_deg
    exp_coeffs = fit_attention_exp_chebyshev(attn_mode, spec.attn_logit_range_B, exp_deg)
    inv_lo, inv_hi = float(attn_inv_sum_range[0]), float(attn_inv_sum_range[1])
    inv_coeffs_1d = fit_chebyshev_1d(_np_inv, inv_lo, inv_hi, spec.attn_inv_deg)

    layers_cfg: dict[str, LayerPolyConfig] = {}
    for idx, layer in enumerate(backbone.layers):
        bt = _infer_block_type(layer)
        norm_cfg = NormPolyConfig(deg=spec.norm_deg, v_min=norm_lo, v_max=norm_hi, cheb_coeffs=list(norm_coeffs))

        if bt == "mamba":
            mixer = layer.mixer
            num_heads = int(mixer.num_heads)
            n_groups = int(mixer.n_groups)
            dt_bias_np = mixer.dt_bias.detach().float().cpu().numpy()
            a_log_np = mixer.A_log.detach().float().cpu().numpy()
            dt_limit = resolve_time_step_limit(mixer)

            u_min = [float(b - u_half_width) for b in dt_bias_np]
            u_max = [float(b + u_half_width) for b in dt_bias_np]
            if mamba_decay_mode == "poly_selective":
                dt_c, dA_c = fit_mamba_decay_chebyshev(a_log_np, u_min, u_max, spec.mamba_decay_deg, dt_limit=dt_limit)
                decay_cfg = MambaDecayPolyConfig(
                    mode="poly_selective",
                    deg=spec.mamba_decay_deg,
                    u_min=u_min,
                    u_max=u_max,
                    dt_cheb_coeffs=dt_c,
                    dA_cheb_coeffs=dA_c,
                    static_dt=None,
                    static_dA=None,
                )
            else:
                a_vals = -np.exp(a_log_np.astype(np.float64))
                s_dt = np_dt(dt_bias_np.astype(np.float64), dt_limit)
                s_dA = np.exp(a_vals * s_dt)
                decay_cfg = MambaDecayPolyConfig(
                    mode="static",
                    deg=0,
                    u_min=[],
                    u_max=[],
                    dt_cheb_coeffs=[],
                    dA_cheb_coeffs=[],
                    static_dt=[float(v) for v in s_dt],
                    static_dA=[float(v) for v in s_dA],
                )

            group_norm_cfg = GroupNormPolyConfig(
                deg=spec.norm_deg,
                v_min=[norm_lo] * n_groups,
                v_max=[norm_hi] * n_groups,
                cheb_coeffs=[list(norm_coeffs) for _ in range(n_groups)],
            )
            layers_cfg[str(idx)] = LayerPolyConfig(
                block_type="mamba",
                norm=norm_cfg,
                conv_silu=ActPolyConfig(deg=spec.silu_deg, bound=bound, cheb_coeffs=list(silu_coeffs)),
                gate_silu=ActPolyConfig(deg=spec.silu_deg, bound=bound, cheb_coeffs=list(silu_coeffs)),
                mamba_decay=decay_cfg,
                group_norm=group_norm_cfg,
            )
        elif bt == "mlp":
            layers_cfg[str(idx)] = LayerPolyConfig(
                block_type="mlp",
                norm=norm_cfg,
                relu2=ActPolyConfig(deg=spec.relu2_deg, bound=bound, cheb_coeffs=list(relu2_coeffs)),
            )
        elif bt == "attention":
            mixer = layer.mixer
            num_heads = int(getattr(mixer, "num_heads", getattr(getattr(mixer, "config", None), "num_attention_heads", 1)))
            attn_cfg = AttentionPolyConfig(
                mode=attn_mode,
                shift_m=[float(attn_shift_m)] * num_heads,
                logit_range_B=float(spec.attn_logit_range_B),
                exp_deg=exp_deg,
                exp_cheb_coeffs=list(exp_coeffs),
                inv_deg=spec.attn_inv_deg,
                inv_sum_min=[inv_lo] * num_heads,
                inv_sum_max=[inv_hi] * num_heads,
                inv_cheb_coeffs=[list(inv_coeffs_1d) for _ in range(num_heads)],
            )
            layers_cfg[str(idx)] = LayerPolyConfig(
                block_type="attention",
                norm=norm_cfg,
                attn=attn_cfg,
            )

    cfg = FHECircuitConfig(
        schema_version=SCHEMA_VERSION,
        base_model=str(getattr(getattr(model, "config", None), "_name_or_path", "") or DEFAULT_BASE_MODEL),
        base_revision=DEFAULT_BASE_REVISION,
        preset=preset,
        poly_alpha=float(poly_alpha),
        mamba_decay_mode=mamba_decay_mode,
        attn_mode=attn_mode,
        ring_degree=DEFAULT_RING_DEGREE,
        usable_levels_per_refresh=DEFAULT_USABLE_LEVELS_PER_REFRESH,
        layers=layers_cfg,
        final_norm=NormPolyConfig(deg=spec.norm_deg, v_min=norm_lo, v_max=norm_hi, cheb_coeffs=list(norm_coeffs)),
        learnable_poly_coeffs=learnable_poly_coeffs,
        gamma_span=gamma_span,
    )
    cfg.refresh_summary()
    cfg.validate()
    return cfg
