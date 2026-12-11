"""FHE-compatible polynomial operators and Nemotron-H instance wrappers.

Implements Section 3 of ``fhe_nemotron_master_spec.md``:
- ``PolyReLU2`` (17 MLP layers)
- ``PolySiLU`` (42 sites in 21 Mamba-2 layers)
- ``PolyRMSNorm`` / ``GroupPolyRMSNorm`` (43 block/final norms + 21 Mamba-2 gated group norms)
- ``PolyMamba2Decay`` (per-head Chebyshev selective decay + static ablation)
- ``FHEMLP`` (wraps ``NemotronHMLP`` preserving exact ``up_proj`` / ``down_proj`` keys)
- ``FHEMamba2Mixer`` (parallel log-poly SSD scan for training + pure-poly single-step recurrence)
- ``FHEAttention`` (NoPE bounded poly-exp and power-relu2 attention)

All non-parameter polynomial buffers are registered with ``persistent=False`` and preserved
in fp32 across ``.to(torch.bfloat16)`` calls, ensuring:
1. ``state_dict()`` keys match stock ``NemotronHForCausalLM`` 100% identically when
   ``learnable=False``.
2. No silent bf16 truncation of degree 7 / 15 Chebyshev coefficients.
3. Zero clamping in ``eval()`` mode so evaluation is 100% CKKS-exact.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from competition.fhe_nemotron.schema import (
    ActPolyConfig,
    AttentionPolyConfig,
    GroupNormPolyConfig,
    LayerPolyConfig,
    MambaDecayPolyConfig,
    NormPolyConfig,
    _np_inv,
    _np_relu2,
    _np_rsqrt,
    _np_silu,
    eval_chebyshev_torch,
    fit_attention_exp_chebyshev,
    fit_chebyshev_1d,
    fit_mamba_decay_chebyshev,
    resolve_time_step_limit,
)

_MAX_PADDED_AREA = 1.25
# FHEAttention evaluates its heads in chunks of at most this many scores (1 GiB of fp32 per tensor).
_ATTN_CHUNK_ELEMS = 1 << 28


def _ste_clamp(
    x: torch.Tensor,
    min_val: torch.Tensor | float,
    max_val: torch.Tensor | float,
) -> torch.Tensor:
    """Straight-through clamp used ONLY during training to prevent step-1 polynomial blowup."""
    clamped = torch.clamp(x, min=min_val, max=max_val)
    return x + (clamped - x).detach()


def _ste_cheb_domain_clamp(
    x: torch.Tensor,
    lo: torch.Tensor | float,
    hi: torch.Tensor | float,
    deg: int,
    *,
    positive_only: bool = False,
) -> torch.Tensor:
    """Training-only straight-through clamp in normalized Chebyshev coordinates.

    Because ``T_d(1 + 2/d^2) <= cosh(2) ~= 3.76`` for every degree ``d >= 1``, clamping
    normalized ``t`` to ``[-(1 + 2/d^2), +(1 + 2/d^2)]`` leaves 100% of in-domain inputs
    ``x in [lo, hi]`` completely untouched while preventing high-degree (d=7, d=15)
    polynomials from overflowing to NaN/Inf on extreme step-1 outliers. Disabled in ``eval()``.
    """
    t_max = 1.0 + 2.0 / float(max(deg, 1) ** 2)
    mid = 0.5 * (hi + lo)
    half = 0.5 * (hi - lo) * t_max
    safe_lo = mid - half
    safe_hi = mid + half
    if positive_only:
        if isinstance(lo, torch.Tensor):
            safe_lo = torch.maximum(0.1 * lo, safe_lo)
        else:
            safe_lo = max(0.1 * float(lo), float(safe_lo))
    return _ste_clamp(x, safe_lo, safe_hi)


def _safe_quantile_ratio(values: torch.Tensor) -> float:
    """Robust p99.5 / p0.5 variance ratio for detached telemetry."""
    flat = values.detach().float().reshape(-1)
    flat = flat[torch.isfinite(flat) & (flat > 0.0)]
    if flat.numel() == 0:
        return 1.0
    if flat.numel() < 4:
        lo = float(flat.min().item())
        hi = float(flat.max().item())
        return max(1.0, hi / max(lo, 1e-12))
    # torch.quantile has a 2^24 element limit; subsample deterministically if larger.
    if flat.numel() > 1_000_000:
        step = flat.numel() // 1_000_000
        flat = flat[::step]
    q = torch.quantile(flat, torch.tensor([0.005, 0.995], device=flat.device, dtype=torch.float32))
    lo = max(float(q[0].item()), 1e-12)
    hi = float(q[1].item())
    return max(1.0, hi / lo)


def _torch_dt(u: torch.Tensor, time_step_limit: tuple[float, float]) -> torch.Tensor:
    """The teacher's Mamba-2 step ``clamp(softplus(u), *time_step_limit)``; the stock limit ``(0, inf)`` is a no-op."""
    return torch.clamp(F.softplus(u), min=float(time_step_limit[0]), max=float(time_step_limit[1]))


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _encrypted_mean(values: torch.Tensor, plain: torch.Tensor | None) -> torch.Tensor:
    """Mean of ``values`` over the positions the circuit encrypts: every position unless ``plain`` (broadcastable to
    ``values``) marks a plaintext prefix."""
    if plain is None:
        return values.mean()
    keep = (~plain).expand_as(values).to(values.dtype)
    return (values * keep).sum() / keep.sum().clamp_min(1.0)


class PlaintextPrefix:
    """The positions of the current forward that the circuit evaluates exactly: ``mask`` is ``[batch, seq]``, set by
    the controller's hook on the student's backbone before each forward, ``None`` when no prefix applies."""

    def __init__(self, length: int) -> None:
        self.length = int(length)
        self.mask: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Base class for all FHE polynomial modules
# ---------------------------------------------------------------------------


class FHEPolyModule(nn.Module):
    """Common homotopy, fp32-buffer protection, and aux-loss / telemetry collection."""

    def __init__(self, *, alpha: float = 1.0, train_safety_clamp: bool = True) -> None:
        super().__init__()
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha: float = float(alpha)
        self.collect_aux: bool = False
        self.train_safety_clamp: bool = bool(train_safety_clamp)
        self.prefix: PlaintextPrefix | None = None
        self._aux_losses: dict[str, torch.Tensor] = {}
        self._telemetry: dict[str, float] = {}
        self._exact_fp32_buffers: dict[str, torch.Tensor] = {}

    def _plain_rows(self, x: torch.Tensor) -> torch.Tensor | None:
        """The plaintext-prefix mask over ``x``'s leading (batch, seq) dims, broadcastable to ``x``; ``None`` when no
        prefix applies to this forward."""
        mask = None if self.prefix is None else self.prefix.mask
        if mask is None or x.ndim < 2 or tuple(x.shape[:2]) != tuple(mask.shape):
            return None
        return mask.view(*mask.shape, *(1,) * (x.ndim - 2))

    def _mix(self, exact: torch.Tensor | None, poly: torch.Tensor, plain: torch.Tensor | None) -> torch.Tensor:
        """The homotopy blend at ``self.alpha``, exact wherever ``plain`` is set."""
        out = poly if self.alpha >= 1.0 else (1.0 - self.alpha) * exact + self.alpha * poly
        return out if plain is None else torch.where(plain, exact, out)

    def _register_fp32_buffer(self, name: str, value: torch.Tensor | Sequence[Any] | float) -> None:
        tensor = torch.as_tensor(value, dtype=torch.float32).detach().clone()
        self.register_buffer(name, tensor, persistent=False)
        self._exact_fp32_buffers[name] = tensor.cpu().clone()

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        for name, exact_cpu in self._exact_fp32_buffers.items():
            buf = self._buffers.get(name)
            if buf is not None and not buf.is_meta and buf.dtype in (torch.float16, torch.bfloat16):
                self._buffers[name] = exact_cpu.to(device=buf.device, dtype=torch.float32)
        return result

    def set_alpha(self, alpha: float) -> None:
        val = float(alpha)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = val
        for child in self.children():
            if isinstance(child, FHEPolyModule):
                child.set_alpha(val)

    def set_collect_aux(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.collect_aux = flag
        for child in self.children():
            if isinstance(child, FHEPolyModule):
                child.set_collect_aux(flag)

    def set_train_safety_clamp(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.train_safety_clamp = flag
        for child in self.children():
            if isinstance(child, FHEPolyModule):
                child.set_train_safety_clamp(flag)

    def reset_aux(self) -> None:
        self._aux_losses.clear()
        self._telemetry.clear()
        for child in self.children():
            if isinstance(child, FHEPolyModule):
                child.reset_aux()

    def _record_aux(
        self,
        *,
        var_loss: torch.Tensor | None = None,
        range_loss: torch.Tensor | None = None,
        stab_loss: torch.Tensor | None = None,
        rms_loss: torch.Tensor | None = None,
        telemetry: dict[str, float] | None = None,
    ) -> None:
        self._aux_losses = {}
        if rms_loss is not None:
            self._aux_losses["rms_loss"] = rms_loss
        if var_loss is not None:
            self._aux_losses["var_loss"] = var_loss
        if range_loss is not None:
            self._aux_losses["range_loss"] = range_loss
        if stab_loss is not None:
            self._aux_losses["stab_loss"] = stab_loss
        self._telemetry = dict(telemetry) if telemetry is not None else {}

    def pop_aux_and_telemetry(self) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Pop own recorded differentiable aux losses and detached telemetry (non-recursive)."""
        losses = self._aux_losses
        telemetry = self._telemetry
        self._aux_losses = {}
        self._telemetry = {}
        return losses, telemetry

    def pop_aux_losses(self) -> dict[str, Any]:
        """Pop own differentiable aux losses + detached telemetry counters as a flat dict."""
        losses, telemetry = self.pop_aux_and_telemetry()
        out: dict[str, Any] = {}
        out.update(losses)
        out.update(telemetry)
        return out


# ---------------------------------------------------------------------------
# 3.1 PolyReLU2 & 3.2 PolySiLU
# ---------------------------------------------------------------------------


class _PolyElementwiseAct(FHEPolyModule):
    """Shared base for Chebyshev-approximated elementwise activations on ``[-bound, bound]``."""

    def __init__(
        self,
        deg: int,
        bound: float,
        cheb_coeffs: Sequence[float] | None = None,
        *,
        learnable: bool = False,
        alpha: float = 1.0,
        train_safety_clamp: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, train_safety_clamp=train_safety_clamp)
        if deg < 0:
            raise ValueError(f"deg must be >= 0, got {deg}")
        if not (math.isfinite(bound) and bound > 0.0):
            raise ValueError(f"bound must be finite > 0, got {bound}")
        self.deg = int(deg)
        self.bound = float(bound)
        self.learnable = bool(learnable)
        # Training only: L_range pulls |x| below this target instead of 0.95 * bound (0: no target).
        self.act_target = 0.0

        if cheb_coeffs is None:
            fitted = fit_chebyshev_1d(self._np_exact, -self.bound, self.bound, self.deg)
        else:
            fitted = [float(c) for c in cheb_coeffs]
            if len(fitted) != self.deg + 1:
                raise ValueError(f"Expected {self.deg + 1} cheb_coeffs, got {len(fitted)}")

        if self.learnable:
            self.cheb_coeffs = nn.Parameter(torch.tensor(fitted, dtype=torch.float32))
        else:
            self._register_fp32_buffer("cheb_coeffs", fitted)

    def _np_exact(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _torch_exact(self, x_fp32: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.to(torch.float32)
        plain = self._plain_rows(x_f)

        if self.collect_aux:
            abs_x = x_f.abs()
            ref = self.act_target if self.act_target > 0 else 0.95 * self.bound
            range_loss = _encrypted_mean(F.relu(abs_x / ref - 1.0).square(), plain)
            oor = float(_encrypted_mean((abs_x > self.bound).float(), plain).item())
            enc_abs = abs_x.detach() if plain is None else abs_x.detach().masked_fill(plain, 0.0)
            self._record_aux(
                range_loss=range_loss,
                telemetry={"out_of_range_frac": oor, "out_of_range_act_frac": oor, "abs_max": float(enc_abs.max())},
            )

        if self.alpha <= 0.0:
            return self._torch_exact(x_f).to(orig_dtype)

        x_eval = (
            _ste_cheb_domain_clamp(x_f, -self.bound, self.bound, self.deg)
            if (self.training and self.train_safety_clamp)
            else x_f
        )
        if plain is not None:  # exact there; keep the unselected polynomial finite (see PolyRMSNorm._inv_rms)
            x_eval = torch.where(plain, torch.zeros_like(x_eval), x_eval)
        poly = eval_chebyshev_torch(x_eval, -self.bound, self.bound, self.cheb_coeffs, cast_back=False)
        exact = self._torch_exact(x_f) if (self.alpha < 1.0 or plain is not None) else None
        return self._mix(exact, poly, plain).to(orig_dtype)


class PolyReLU2(_PolyElementwiseAct):
    """Chebyshev polynomial approximation of ``ReLU(x)^2`` on ``[-bound, bound]``."""

    def _np_exact(self, u: np.ndarray) -> np.ndarray:
        return _np_relu2(u)

    def _torch_exact(self, x_fp32: torch.Tensor) -> torch.Tensor:
        return F.relu(x_fp32).square()


class PolySiLU(_PolyElementwiseAct):
    """Chebyshev polynomial approximation of ``SiLU(x) = x * sigmoid(x)`` on ``[-bound, bound]``."""

    def _np_exact(self, u: np.ndarray) -> np.ndarray:
        return _np_silu(u)

    def _torch_exact(self, x_fp32: torch.Tensor) -> torch.Tensor:
        return F.silu(x_fp32)


# ---------------------------------------------------------------------------
# 3.4 PolyRMSNorm & GroupPolyRMSNorm
# ---------------------------------------------------------------------------


class PolyRMSNorm(FHEPolyModule):
    """Chebyshev polynomial RMSNorm supporting both standard and Mamba-2 gated group norms.

    Reuses ``orig_norm.weight`` directly as ``self.weight`` so checkpoint ``state_dict`` keys
    remain 100% identical to stock ``NemotronHRMSNorm`` / ``MambaRMSNormGated``.
    """

    def __init__(
        self,
        orig_norm: nn.Module,
        deg: int,
        v_min: float | Sequence[float],
        v_max: float | Sequence[float],
        cheb_coeffs: Sequence[float] | Sequence[Sequence[float]] | None = None,
        group_size: int | None = None,
        gate_poly: PolySiLU | None = None,
        *,
        learnable: bool = False,
        alpha: float = 1.0,
        gamma_span: float = 0.1,
        train_safety_clamp: bool = True,
        newton_steps: int = 0,
    ) -> None:
        super().__init__(alpha=alpha, train_safety_clamp=train_safety_clamp)
        if not hasattr(orig_norm, "weight"):
            raise ValueError(f"orig_norm {type(orig_norm).__name__} has no `.weight` parameter")

        # Keep exact Parameter reference directly on self (zero key prefix change!).
        self.weight: nn.Parameter = orig_norm.weight
        self.variance_epsilon: float = float(getattr(orig_norm, "variance_epsilon", getattr(orig_norm, "eps", 1e-5)))
        self.eps: float = self.variance_epsilon
        self.deg: int = int(deg)
        self.newton_steps: int = int(newton_steps)
        self.learnable: bool = bool(learnable)
        self.gamma_span: float = float(gamma_span)
        # Training: also record L_rms, pulling each normalized amplitude sqrt(v) p(v) toward 1 (for a static norm,
        # each token's rms toward 1/c), so a norm can become a constant scale.
        self.rms_anchor: bool = False

        resolved_group_size = group_size if group_size is not None else getattr(orig_norm, "group_size", None)
        self.group_size: int | None = int(resolved_group_size) if resolved_group_size is not None else None
        self.norm_before_gate: bool = bool(getattr(orig_norm, "norm_before_gate", False))
        self.gate_poly: PolySiLU | None = gate_poly

        hidden_size = int(self.weight.numel())
        if self.group_size is not None:
            if hidden_size % self.group_size != 0:
                raise ValueError(f"hidden_size ({hidden_size}) not divisible by group_size ({self.group_size})")
            self.n_groups = hidden_size // self.group_size
            lo_list = [float(v_min)] * self.n_groups if isinstance(v_min, (int, float)) else [float(v) for v in v_min]
            hi_list = [float(v_max)] * self.n_groups if isinstance(v_max, (int, float)) else [float(v) for v in v_max]
            if len(lo_list) != self.n_groups or len(hi_list) != self.n_groups:
                raise ValueError(
                    f"GroupPolyRMSNorm expected {self.n_groups} groups, got len(v_min)={len(lo_list)}, len(v_max)={len(hi_list)}"
                )
            if cheb_coeffs is None:
                coeffs_2d = [fit_chebyshev_1d(_np_rsqrt, lo, hi, self.deg) for lo, hi in zip(lo_list, hi_list)]
            elif len(cheb_coeffs) > 0 and not isinstance(cheb_coeffs[0], (list, tuple, np.ndarray, torch.Tensor)):
                row = [float(c) for c in cheb_coeffs]  # type: ignore[arg-type]
                coeffs_2d = [list(row) for _ in range(self.n_groups)]
            else:
                coeffs_2d = [[float(c) for c in row] for row in cheb_coeffs]  # type: ignore[union-attr]
            if len(coeffs_2d) != self.n_groups or any(len(r) != self.deg + 1 for r in coeffs_2d):
                raise ValueError(f"Expected cheb_coeffs shape ({self.n_groups}, {self.deg + 1})")

            self._register_fp32_buffer("v_min_buf", lo_list)
            self._register_fp32_buffer("v_max_buf", hi_list)
            if self.learnable:
                self.cheb_coeffs = nn.Parameter(torch.tensor(coeffs_2d, dtype=torch.float32))
            else:
                self._register_fp32_buffer("cheb_coeffs", coeffs_2d)
        else:
            self.n_groups = 1
            lo_val = float(v_min[0] if isinstance(v_min, Sequence) else v_min)
            hi_val = float(v_max[0] if isinstance(v_max, Sequence) else v_max)
            if not (0.0 < lo_val < hi_val):
                raise ValueError(f"PolyRMSNorm requires 0 < v_min < v_max, got [{lo_val}, {hi_val}]")
            if cheb_coeffs is None:
                coeffs_1d = fit_chebyshev_1d(_np_rsqrt, lo_val, hi_val, self.deg)
            else:
                coeffs_1d = [float(c) for c in cheb_coeffs]  # type: ignore[arg-type]
                if len(coeffs_1d) != self.deg + 1:
                    raise ValueError(f"Expected {self.deg + 1} cheb_coeffs, got {len(coeffs_1d)}")
            self._register_fp32_buffer("v_min_buf", torch.tensor(lo_val, dtype=torch.float32))
            self._register_fp32_buffer("v_max_buf", torch.tensor(hi_val, dtype=torch.float32))
            if self.learnable:
                self.cheb_coeffs = nn.Parameter(torch.tensor(coeffs_1d, dtype=torch.float32))
            else:
                self._register_fp32_buffer("cheb_coeffs", coeffs_1d)

        # Match device of original weights immediately (buffers remain fp32).
        dev = self.weight.device
        if not self.weight.is_meta and dev.type != "cpu":
            self.to(device=dev)

    def _apply_gate(self, gate: torch.Tensor) -> torch.Tensor:
        if self.gate_poly is not None:
            return self.gate_poly(gate).to(torch.float32)
        return F.silu(gate.to(torch.float32))

    def _compute_var_loss(self, v: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        """Compute Bel-0 variance-range compression loss and detached telemetry on raw ``v``."""
        v_lo = self.v_min_buf.to(device=v.device, dtype=torch.float32)
        v_hi = self.v_max_buf.to(device=v.device, dtype=torch.float32)
        mid = 0.5 * (v_lo + v_hi)
        lo_target = torch.minimum(1.05 * v_lo, mid)
        hi_target = torch.maximum(0.95 * v_hi, mid)
        # A calibration may set a tighter training target than the domain (seq_calibrate: the variance it observed).
        if "var_hi_buf" in self._buffers:
            hi_target = self.var_hi_buf.to(device=v.device, dtype=torch.float32)

        # Relative to the domain: block variances span 1e-4 to 1e3 across layers, so an absolute hinge would vanish on
        # the first layers and swamp the loss on the last.
        hinge = F.relu(v / hi_target - 1.0).square().mean() + F.relu(1.0 - v / lo_target).square().mean()
        log_v = torch.log(v.clamp_min(1e-12))
        if self.group_size is not None:
            flat_g = log_v.reshape(-1, self.n_groups)
            span_var = flat_g.var(dim=0, unbiased=False).mean() if flat_g.shape[0] > 1 else log_v.new_zeros(())
            # Per-group variance ratios, aggregated by median across groups.
            v_g = v.detach().reshape(-1, self.n_groups)
            ratios = [_safe_quantile_ratio(v_g[:, g]) for g in range(self.n_groups)]
            var_ratio = float(np.median(ratios))
        else:
            flat = log_v.reshape(-1)
            span_var = flat.var(unbiased=False) if flat.numel() > 1 else log_v.new_zeros(())
            var_ratio = _safe_quantile_ratio(v)

        var_loss = hinge + self.gamma_span * span_var
        oor = float(((v > v_hi) | (v < v_lo)).float().mean().item())
        return var_loss, oor, var_ratio

    def _poly_inv_rms(self, v: torch.Tensor) -> torch.Tensor:
        """The circuit's ``v^-1/2``: the Chebyshev series, then the Newton steps."""
        y = eval_chebyshev_torch(v, self.v_min_buf, self.v_max_buf, self.cheb_coeffs, cast_back=False)
        for _ in range(self.newton_steps):
            y = 0.5 * y * (3.0 - v * y.square())
        return y

    def _inv_rms(self, v: torch.Tensor) -> torch.Tensor:
        """``v^-1/2`` for variances ``v`` (``[..., 1]`` or ``[..., n_groups]``), recording ``L_var`` and telemetry over
        the encrypted positions."""
        plain = self._plain_rows(v)
        v_enc = v if plain is None else v[~plain[..., 0].expand(v.shape[:-1])]
        if self.collect_aux and v_enc.numel() > 0:
            var_loss, oor, var_ratio = self._compute_var_loss(v_enc.squeeze(-1) if self.group_size is None else v_enc)
            telemetry = {"out_of_range_frac": oor, "out_of_range_norm_frac": oor, "var_ratio": var_ratio}
            rms_loss = None
            if self.rms_anchor:
                h = v_enc.sqrt() * self._poly_inv_rms(v_enc)
                rms_loss = (h - 1.0).square().mean()
                q = torch.quantile(h.detach().flatten(), torch.tensor([0.01, 0.99], device=h.device))
                telemetry |= {"h_p01": float(q[0]), "h_p99": float(q[1]), "h_max": float(h.detach().max())}
            self._record_aux(var_loss=var_loss, rms_loss=rms_loss, telemetry=telemetry)
        guard = self.training and self.train_safety_clamp
        exact = torch.rsqrt(v) if (self.alpha < 1.0 or plain is not None or guard) else None
        if self.alpha <= 0.0:
            return exact
        # Plaintext-prefix positions take the exact value; evaluating the polynomial on their (often massive) variances
        # would overflow and send 0 * inf = NaN back through the unselected branch.
        v_poly = v if plain is None else torch.where(plain, 0.5 * (self.v_min_buf + self.v_max_buf), v)
        poly_inv = self._poly_inv_rms(v_poly)
        if guard:
            # Training only: a variance outside the domain takes the exact rsqrt, as a clamped polynomial would stop
            # normalizing and let activations compound across layers; L_var pulls it back in. Eval never does this.
            outside = (v < self.v_min_buf) | (v > self.v_max_buf)
            poly_inv = torch.where(outside, exact, poly_inv)
        return self._mix(exact, poly_inv, plain)

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)

        if gate is not None and not self.norm_before_gate:
            x = x * self._apply_gate(gate)

        if self.group_size is not None:
            orig_shape = x.shape
            x_g = x.reshape(*orig_shape[:-1], self.n_groups, self.group_size)
            v = x_g.square().mean(dim=-1) + self.variance_epsilon  # [..., n_groups]
            inv_rms = self._inv_rms(v)
            out = (x_g * inv_rms.unsqueeze(-1)).reshape(orig_shape)
        else:
            v = x.square().mean(dim=-1, keepdim=True) + self.variance_epsilon  # [..., 1]
            out = x * self._inv_rms(v)

        out = out * self.weight.to(torch.float32)

        if gate is not None and self.norm_before_gate:
            out = out * self._apply_gate(gate)

        return out.to(input_dtype)


class GroupPolyRMSNorm(PolyRMSNorm):
    """Explicit alias/subclass for Mamba-2 8-group gated polynomial RMSNorm."""

    def __init__(
        self,
        orig_norm: nn.Module,
        deg: int,
        v_min: Sequence[float],
        v_max: Sequence[float],
        cheb_coeffs: Sequence[Sequence[float]] | None = None,
        group_size: int | None = None,
        gate_poly: PolySiLU | None = None,
        *,
        learnable: bool = False,
        alpha: float = 1.0,
        gamma_span: float = 0.1,
        train_safety_clamp: bool = True,
        newton_steps: int = 0,
    ) -> None:
        resolved_gs = group_size if group_size is not None else getattr(orig_norm, "group_size", None)
        if resolved_gs is None:
            raise ValueError("GroupPolyRMSNorm requires a non-None group_size")
        super().__init__(
            orig_norm=orig_norm,
            deg=deg,
            v_min=v_min,
            v_max=v_max,
            cheb_coeffs=cheb_coeffs,
            group_size=resolved_gs,
            gate_poly=gate_poly,
            learnable=learnable,
            alpha=alpha,
            gamma_span=gamma_span,
            train_safety_clamp=train_safety_clamp,
            newton_steps=newton_steps,
        )


# ---------------------------------------------------------------------------
# 3.3 PolyMamba2Decay & FHEMamba2Mixer
# ---------------------------------------------------------------------------


class ScanDecay(NamedTuple):
    """The decay the parallel scan multiplies: ``log|dA|`` (0 where ``dA == 0``) and the masks of negative and of zero
    ``dA`` (``None``: there are none). A product ``prod dA`` over a run is ``exp(sum log|dA|)`` times the parity of its
    negatives, and 0 if the run holds a zero."""

    log_abs: torch.Tensor
    negative: torch.Tensor | None = None
    zero: torch.Tensor | None = None


def _any_or_none(mask: torch.Tensor | None) -> torch.Tensor | None:
    return mask if mask is not None and bool(mask.any()) else None


class PolyMamba2Decay(FHEPolyModule):
    """Per-head Chebyshev discretization for Mamba-2 ``dt = Q_h(u)`` and ``dA = P_h(u)``.

    Supports:
    - ``mode="poly_selective"``: per-head Chebyshev polynomials on ``[u_min[h], u_max[h]]``.
    - ``mode="static"``: depth-0 per-head constant decay (learned via ``dt_bias`` / ``A_log``
      during training; frozen constants ``static_dt`` / ``static_dA`` at eval).
    """

    def __init__(
        self,
        cfg: MambaDecayPolyConfig,
        *,
        num_heads: int,
        learnable: bool = False,
        alpha: float = 1.0,
        train_safety_clamp: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, train_safety_clamp=train_safety_clamp)
        self.mode: str = str(cfg.mode)
        self.deg: int = int(cfg.deg)
        self.num_heads: int = int(num_heads)
        self.learnable: bool = bool(learnable)

        if self.mode == "poly_selective":
            if len(cfg.u_min) != self.num_heads or len(cfg.u_max) != self.num_heads:
                raise ValueError(f"Expected {self.num_heads} heads for mamba_decay, got {len(cfg.u_min)}")
            self._register_fp32_buffer("u_min", cfg.u_min)
            self._register_fp32_buffer("u_max", cfg.u_max)
            if self.learnable:
                self.dt_cheb_coeffs = nn.Parameter(torch.tensor(cfg.dt_cheb_coeffs, dtype=torch.float32))
                self.dA_cheb_coeffs = nn.Parameter(torch.tensor(cfg.dA_cheb_coeffs, dtype=torch.float32))
            else:
                self._register_fp32_buffer("dt_cheb_coeffs", cfg.dt_cheb_coeffs)
                self._register_fp32_buffer("dA_cheb_coeffs", cfg.dA_cheb_coeffs)
        elif self.mode == "static":
            if cfg.static_dt is not None and cfg.static_dA is not None:
                if len(cfg.static_dt) != self.num_heads or len(cfg.static_dA) != self.num_heads:
                    raise ValueError(f"Expected {self.num_heads} static decay entries, got {len(cfg.static_dt)}")
                self._register_fp32_buffer("static_dt", cfg.static_dt)
                self._register_fp32_buffer("static_dA", cfg.static_dA)
                self._has_static_buffers = True
            else:
                self._has_static_buffers = False
        else:
            raise ValueError(f"Unknown MambaDecayPolyConfig mode {self.mode!r}")

    def _compute_exact(
        self,
        u: torch.Tensor,
        A_log: torch.Tensor,
        time_step_limit: tuple[float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt_exact = _torch_dt(u, time_step_limit)
        a_val = -torch.exp(A_log.to(torch.float32))
        log_dA_exact = dt_exact * a_val
        dA_exact = torch.exp(log_dA_exact)
        return dt_exact, dA_exact, log_dA_exact

    def _compute_poly(
        self,
        u: torch.Tensor,
        dt_bias: torch.Tensor,
        A_log: torch.Tensor,
        time_step_limit: tuple[float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(dt, dA, log_dA)``; ``log_dA`` is exact for static decay and ``None`` for the polynomial."""
        if self.mode == "poly_selective":
            u_lo = self.u_min.to(device=u.device, dtype=torch.float32)
            u_hi = self.u_max.to(device=u.device, dtype=torch.float32)
            if self.training and self.train_safety_clamp:
                u_eval = _ste_cheb_domain_clamp(u, u_lo, u_hi, self.deg)
            else:
                u_eval = u
            plain = self._plain_rows(u)
            if plain is not None:  # exact there; keep the unselected polynomial finite (see PolyRMSNorm._inv_rms)
                u_eval = torch.where(plain, 0.5 * (u_lo + u_hi), u_eval)
            dt_poly = eval_chebyshev_torch(u_eval, u_lo, u_hi, self.dt_cheb_coeffs, cast_back=False)
            dA_poly = eval_chebyshev_torch(u_eval, u_lo, u_hi, self.dA_cheb_coeffs, cast_back=False)
            return dt_poly, dA_poly, None

        # mode == "static": per-head plaintext constants, so the scan's log takes no clamp.
        a_val = -torch.exp(A_log.to(device=u.device, dtype=torch.float32))
        if self._has_static_buffers and not self.training:
            dt_s = self.static_dt.to(device=u.device, dtype=torch.float32)
            dA_s = self.static_dA.to(device=u.device, dtype=torch.float32)
        else:
            dt_s = _torch_dt(dt_bias.to(torch.float32), time_step_limit)
            dA_s = torch.exp(a_val * dt_s)
        # Broadcast per-head constants to u.shape (..., H)
        view_shape = (1,) * (u.ndim - 1) + (self.num_heads,)
        return tuple(c.view(view_shape).expand_as(u) for c in (dt_s, dA_s, a_val * dt_s))

    def forward(
        self,
        dt_raw: torch.Tensor,
        dt_bias: torch.Tensor,
        A_log: torch.Tensor,
        time_step_limit: tuple[float, float] = (0.0, float("inf")),
        *,
        need_log_dA: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, ScanDecay | None]:
        """Compute ``(dt_eff, dA_eff, scan_decay)`` in fp32; ``scan_decay`` (the parallel scan's input) is ``None``
        unless ``need_log_dA``.

        When ``self.alpha == 1.0`` and ``need_log_dA=False`` (single-step CKKS recurrence),
        executes strictly zero ``log``, ``exp``, or ``softplus`` operations!
        """
        u = dt_raw.to(torch.float32) + dt_bias.to(torch.float32)
        plain = self._plain_rows(u)

        if self.alpha <= 0.0:
            dt_exact, dA_exact, log_dA_exact = self._compute_exact(u, A_log, time_step_limit)
            if self.collect_aux:
                self._record_decay_aux(u, dt_exact, dA_exact, A_log, time_step_limit, plain)
            return dt_exact, dA_exact, (ScanDecay(log_dA_exact) if need_log_dA else None)

        dt_poly, dA_poly, log_dA_poly = self._compute_poly(u, dt_bias, A_log, time_step_limit)

        if self.collect_aux:
            self._record_decay_aux(u, dt_poly, dA_poly, A_log, time_step_limit, plain)

        if self.alpha >= 1.0 and plain is None:
            scan = None
            if need_log_dA:
                scan = ScanDecay(log_dA_poly) if log_dA_poly is not None else self._scan_decay(dA_poly)
            return dt_poly, dA_poly, scan

        dt_exact, dA_exact, log_dA_exact = self._compute_exact(u, A_log, time_step_limit)
        dt_eff = self._mix(dt_exact, dt_poly, plain)
        dA_eff = self._mix(dA_exact, dA_poly, plain)
        scan = None
        if need_log_dA and self.alpha >= 1.0 and log_dA_poly is not None:
            scan = ScanDecay(torch.where(plain, log_dA_exact, log_dA_poly))
        elif need_log_dA:
            scan = self._scan_decay(dA_eff, plain, log_dA_exact)
        return dt_eff, dA_eff, scan

    def _scan_decay(
        self, dA: torch.Tensor, plain: torch.Tensor | None = None, log_exact: torch.Tensor | None = None
    ) -> ScanDecay:
        """The scan's view of a polynomial or blended ``dA`` (exact ``log_exact`` on ``plain`` rows). Out of training
        nothing is clamped, so prefill is the CKKS recurrence decode runs, for ``dA`` anywhere: negative, zero, above
        1, or within 1e-5 of 1 (heads of 028bf61e keep ``dA = 1 - 3e-9``). Training keeps the clamp that bounds the
        log's gradient."""
        if self.training:
            log_abs, negative, zero = torch.log(torch.clamp(dA, min=1e-4, max=0.99999)), None, None
        else:
            negative, zero = dA < 0, dA == 0
            log_abs = torch.log(torch.where(zero, torch.ones_like(dA), dA.abs()))
        if plain is not None:
            log_abs = torch.where(plain, log_exact, log_abs)
            zero = None if zero is None else zero & ~plain
        return ScanDecay(log_abs, _any_or_none(negative), _any_or_none(zero))

    def _record_decay_aux(
        self,
        u: torch.Tensor,
        dt_val: torch.Tensor,
        dA_val: torch.Tensor,
        A_log: torch.Tensor,
        time_step_limit: tuple[float, float],
        plain: torch.Tensor | None,
    ) -> None:
        if self.mode == "poly_selective":
            u_lo = self.u_min.to(device=u.device, dtype=torch.float32)
            u_hi = self.u_max.to(device=u.device, dtype=torch.float32)
            # L_stab keeps Q_h and P_h inside the range the exact step takes on the calibrated domain:
            # dt is increasing in u and dA decreasing, so the domain's ends bound both.
            dt_lo, dt_hi = _torch_dt(u_lo, time_step_limit), _torch_dt(u_hi, time_step_limit)
            a_val = -torch.exp(A_log.detach().to(device=u.device, dtype=torch.float32))
            dA_lo, dA_hi = torch.exp(a_val * dt_hi), torch.exp(a_val * dt_lo)
            stab = (
                F.relu(dA_val - dA_hi).square()
                + F.relu(dA_lo - dA_val).square()
                + F.relu(dt_lo - dt_val).square()
                + F.relu(dt_val - dt_hi).square()
            )
            stab_loss = _encrypted_mean(stab, plain)
            range_loss = _encrypted_mean(F.relu(u - u_hi).square() + F.relu(u_lo - u).square(), plain)
            oor = float(_encrypted_mean(((u > u_hi) | (u < u_lo)).float(), plain).item())
        else:
            # Static decay is softplus/exp of plaintext per-head constants: always inside (0, 1).
            stab_loss = dt_val.new_zeros(())
            range_loss = dt_val.new_zeros(())
            oor = 0.0
        self._record_aux(
            range_loss=range_loss,
            stab_loss=stab_loss,
            telemetry={"out_of_range_frac": oor, "out_of_range_act_frac": oor},
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch Grouped Chunked SSD Scan (compatible with Halo seq_idx packing)
# ---------------------------------------------------------------------------


def _pad_seq_dim1(tensor: torch.Tensor, pad_size: int) -> torch.Tensor:
    if pad_size == 0:
        return tensor
    if tensor.ndim == 4:
        return F.pad(tensor, (0, 0, 0, 0, 0, pad_size, 0, 0))
    if tensor.ndim == 3:
        return F.pad(tensor, (0, 0, 0, pad_size, 0, 0))
    raise ValueError(f"Expected 3D or 4D tensor for seq padding, got shape {tuple(tensor.shape)}")


def _reshape_chunks(tensor: torch.Tensor, pad_size: int, chunk_size: int) -> torch.Tensor:
    padded = _pad_seq_dim1(tensor, pad_size)
    if padded.ndim == 3:
        return padded.reshape(padded.shape[0], -1, chunk_size, padded.shape[2])
    return padded.reshape(padded.shape[0], -1, chunk_size, padded.shape[2], padded.shape[3])


def _segment_sum(x: torch.Tensor) -> torch.Tensor:
    """Stable lower-triangular segment sum matching Nemotron-H's SSD formulation."""
    chunk_size = x.size(-1)
    expanded = x[..., None].expand(*x.size(), chunk_size)
    tril_strict = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=-1)
    masked = expanded.masked_fill(~tril_strict, 0.0)
    segsum = torch.cumsum(masked, dim=-2)
    tril_incl = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=0)
    return segsum.masked_fill(~tril_incl, float("-inf"))


def _times_sign(x: torch.Tensor, negatives: torch.Tensor | None, zeros: torch.Tensor | None) -> torch.Tensor:
    """``x`` times ``(-1)^negatives``, and 0 where ``zeros > 0`` (integer counts per run; ``None``: none); in place
    without autograd (each factor is as large as the scan's ``[B, H, C, L, L]`` decay matrix)."""
    factor = None
    if negatives is not None:
        factor = torch.remainder(negatives, 2.0).mul_(-2.0).add_(1.0)
    if zeros is not None:
        nonzero = (zeros == 0).to(x.dtype)
        factor = nonzero if factor is None else factor.mul_(nonzero)
    if factor is None:
        return x
    return x * factor if torch.is_grad_enabled() else x.mul_(factor)


def _runs(cumsum: torch.Tensor | None) -> torch.Tensor | None:
    """``[..., t, s]`` = count over ``(s, t]`` from a running count along the last dim, as ``_segment_sum`` indexes."""
    return None if cumsum is None else cumsum[..., :, None] - cumsum[..., None, :]


def _fhe_grouped_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    log_dA: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    initial_states: torch.Tensor | None = None,
    dA_negative: torch.Tensor | None = None,
    dA_zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped chunked SSD scan in fp32 taking pre-computed ``dt`` and ``ScanDecay``'s ``log_dA``, ``dA_negative`` and
    ``dA_zero``.

    Because ``prod_{k=s+1}^t dA_k`` is ``exp(sum log|dA_k|)`` times its negatives' parity, or 0 when the run holds a
    zero, this parallel scan is algebraically identical to the pure-polynomial autoregressive recurrence
    ``h_t = P_h(u_t) h_{t-1} + Q_h(u_t) B_t x_t`` for any real ``dA``.
    """
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    heads_per_group = heads // groups

    x_raw = hidden_states.to(torch.float32)
    dt_f = dt.to(torch.float32)
    log_dA_f = log_dA.to(torch.float32)
    B_f = B.to(torch.float32)
    C_f = C.to(torch.float32)
    D_f = D.to(device=x_raw.device, dtype=torch.float32)

    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D_f.view(1, 1, heads, 1) * _pad_seq_dim1(x_raw, pad_size)

    x_c = _reshape_chunks(x_raw * dt_f.unsqueeze(-1), pad_size, chunk_size)
    A_c = _reshape_chunks(log_dA_f, pad_size, chunk_size)
    B_c = _reshape_chunks(B_f, pad_size, chunk_size)
    C_c = _reshape_chunks(C_f, pad_size, chunk_size)

    chunks = x_c.shape[1]
    A_c = A_c.permute(0, 3, 1, 2)  # [B, H, C, L]
    A_cumsum = torch.cumsum(A_c, dim=-1)
    # Negative and zero dA counted like log|dA| (exact integers in fp32).
    neg_cs, zero_cs = (
        None if mask is None
        else torch.cumsum(_reshape_chunks(mask.to(torch.float32), pad_size, chunk_size).permute(0, 3, 1, 2), dim=-1)
        for mask in (dA_negative, dA_zero)
    )

    # 1. Intra-chunk diagonal blocks
    L_mat = torch.exp(_segment_sum(A_c))
    L_mat = _times_sign(L_mat, _runs(neg_cs), _runs(zero_cs))
    G = torch.einsum("bclgn,bcsgn->bclsg", C_c, B_c)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L_mat.permute(0, 2, 3, 4, 1)
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x_c)

    # 2. End-of-chunk states
    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    decay = _times_sign(decay, *(None if cs is None else cs[..., -1:] - cs for cs in (neg_cs, zero_cs)))
    decay = decay.permute(0, 2, 3, 1)[..., None]
    x_decay = (x_c * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B_c, x_decay).reshape(batch, chunks, heads, head_dim, state_size)

    # 3. Inter-chunk recurrence
    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(device=states.device, dtype=states.dtype)
    )
    decay_chunk = torch.exp(_segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    decay_chunk = _times_sign(
        decay_chunk, *(None if cs is None else _runs(torch.cumsum(F.pad(cs[..., -1], (1, 0)), dim=-1))
                       for cs in (neg_cs, zero_cs))
    )
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", decay_chunk.transpose(1, 3), joined)
    states_in, final_state = new_states[:, :-1], new_states[:, -1]

    # 4. State -> output off-diagonal blocks
    grouped_states = states_in.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    into_chunk = _times_sign(torch.exp(A_cumsum), neg_cs, zero_cs)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C_c, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * into_chunk.permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _seq_idx_doc_lengths(seq_idx: torch.Tensor) -> tuple[tuple[int, ...], ...]:
    """Compute run lengths of contiguous document IDs for each row in ``seq_idx`` ``[B, T]``."""
    per_row: list[tuple[int, ...]] = []
    seq_cpu = seq_idx.detach().cpu().tolist()
    for row in seq_cpu:
        if not row:
            per_row.append(())
            continue
        lengths: list[int] = []
        cur_id = row[0]
        cur_len = 1
        for val in row[1:]:
            if val == cur_id:
                cur_len += 1
            else:
                lengths.append(cur_len)
                cur_id = val
                cur_len = 1
        lengths.append(cur_len)
        per_row.append(tuple(lengths))
    return tuple(per_row)


def _padded_doc_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for idx in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (tokens + lengths[idx]):
            batches[-1].append(idx)
            tokens += lengths[idx]
        else:
            batches.append([idx])
            tokens = lengths[idx]
    return tuple(tuple(b) for b in batches)


def _fhe_document_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    log_dA: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    dA_negative: torch.Tensor | None = None,
    dA_zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked SSD scan with Halo-compatible multi-document ``seq_idx`` isolation and fp32 guard."""
    device_type = hidden_states.device.type if hidden_states.device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    with torch.autocast(device_type, enabled=False):
        if seq_idx is not None:
            lengths_per_row = _seq_idx_doc_lengths(seq_idx)
            if sum(len(r) for r in lengths_per_row) > hidden_states.shape[0]:
                if initial_states is not None:
                    raise ValueError(
                        "Packed multi-document rows (seq_idx) cannot carry an initial_states cache."
                    )
                # As floats, so a short document's padding pads them with zeros like the other tensors.
                masks = [torch.zeros_like(log_dA) if m is None else m.to(log_dA.dtype) for m in (dA_negative, dA_zero)]
                tensors = (hidden_states, dt, log_dA, B, C, *masks)
                pieces = [
                    [
                        seg
                        for row_t, row_lens in zip(t.unbind(0), lengths_per_row)
                        for seg in row_t.split(row_lens, dim=0)
                    ]
                    for t in tensors
                ]
                flat_lengths = [length for row_lens in lengths_per_row for length in row_lens]
                outputs: list[torch.Tensor | None] = [None] * len(flat_lengths)
                for batch_indices in _padded_doc_batches(flat_lengths):
                    longest = flat_lengths[batch_indices[0]]
                    batched = []
                    for part in pieces:
                        stacked = torch.stack(
                            [
                                part[i]
                                if part[i].shape[0] == longest
                                else F.pad(part[i], (0, 0) * (part[i].ndim - 1) + (0, longest - part[i].shape[0]))
                                for i in batch_indices
                            ],
                            dim=0,
                        )
                        batched.append(stacked)
                    scanned, _ = _fhe_grouped_chunk_scan(
                        batched[0], batched[1], batched[2], batched[3], batched[4], chunk_size, D, initial_states=None,
                        dA_negative=batched[5] if dA_negative is not None else None,
                        dA_zero=batched[6] if dA_zero is not None else None,
                    )
                    for idx_doc, row_out in zip(batch_indices, scanned.unbind(0)):
                        outputs[idx_doc] = row_out[: flat_lengths[idx_doc]]
                out_cat = torch.cat([o for o in outputs if o is not None], dim=0).reshape(hidden_states.shape)
                return out_cat, None
        return _fhe_grouped_chunk_scan(
            hidden_states, dt, log_dA, B, C, chunk_size, D, initial_states=initial_states, dA_negative=dA_negative,
            dA_zero=dA_zero,
        )


def _causal_conv1d_isolated(
    conv1d: nn.Conv1d,
    x: torch.Tensor,
    seq_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Depthwise causal conv1d on ``[B, T, C]``, isolating packed documents if ``seq_idx`` has >1 doc/row."""
    seq_len = x.shape[1]
    if seq_idx is None or seq_len <= 1 or bool((seq_idx[:, 1:] == seq_idx[:, :-1]).all().item()):
        return conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)

    # Depthwise weights: [C, 1, K] where index K-1 is tap shift=0 (current token).
    weight = conv1d.weight.squeeze(1)  # [C, K]
    k_size = weight.shape[-1]
    out = x * weight[:, k_size - 1].to(x.dtype)
    for shift in range(1, k_size):
        if shift >= seq_len:
            break
        same_doc = seq_idx[:, shift:] == seq_idx[:, :-shift]
        shifted_x = F.pad(x[:, :-shift, :] * same_doc.unsqueeze(-1).to(x.dtype), (0, 0, shift, 0))
        out = out + shifted_x * weight[:, k_size - 1 - shift].to(x.dtype)
    if conv1d.bias is not None:
        out = out + conv1d.bias.to(x.dtype)
    return out


# ---------------------------------------------------------------------------
# Unified Cache Helpers (supports transformers 5.x AND HF auto_map caches)
# ---------------------------------------------------------------------------


def _linear_attention_layer(cache: Any, layer_idx: int) -> Any | None:
    """The layer of a transformers >= 5.2x ``DynamicCache`` that holds ``layer_idx``'s Mamba states, or ``None``. Its
    states sit in dicts keyed by state index and its ``has_previous_state`` flags flip only through the cache's
    ``update_conv_state`` / ``update_recurrent_state``: assigning its states directly leaves every decode step looking
    like a fresh sequence, with the conv window zeroed and the SSM state dropped."""
    layers = getattr(cache, "layers", None)
    if layers is None or layer_idx >= len(layers) or not hasattr(cache, "update_recurrent_state"):
        return None
    layer = layers[layer_idx]
    return layer if hasattr(layer, "is_recurrent_states_initialized") else None


def _cache_has_previous_state(cache: Any, layer_idx: int, cache_position: torch.Tensor | None) -> bool:
    if cache is None:
        return False
    hps = getattr(cache, "has_previous_state", None)
    if callable(hps):
        try:
            return bool(hps(layer_idx))
        except TypeError:
            return bool(hps())
    if cache_position is not None and cache_position.numel() > 0:
        return bool(int(cache_position[0].item()) > 0)
    if isinstance(hps, bool):
        return hps
    return False


def _cache_get_conv_state(cache: Any, layer_idx: int) -> torch.Tensor | None:
    layer = _linear_attention_layer(cache, layer_idx)
    if layer is not None:
        return layer.conv_states[0] if layer.is_conv_states_initialized[0] else None
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer_cache = cache.layers[layer_idx]
        if hasattr(layer_cache, "conv_states"):
            cs = layer_cache.conv_states
            return cs[0] if isinstance(cs, (list, tuple)) else cs
    if hasattr(cache, "conv_states"):
        return cache.conv_states[layer_idx]
    return None


def _cache_set_conv_state(
    cache: Any,
    layer_idx: int,
    new_state: torch.Tensor,
    *,
    cache_init: bool,
    kernel_size: int,
) -> torch.Tensor:
    """Update conv state in either transformers 5.x or HF auto_map cache and return the last ``kernel_size`` inputs
    ``[B, C, K]``: ``new_state`` is every input so far ``[B, C, T]`` with ``cache_init``, else one step's ``[B, 1, C]``."""
    if _linear_attention_layer(cache, layer_idx) is not None:
        # This cache counts the sequence length from the inputs it is given (cache.get_seq_length, and with it the
        # plaintext prefix at decode): a prefill passes all T of them, as the stock mixer does.
        full = cache.update_conv_state(new_state if cache_init else new_state.transpose(1, 2), layer_idx)
        return full[..., -kernel_size:]
    if cache_init:
        seen = new_state.shape[-1]
        new_state = new_state[..., -kernel_size:] if seen >= kernel_size else F.pad(new_state, (kernel_size - seen, 0))
    # Prefer direct update on layer object or conv_states container to avoid HF auto_map bug
    # (auto_map's list.device AttributeError in HybridMambaAttentionDynamicCache).
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer_cache = cache.layers[layer_idx]
        if hasattr(layer_cache, "conv_states"):
            cur = layer_cache.conv_states
            if isinstance(cur, list):
                cur_t = cur[0]
            else:
                cur_t = cur
            if cache_init or cur_t is None:
                updated = new_state
            else:
                updated = cur_t.roll(shifts=-1, dims=-1)
                updated[:, :, -1] = new_state[:, 0, :].to(device=updated.device, dtype=updated.dtype)
            if isinstance(cur, list):
                cur[0] = updated
            else:
                layer_cache.conv_states = updated
            return updated

    if hasattr(cache, "conv_states"):
        cur_entry = cache.conv_states[layer_idx]
        if cache_init:
            target_dev = cur_entry.device if isinstance(cur_entry, torch.Tensor) and cur_entry.numel() > 0 else new_state.device
            target_dtype = cur_entry.dtype if isinstance(cur_entry, torch.Tensor) and cur_entry.numel() > 0 else new_state.dtype
            updated = new_state.to(device=target_dev, dtype=target_dtype)
            cache.conv_states[layer_idx] = updated
            return updated
        updated = cur_entry.roll(shifts=-1, dims=-1)
        updated[:, :, -1] = new_state[:, 0, :].to(device=updated.device, dtype=updated.dtype)
        cache.conv_states[layer_idx] = updated
        return updated

    # Fallback to cache.update_conv_state method
    if hasattr(cache, "update_conv_state"):
        sig = inspect.signature(cache.update_conv_state)
        if "cache_init" in sig.parameters:
            return cache.update_conv_state(layer_idx=layer_idx, new_conv_state=new_state, cache_init=cache_init)
        return cache.update_conv_state(new_state, layer_idx)
    raise TypeError(f"Unsupported Mamba cache type {type(cache).__name__}")


def _cache_get_ssm_state(cache: Any, layer_idx: int) -> torch.Tensor | None:
    layer = _linear_attention_layer(cache, layer_idx)
    if layer is not None:
        return layer.recurrent_states[0] if layer.is_recurrent_states_initialized[0] else None
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer_cache = cache.layers[layer_idx]
        for attr in ("recurrent_states", "ssm_states", "recurrent_state", "ssm_state"):
            if hasattr(layer_cache, attr):
                st = getattr(layer_cache, attr)
                return st[0] if isinstance(st, (list, tuple)) else st
    if hasattr(cache, "ssm_states"):
        return cache.ssm_states[layer_idx]
    if hasattr(cache, "recurrent_states"):
        return cache.recurrent_states[layer_idx]
    return None


def _cache_set_ssm_state(cache: Any, layer_idx: int, new_state: torch.Tensor) -> torch.Tensor:
    if _linear_attention_layer(cache, layer_idx) is not None:
        return cache.update_recurrent_state(new_state, layer_idx)
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer_cache = cache.layers[layer_idx]
        for attr in ("recurrent_states", "ssm_states", "recurrent_state", "ssm_state"):
            if hasattr(layer_cache, attr):
                cur = getattr(layer_cache, attr)
                if isinstance(cur, list):
                    cur[0] = new_state
                else:
                    setattr(layer_cache, attr, new_state)
                return new_state
    if hasattr(cache, "ssm_states"):
        cur = cache.ssm_states[layer_idx]
        target_dev = cur.device if isinstance(cur, torch.Tensor) and cur.numel() > 0 else new_state.device
        target_dtype = cur.dtype if isinstance(cur, torch.Tensor) and cur.numel() > 0 else new_state.dtype
        updated = new_state.to(device=target_dev, dtype=target_dtype)
        cache.ssm_states[layer_idx] = updated
        return updated
    if hasattr(cache, "update_ssm_state"):
        return cache.update_ssm_state(layer_idx=layer_idx, new_ssm_state=new_state)
    if hasattr(cache, "update_recurrent_state"):
        return cache.update_recurrent_state(new_state, layer_idx)
    raise TypeError(f"Unsupported Mamba cache type {type(cache).__name__}")


class FHEMamba2Mixer(FHEPolyModule):
    """FHE-compatible instance wrapper around a single ``NemotronHMamba2Mixer``.

    Preserves exact stock attribute names (``in_proj``, ``conv1d``, ``A_log``, ``dt_bias``,
    ``D``, ``norm``, ``out_proj``) so checkpoint ``state_dict`` keys are 100% identical to
    stock ``NemotronHForCausalLM``.
    """

    def __init__(
        self,
        orig_mixer: nn.Module,
        layer_cfg: LayerPolyConfig,
        *,
        learnable: bool = False,
        alpha: float = 1.0,
        gamma_span: float = 0.1,
        train_safety_clamp: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, train_safety_clamp=train_safety_clamp)
        if layer_cfg.conv_silu is None or layer_cfg.gate_silu is None or layer_cfg.mamba_decay is None or layer_cfg.group_norm is None:
            raise ValueError("FHEMamba2Mixer requires conv_silu, gate_silu, mamba_decay, and group_norm in layer_cfg")

        # Direct references to original stock submodules/parameters (zero key prefix change!).
        self.in_proj: nn.Module = orig_mixer.in_proj
        self.conv1d: nn.Conv1d = orig_mixer.conv1d
        self.A_log: nn.Parameter = orig_mixer.A_log
        self.dt_bias: nn.Parameter = orig_mixer.dt_bias
        self.D: nn.Parameter = orig_mixer.D
        self.out_proj: nn.Module = orig_mixer.out_proj

        # Geometry metadata copied from orig_mixer
        self.num_heads: int = int(orig_mixer.num_heads)
        self.hidden_size: int = int(orig_mixer.hidden_size)
        self.ssm_state_size: int = int(orig_mixer.ssm_state_size)
        self.conv_kernel_size: int = int(orig_mixer.conv_kernel_size)
        self.intermediate_size: int = int(orig_mixer.intermediate_size)
        self.layer_idx: int = int(getattr(orig_mixer, "layer_idx", 0))
        self.use_conv_bias: bool = bool(getattr(orig_mixer, "use_conv_bias", self.conv1d.bias is not None))
        self.n_groups: int = int(orig_mixer.n_groups)
        self.head_dim: int = int(orig_mixer.head_dim)
        self.chunk_size: int = int(orig_mixer.chunk_size)
        self.conv_dim: int = int(
            getattr(orig_mixer, "conv_dim", self.intermediate_size + 2 * self.n_groups * self.ssm_state_size)
        )
        self.time_step_limit: tuple[float, float] = resolve_time_step_limit(orig_mixer)
        self.use_bias: bool = bool(getattr(orig_mixer, "use_bias", False))

        # Polynomial operators (non-persistent buffers when learnable=False -> zero extra state_dict keys)
        self.conv_silu = PolySiLU(
            deg=layer_cfg.conv_silu.deg,
            bound=layer_cfg.conv_silu.bound,
            cheb_coeffs=layer_cfg.conv_silu.cheb_coeffs,
            learnable=learnable,
            alpha=alpha,
            train_safety_clamp=train_safety_clamp,
        )
        gate_poly = PolySiLU(
            deg=layer_cfg.gate_silu.deg,
            bound=layer_cfg.gate_silu.bound,
            cheb_coeffs=layer_cfg.gate_silu.cheb_coeffs,
            learnable=learnable,
            alpha=alpha,
            train_safety_clamp=train_safety_clamp,
        )
        group_size = int(getattr(orig_mixer.norm, "group_size", self.intermediate_size // self.n_groups))
        self.norm = GroupPolyRMSNorm(
            orig_norm=orig_mixer.norm,
            deg=layer_cfg.group_norm.deg,
            v_min=layer_cfg.group_norm.v_min,
            v_max=layer_cfg.group_norm.v_max,
            cheb_coeffs=layer_cfg.group_norm.cheb_coeffs,
            group_size=group_size,
            gate_poly=gate_poly,
            learnable=learnable,
            alpha=alpha,
            gamma_span=gamma_span,
            train_safety_clamp=train_safety_clamp,
            newton_steps=layer_cfg.group_norm.newton_steps,
        )
        self.decay = PolyMamba2Decay(
            layer_cfg.mamba_decay,
            num_heads=self.num_heads,
            learnable=learnable,
            alpha=alpha,
            train_safety_clamp=train_safety_clamp,
        )

        # Ensure poly buffers sit on orig_mixer's device immediately (keeping fp32).
        dev = self.in_proj.weight.device
        if not self.in_proj.weight.is_meta and dev.type != "cpu":
            self.conv_silu.to(device=dev)
            self.norm.to(device=dev)
            self.decay.to(device=dev)

    @property
    def gate_silu(self) -> PolySiLU:
        assert self.norm.gate_poly is not None
        return self.norm.gate_poly

    def _apply_padding_mask(self, x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == x.shape[1]:
            if attention_mask.shape[1] > 1:
                return (x * attention_mask[:, :, None].to(x.dtype)).to(x.dtype)
        return x

    def _single_step_poly_forward(
        self,
        gate: torch.Tensor,
        x_b_c: torch.Tensor,
        dt_raw: torch.Tensor,
        cache: Any,
        *,
        has_previous_state: bool,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Autoregressive single-step path: ZERO ``log``, ``exp``, or ``softplus`` at ``alpha == 1.0``!"""
        batch_size = x_b_c.shape[0]
        groups_state_size = self.n_groups * self.ssm_state_size

        # 1. Conv1d state update & depthwise single-step convolution
        conv_states = _cache_set_conv_state(
            cache,
            self.layer_idx,
            x_b_c if has_previous_state else x_b_c.transpose(1, 2),
            cache_init=not has_previous_state,
            kernel_size=self.conv_kernel_size,
        )

        conv_states_f = conv_states.to(device=self.conv1d.weight.device, dtype=self.conv1d.weight.dtype)
        conv_out = torch.sum(conv_states_f * self.conv1d.weight.squeeze(1), dim=-1)  # [B, conv_dim]
        if self.use_conv_bias and self.conv1d.bias is not None:
            conv_out = conv_out + self.conv1d.bias
        # [B, 1, conv_dim]: the plaintext-prefix mask is [B, seq], so a step at a prefix position takes the exact SiLU.
        conv_out = self.conv_silu(conv_out[:, None, :])[:, 0, :]

        x_step, B_step, C_step = torch.split(
            conv_out,
            [self.intermediate_size, groups_state_size, groups_state_size],
            dim=-1,
        )

        # 2. Pure polynomial decay & discretization (need_log_dA=False -> ZERO log/exp at alpha=1.0!), on [B, 1, H] so
        # a prefix position takes the exact decay, as in the scan.
        dt_eff, dA_eff, _ = self.decay(
            dt_raw,
            self.dt_bias,
            self.A_log,
            self.time_step_limit,
            need_log_dA=False,
        )
        dt_eff, dA_eff = dt_eff[:, 0], dA_eff[:, 0]  # [B, num_heads]

        # 3. Pure polynomial SSM state recurrence: h_t = P_h(u_t) * h_{t-1} + Q_h(u_t) * (x_t x B_t)
        x_h = x_step.to(torch.float32).reshape(batch_size, self.num_heads, self.head_dim)
        B_g = B_step.to(torch.float32).reshape(batch_size, self.n_groups, self.ssm_state_size)
        C_g = C_step.to(torch.float32).reshape(batch_size, self.n_groups, self.ssm_state_size)
        heads_per_group = self.num_heads // self.n_groups
        B_h = B_g.repeat_interleave(heads_per_group, dim=1)  # [B, num_heads, state_size]
        C_h = C_g.repeat_interleave(heads_per_group, dim=1)  # [B, num_heads, state_size]

        dB_x = (dt_eff[:, :, None, None] * x_h[:, :, :, None]) * B_h[:, :, None, :]  # [B, H, P, N]

        if has_previous_state:
            prev_state = _cache_get_ssm_state(cache, self.layer_idx)
            if prev_state is not None and prev_state.numel() > 0:
                prev_f = prev_state.to(device=dB_x.device, dtype=torch.float32)
                new_state = prev_f * dA_eff[:, :, None, None] + dB_x
            else:
                new_state = dB_x
        else:
            new_state = dB_x

        _cache_set_ssm_state(cache, self.layer_idx, new_state)

        # 4. Output contraction + D skip connection
        y = torch.einsum("bhpn,bhn->bhp", new_state, C_h) + self.D.to(torch.float32)[None, :, None] * x_h
        y = y.reshape(batch_size, 1, self.intermediate_size)

        # 5. Gated group polynomial RMSNorm + out_proj
        scan_output = self.norm(y.to(dtype), gate)
        return self.out_proj(scan_output.to(dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_or_params: Any = None,
        pos_or_mask: Any = None,
        attention_mask: torch.Tensor | None = None,
        *,
        cache: Any = None,
        cache_params: Any = None,
        past_key_values: Any = None,
        cache_position: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        # Unify positional and keyword arguments across transformers 5.x and HF auto_map.
        resolved_cache = cache if cache is not None else (cache_params if cache_params is not None else past_key_values)
        if resolved_cache is None and cache_or_params is not None:
            resolved_cache = cache_or_params

        resolved_cache_pos = cache_position
        resolved_mask = attention_mask
        if pos_or_mask is not None:
            if isinstance(pos_or_mask, torch.Tensor) and pos_or_mask.ndim == 1 and not pos_or_mask.is_floating_point():
                if resolved_cache_pos is None:
                    resolved_cache_pos = pos_or_mask
            elif resolved_mask is None:
                resolved_mask = pos_or_mask

        batch_size, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype

        # 1. Input projection
        input_states = self._apply_padding_mask(hidden_states, resolved_mask)
        projected_states = self.in_proj(input_states)
        d_mlp = (
            projected_states.shape[-1]
            - 2 * self.intermediate_size
            - 2 * self.n_groups * self.ssm_state_size
            - self.num_heads
        ) // 2
        if d_mlp > 0:
            _, _, gate, hidden_states_B_C, dt_raw = projected_states.split(
                [d_mlp, d_mlp, self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
            )
        else:
            gate, hidden_states_B_C, dt_raw = projected_states.split(
                [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
            )

        # Single-step cached decoding path (pure polynomial recurrence, zero log/exp at alpha=1.0)
        has_prev = _cache_has_previous_state(resolved_cache, self.layer_idx, resolved_cache_pos)
        if resolved_cache is not None and seq_len == 1 and (has_prev or resolved_cache_pos is not None):
            return self._single_step_poly_forward(
                gate=gate,
                x_b_c=hidden_states_B_C,
                dt_raw=dt_raw,
                cache=resolved_cache,
                has_previous_state=has_prev,
                dtype=dtype,
            )

        # 2. Parallel sequence path: Causal Conv1d + PolySiLU
        if resolved_cache is not None:
            _cache_set_conv_state(resolved_cache, self.layer_idx, hidden_states_B_C.transpose(1, 2), cache_init=True,
                                  kernel_size=self.conv_kernel_size)

        conv_out = _causal_conv1d_isolated(self.conv1d, hidden_states_B_C, seq_idx)
        conv_out = self.conv_silu(conv_out)
        conv_out = self._apply_padding_mask(conv_out, resolved_mask)

        groups_state_size = self.n_groups * self.ssm_state_size
        x_seq, B_seq, C_seq = torch.split(
            conv_out,
            [self.intermediate_size, groups_state_size, groups_state_size],
            dim=-1,
        )

        # 3. Polynomial decay & parallel log-poly SSD identity: A_tilde_{t,h} = log|P_h(u_{t,h})| with P_h's sign
        #    carried separately, unclamped, so the scan is the recurrence the single-step path runs.
        dt_eff, _, scan_decay = self.decay(
            dt_raw,
            self.dt_bias,
            self.A_log,
            self.time_step_limit,
            need_log_dA=True,
        )
        assert scan_decay is not None

        initial_states = _cache_get_ssm_state(resolved_cache, self.layer_idx) if (resolved_cache is not None and has_prev) else None
        if initial_states is not None and initial_states.numel() == 0:
            initial_states = None

        y_scan, final_state = _fhe_document_chunk_scan(
            hidden_states=x_seq.reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            dt=dt_eff,
            log_dA=scan_decay.log_abs,
            B=B_seq.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size),
            C=C_seq.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size),
            chunk_size=self.chunk_size,
            D=self.D,
            initial_states=initial_states,
            seq_idx=seq_idx,
            dA_negative=scan_decay.negative,
            dA_zero=scan_decay.zero,
        )

        if resolved_cache is not None and final_state is not None:
            _cache_set_ssm_state(resolved_cache, self.layer_idx, final_state)

        y = y_scan.reshape(batch_size, seq_len, self.intermediate_size)

        # 4. Gated group polynomial RMSNorm + out_proj
        scan_output = self.norm(y.to(dtype), gate)
        return self.out_proj(scan_output.to(dtype))


# ---------------------------------------------------------------------------
# FHEMLP (17 MLP layers)
# ---------------------------------------------------------------------------


class FHEMLP(FHEPolyModule):
    """Instance wrapper around ``NemotronHMLP`` preserving exact ``up_proj`` & ``down_proj`` keys."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        layer_cfg: LayerPolyConfig,
        *,
        learnable: bool = False,
        alpha: float = 1.0,
        train_safety_clamp: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, train_safety_clamp=train_safety_clamp)
        if layer_cfg.relu2 is None:
            raise ValueError("FHEMLP requires `relu2` in layer_cfg")

        self.up_proj: nn.Module = orig_mlp.up_proj
        self.down_proj: nn.Module = orig_mlp.down_proj
        self.hidden_size: int = int(getattr(orig_mlp, "hidden_size", self.up_proj.in_features))
        self.intermediate_size: int = int(getattr(orig_mlp, "intermediate_size", self.up_proj.out_features))
        self.layer_idx: int | None = getattr(orig_mlp, "layer_idx", None)

        self.act_fn = PolyReLU2(
            deg=layer_cfg.relu2.deg,
            bound=layer_cfg.relu2.bound,
            cheb_coeffs=layer_cfg.relu2.cheb_coeffs,
            learnable=learnable,
            alpha=alpha,
            train_safety_clamp=train_safety_clamp,
        )
        dev = self.up_proj.weight.device
        if not self.up_proj.weight.is_meta and dev.type != "cpu":
            self.act_fn.to(device=dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.up_proj(x)))


# ---------------------------------------------------------------------------
# 3.5 FHEAttention (4 NoPE Attention Layers)
# ---------------------------------------------------------------------------


def _detect_attn_returns_3tuple(orig_attn: nn.Module) -> bool:
    """Detect HF auto_map 3-tuple ``(out, weights, pkv)`` vs transformers 5.x 2-tuple ``(out, weights)``."""
    try:
        sig = inspect.signature(orig_attn.forward)
        params = sig.parameters
        if "past_key_value" in params and "past_key_values" not in params and "cache" not in params:
            return True
    except (TypeError, ValueError):
        pass
    return False


class FHEAttention(FHEPolyModule):
    """FHE-compatible instance wrapper around ``NemotronHAttention`` (ZERO RoPE).

    Supports:
    - ``mode="bounded_poly_exp"``: calibrated per-head constant shift ``m_{l,h}`` (NO encrypted max!),
      Chebyshev ``exp`` on ``[-B, 0]``, plaintext binary causal masking, and per-head Chebyshev ``1/Z``.
    - ``mode="power_relu2"``: non-exponential quadratic / ReLU^2 kernel normalized by Chebyshev ``1/Z``.
    - ``mode="sq_poly"``: ``g_h(u)^(2^squarings)``, never negative for any input, with ``u`` the score less the row's
      first-key score (``shift_mode="first_key"``, so ``Z >= g_h(-m_h)^(2^squarings)``) or a static shift;
      ``norm_mode="staged"`` divides by the row sum after every squaring instead of once at the end.
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_cfg: LayerPolyConfig,
        *,
        learnable: bool = False,
        alpha: float = 1.0,
        train_safety_clamp: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, train_safety_clamp=train_safety_clamp)
        if layer_cfg.attn is None:
            raise ValueError("FHEAttention requires `attn` in layer_cfg")
        attn_cfg: AttentionPolyConfig = layer_cfg.attn

        # Direct references to original stock linear layers (zero key prefix change!).
        self.q_proj: nn.Module = orig_attn.q_proj
        self.k_proj: nn.Module = orig_attn.k_proj
        self.v_proj: nn.Module = orig_attn.v_proj
        self.o_proj: nn.Module = orig_attn.o_proj

        self.config = getattr(orig_attn, "config", None)
        self.layer_idx: int = int(getattr(orig_attn, "layer_idx", 0))
        self.hidden_size: int = int(getattr(orig_attn, "hidden_size", self.q_proj.in_features))
        self.head_dim: int = int(
            getattr(
                orig_attn,
                "head_dim",
                getattr(self.config, "head_dim", getattr(self.config, "attention_head_dim", 128)),
            )
        )
        self.num_heads: int = int(
            getattr(orig_attn, "num_heads", self.q_proj.out_features // self.head_dim)
        )
        self.num_key_value_heads: int = int(
            getattr(orig_attn, "num_key_value_heads", self.k_proj.out_features // self.head_dim)
        )
        self.num_key_value_groups: int = self.num_heads // self.num_key_value_heads
        self.attention_dropout: float = float(getattr(orig_attn, "attention_dropout", 0.0))
        self.is_causal: bool = bool(getattr(orig_attn, "is_causal", True))
        self.scaling: float = float(getattr(orig_attn, "scaling", self.head_dim ** -0.5))
        self._return_3tuple: bool = _detect_attn_returns_3tuple(orig_attn)

        self.mode: str = str(attn_cfg.mode)
        self.logit_range_B: float = float(attn_cfg.logit_range_B)
        self.exp_deg: int = int(attn_cfg.exp_deg)
        self.inv_deg: int = int(attn_cfg.inv_deg)
        self.norm_mode: str = str(attn_cfg.norm_mode)
        self.learnable: bool = bool(learnable)

        if len(attn_cfg.shift_m) != self.num_heads:
            raise ValueError(f"Expected {self.num_heads} shift_m entries, got {len(attn_cfg.shift_m)}")
        self._register_fp32_buffer("shift_m", attn_cfg.shift_m)
        self._register_fp32_buffer("z_intercept", attn_cfg.z_intercept)
        self._register_fp32_buffer("z_slope", attn_cfg.z_slope)
        self._register_fp32_buffer("inv_sum_min", attn_cfg.inv_sum_min)
        self._register_fp32_buffer("inv_sum_max", attn_cfg.inv_sum_max)
        self.kernel: str = str(attn_cfg.kernel)
        self.squarings: int = int(attn_cfg.squarings)
        self.shift_mode: str = str(attn_cfg.shift_mode)
        self.inv_newton: int = int(attn_cfg.inv_newton)
        self._register_fp32_buffer("g_lo", attn_cfg.g_lo)
        self._register_fp32_buffer("g_hi", attn_cfg.g_hi)
        self._register_fp32_buffer("g_coeffs", attn_cfg.g_coeffs)
        self._register_fp32_buffer("stage_lo", attn_cfg.stage_lo)
        self._register_fp32_buffer("stage_hi", attn_cfg.stage_hi)
        self._register_fp32_buffer("stage_coeffs", attn_cfg.stage_coeffs)

        if self.learnable:
            self.exp_cheb_coeffs = nn.Parameter(torch.tensor(attn_cfg.exp_cheb_coeffs, dtype=torch.float32))
            self.inv_cheb_coeffs = nn.Parameter(torch.tensor(attn_cfg.inv_cheb_coeffs, dtype=torch.float32))
        else:
            self._register_fp32_buffer("exp_cheb_coeffs", attn_cfg.exp_cheb_coeffs)
            self._register_fp32_buffer("inv_cheb_coeffs", attn_cfg.inv_cheb_coeffs)

        dev = self.q_proj.weight.device
        if not self.q_proj.weight.is_meta and dev.type != "cpu":
            self.to(device=dev)

    def _build_allowed_mask(
        self,
        bsz: int,
        q_len: int,
        k_len: int,
        device: torch.device,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        cache_position: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build boolean ``[B, 1, q_len, k_len]`` mask (``True`` = allowed key)."""
        if attention_mask is not None:
            if attention_mask.ndim == 4:
                am = attention_mask[:, :, :q_len, :k_len]
                allowed = am if am.dtype == torch.bool else (am > -1e4)
                return allowed.to(device=device)
            if attention_mask.ndim == 2:
                key_valid = attention_mask[:, :k_len].bool().view(bsz, 1, 1, k_len).to(device=device)
                causal = self._causal_bool_mask(q_len, k_len, device, cache_position)
                return causal & key_valid

        if position_ids is not None and q_len == k_len and q_len > 1:
            pos = position_ids.to(device=device)
            if pos.ndim == 2 and pos.shape[1] == q_len:
                resets = torch.zeros_like(pos, dtype=torch.bool)
                resets[:, 1:] = pos[:, 1:] <= pos[:, :-1]
                if bool(resets.any().item()):
                    doc_ids = resets.long().cumsum(dim=-1)
                    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
                    causal = self._causal_bool_mask(q_len, k_len, device, cache_position)
                    return causal & same_doc

        if not self.is_causal or (q_len == 1 and cache_position is None):
            return torch.ones((bsz, 1, q_len, k_len), device=device, dtype=torch.bool)
        return self._causal_bool_mask(q_len, k_len, device, cache_position).expand(bsz, 1, q_len, k_len)

    @staticmethod
    def _causal_bool_mask(
        q_len: int,
        k_len: int,
        device: torch.device,
        cache_position: torch.Tensor | None,
    ) -> torch.Tensor:
        k_idx = torch.arange(k_len, device=device)[None, :]
        if cache_position is not None and cache_position.numel() == q_len:
            q_idx = cache_position.to(device=device)[:, None]
        else:
            q_idx = torch.arange(k_len - q_len, k_len, device=device)[:, None]
        return (k_idx <= q_idx).view(1, 1, q_len, k_len)

    def _update_kv_cache(
        self,
        kv_cache: Any,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_position: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cache_position is not None:
            try:
                return kv_cache.update(
                    key_states, value_states, self.layer_idx, cache_kwargs={"cache_position": cache_position}
                )
            except TypeError:
                pass
        return kv_cache.update(key_states, value_states, self.layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: Any = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        *,
        past_key_values: Any = None,
        cache: Any = None,
        **kwargs: Any,
    ):
        bsz, q_len, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype

        kv_cache = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            key_states, value_states = self._update_kv_cache(kv_cache, key_states, value_states, cache_position)

        key_states = _repeat_kv(key_states, self.num_key_value_groups)
        value_states = _repeat_kv(value_states, self.num_key_value_groups)
        k_len = key_states.shape[-2]

        allowed_mask = self._build_allowed_mask(
            bsz=bsz,
            q_len=q_len,
            k_len=k_len,
            device=hidden_states.device,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
        )
        mask_f = allowed_mask.to(torch.float32)
        has_any = allowed_mask.any(dim=-1, keepdim=True)
        has_any_f = has_any.to(torch.float32)

        # Compute attention scores in fp32 (NoPE: zero rotary embeddings).
        q_f = query_states.to(torch.float32)
        k_f = key_states.to(torch.float32)
        v_f = value_states.to(torch.float32)

        # Query rows of the plaintext prefix take the exact softmax: [B, 1, q_len, 1].
        prefix_mask = None if self.prefix is None else self.prefix.mask
        plain_q = (
            prefix_mask[:, None, :, None]
            if prefix_mask is not None and tuple(prefix_mask.shape) == (bsz, q_len)
            else None
        )
        masks = (allowed_mask, mask_f, has_any, has_any_f, plain_q)
        # Heads are independent: a calibration batch's [B, H, T, T] fp32 scores alone take 20 GiB, so heads go in
        # chunks of at most _ATTN_CHUNK_ELEMS scores each.
        chunk = max(1, _ATTN_CHUNK_ELEMS // max(bsz * q_len * k_len, 1))
        outputs, all_weights, aux_sums = [], [], []
        for h0 in range(0, self.num_heads, chunk):
            heads = slice(h0, min(h0 + chunk, self.num_heads))
            scores = torch.matmul(q_f[:, heads], k_f[:, heads].transpose(-2, -1)) * self.scaling  # [B, h, q, k]
            attn_weights, sums = self._attn_weights(scores, heads, *masks)
            del scores
            if self.training and self.attention_dropout > 0.0:
                attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=True)
            outputs.append(torch.matmul(attn_weights, v_f[:, heads]))
            if output_attentions:
                all_weights.append(attn_weights)
            if sums is not None:
                aux_sums.append(sums)
        if aux_sums:
            logit_hinge, logit_w, z_hinge, z_w, oor_logit, oor_z = (sum(col) for col in zip(*aux_sums))
            oor_logit = float(oor_logit / logit_w.clamp_min(1.0))
            oor_z = float(oor_z / z_w.clamp_min(1.0))
            self._record_aux(
                range_loss=logit_hinge / logit_w.clamp_min(1.0) + z_hinge / z_w.clamp_min(1.0),
                telemetry={
                    "out_of_range_frac": max(oor_logit, oor_z),
                    "out_of_range_act_frac": max(oor_logit, oor_z),
                    "out_of_range_logit_frac": oor_logit,
                    "out_of_range_denom_frac": oor_z,
                },
            )

        attn_output = torch.cat(outputs, dim=1).to(orig_dtype)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        ret_weights = torch.cat(all_weights, dim=1) if output_attentions else None
        if self._return_3tuple:
            return attn_output, ret_weights, kv_cache
        return attn_output, ret_weights

    def _attn_weights(self, scores, heads: slice, allowed_mask, mask_f, has_any, has_any_f, plain_q):
        """The attention weights of the heads ``heads`` from their scores, and (``collect_aux``) the sums of their
        range hinges, weights and out-of-range counts over the encrypted query rows: logits, then row sums."""
        attn_exact: torch.Tensor | None = None
        if self.alpha < 1.0 or plain_q is not None:
            masked_scores = scores.masked_fill(~allowed_mask, float("-inf"))
            safe_scores = torch.where(has_any, masked_scores, torch.zeros_like(masked_scores))
            attn_exact = torch.softmax(safe_scores, dim=-1) * mask_f
            del masked_scores, safe_scores

        attn_poly: torch.Tensor | None = None
        sums = None
        if self.alpha > 0.0 or self.collect_aux:
            u, u_lo, u_hi = self._kernel_input(scores, allowed_mask, heads)
            u_eval = (
                _ste_cheb_domain_clamp(u, u_lo, u_hi, self.exp_deg)
                if (self.training and self.train_safety_clamp)
                else u
            )
            # The polynomial sees only the row's keys (a decode step has no others) and no exact prefix row; in fp32 a
            # masked key far outside the domain would overflow to inf, and inf * 0 is NaN.
            keep = allowed_mask if plain_q is None else allowed_mask & ~plain_q
            u_eval = torch.where(keep, u_eval, 0.5 * (u_lo + u_hi))
            w = self._kernel(u_eval, heads) * mask_f  # Plaintext binary causal mask in CKKS
            del u_eval
            if self.norm_mode == "staged":
                w, z_seen, z_lo, z_hi = self._staged(w, mask_f, heads)
                attn_poly = w * has_any_f
            else:
                z_sum = w.sum(dim=-1, keepdim=True)  # [B, h, q_len, 1]
                inv_z, z_seen, z_lo, z_hi = self._inv_row_sum(z_sum, mask_f, heads)
                attn_poly = w * inv_z * has_any_f
            del w

            if self.collect_aux:
                # Weights over the encrypted query rows: allowed keys for the logits, rows with any key for Z.
                enc_q = 1.0 if plain_q is None else (~plain_q).to(torch.float32)
                logit_w = (mask_f * enc_q).expand_as(u)
                z_w = (has_any_f * enc_q).expand_as(z_seen)
                width = u_hi - u_lo
                mid_z = 0.5 * (z_lo + z_hi)
                z_lo_target = torch.minimum(1.05 * z_lo, mid_z)
                z_hi_target = torch.maximum(0.95 * z_hi, mid_z)
                sums = (
                    (((F.relu(u - u_hi).square() + F.relu(u_lo - u).square()) / width**2) * logit_w).sum(),
                    logit_w.sum(),
                    ((F.relu(z_seen / z_hi_target - 1.0).square() + F.relu(1.0 - z_seen / z_lo_target).square())
                     * z_w).sum(),
                    z_w.sum(),
                    (((u > u_hi) | (u < u_lo)).float() * logit_w).sum().detach(),
                    (((z_seen > z_hi) | (z_seen < z_lo)).float() * z_w).sum().detach(),
                )

        if self.alpha <= 0.0:
            assert attn_exact is not None
            return attn_exact, sums
        assert attn_poly is not None
        return self._mix(attn_exact, attn_poly, plain_q), sums

    def _kernel_input(self, scores: torch.Tensor, allowed_mask: torch.Tensor, heads: slice):
        """``(u, lo, hi)``: the shifted scores the kernel polynomial takes and its domain (floats or ``[1, h, 1, 1]``)."""
        shift_m = self.shift_m[heads].view(1, -1, 1, 1)
        if self.mode != "sq_poly":
            return scores - shift_m, -self.logit_range_B, 0.0
        u = scores - shift_m
        if self.shift_mode == "first_key":
            first = allowed_mask.float().argmax(dim=-1, keepdim=True)  # the first allowed key of each row
            u = u - scores.gather(-1, first.expand(*scores.shape[:-1], 1))
        return u, self.g_lo[heads].view(1, -1, 1, 1), self.g_hi[heads].view(1, -1, 1, 1)

    def _kernel(self, u: torch.Tensor, heads: slice) -> torch.Tensor:
        """Each key's unnormalized weight (``staged``: ``g`` alone; ``_staged`` squares it)."""
        if self.mode == "pow_exp":
            w = 1.0 + u / self.exp_deg
            for _ in range(self.exp_deg.bit_length() - 1):
                w = w.square()
            return w
        if self.mode != "sq_poly":
            return eval_chebyshev_torch(u, -self.logit_range_B, 0.0, self.exp_cheb_coeffs, cast_back=False)
        w = eval_chebyshev_torch(
            u, self.g_lo[heads].view(1, -1, 1, 1), self.g_hi[heads].view(1, -1, 1, 1),
            self.g_coeffs[heads].view(1, u.shape[1], 1, 1, -1), cast_back=False,
        )
        for _ in range(0 if self.norm_mode == "staged" else self.squarings):
            w = w.square()
        return w

    def _staged(self, g: torch.Tensor, mask_f: torch.Tensor, heads: slice):
        """``(weights, z, z_lo, z_hi)``: ``t = g / (a + b n)``, then per stage ``t = t^2 / sum(t^2)`` with ``1/z`` the
        stage's series and Newton steps; ``z`` is the last stage's sum and its domain."""
        n_keys = mask_f.sum(dim=-1, keepdim=True)
        t = g / (self.z_intercept[heads].view(1, -1, 1, 1) + self.z_slope[heads].view(1, -1, 1, 1) * n_keys)
        h = g.shape[1]
        for j in range(self.squarings):
            t = t.square()
            z = t.sum(dim=-1, keepdim=True)
            z_lo = self.stage_lo[j, heads].view(1, -1, 1, 1)
            z_hi = self.stage_hi[j, heads].view(1, -1, 1, 1)
            y = eval_chebyshev_torch(z, z_lo, z_hi, self.stage_coeffs[j, heads].view(1, h, 1, 1, -1), cast_back=False)
            for _ in range(self.inv_newton):
                y = y * (2.0 - z * y)
            t = t * y
        return t, z, z_lo, z_hi

    def _inv_row_sum(self, z_sum: torch.Tensor, mask_f: torch.Tensor, heads: slice):
        """``(1/Z, z, z_lo, z_hi)``: the row scale, and the value its ``1/z`` series takes with that series' domain."""
        scale = None
        if self.norm_mode in ("static_count", "count_inv"):
            # 1 / E[Z | n]: a plaintext scale per head and row from the public count n of the row's keys.
            n_keys = mask_f.sum(dim=-1, keepdim=True)
            scale = 1.0 / (self.z_intercept[heads].view(1, -1, 1, 1) + self.z_slope[heads].view(1, -1, 1, 1) * n_keys)
            if self.norm_mode == "static_count":
                return scale, z_sum, 0.5 / scale, 2.0 / scale
        z = z_sum if scale is None else z_sum * scale
        z_lo = self.inv_sum_min[heads].view(1, -1, 1, 1)
        z_hi = self.inv_sum_max[heads].view(1, -1, 1, 1)
        z_eval = (
            _ste_cheb_domain_clamp(z, z_lo, z_hi, self.inv_deg, positive_only=True)
            if (self.training and self.train_safety_clamp)
            else z
        )
        y = eval_chebyshev_torch(z_eval, z_lo, z_hi, self.inv_cheb_coeffs[heads].view(1, z.shape[1], 1, 1, -1),
                                 cast_back=False)
        for _ in range(self.inv_newton):
            y = y * (2.0 - z_eval * y)
        return (y if scale is None else y * scale), z, z_lo, z_hi
