"""Calibrate an FHE circuit downstream of itself, in one forward pass, and compare circuit designs on a model.

    python competition/fhe_nemotron/seq_calibrate.py diag --out report.json \\
        --variant static=norm:static --variant full=norm:static,attn:pow_exp [...]

Every polynomial op the circuit evaluates refits on its first call, from the input it receives, before it computes
its output. Ops run in data-flow order, so each one sees the outputs of every op before it already running as
polynomials: layer-by-layer calibration in a single forward, unlike ``calibrate_ckks.py``, which profiles the stock
model (SPEC_ERRATA E6). Statistics skip padding and the plaintext prefix.

Norm designs (``norm:``) all evaluate a polynomial in the variance ``v`` with ``c = median(v)^-1/2``:
- ``static``: the constant ``c`` (degree 0). Linear in ``x`` for any input, and folded into the next linear layer.
- ``newton1`` / ``newton2``: one or two Newton steps for ``v^-1/2`` from ``c`` (degree 1 / 4 in ``v``), exact for
  ``c^2 v`` near 1 and positive while ``c^2 v < 3``.
- ``cheb``: the Chebyshev fit of ``v^-1/2`` (degree ``norm_deg``) on the observed range widened by ``norm_margin``.
  Its error is uniform in ``v``, so relative to ``v^-1/2`` it grows without bound at the top of a wide range: a rare
  token there leaves the norm amplified, not normalized, and compounds through the layers.
- ``soft``: degree ``norm_deg`` with ``sqrt(v) p(v) ~ 1`` by least squares over the observed variances plus a grid
  uniform in ``sqrt(v)`` up to ``max(v) (1 + norm_margin)``, so the normalized amplitude stays bounded across the whole
  observed range (an outlier is squashed, never amplified); then ``norm_newton`` bounded Newton steps.
``static:`` names norm sites (``schema.NORM_SITES``: ``mamba``, ``mlp``, ``attention`` pre-norms, ``group``, ``final``)
that take ``static`` with no Newton step whatever ``norm:`` says, e.g. ``norm:soft,norm_newton:1,static:mlp+attention``;
``keep_soft:0+2`` leaves those layers' norms on the ``norm:`` design.
Activations (``act:``) are ``lsq``, a least-squares fit on the observed inputs (what a linear layer after it sees as
error), or ``cheb``, the uniform Chebyshev fit; both on ``[-B, B]``, ``B = max|x| (1 + act_margin)``, with
``relu2_margin`` and ``silu_margin`` overriding the margin per activation. Attention (``attn:``) is ``pow_exp``
(``(1 + (s - m)/n)^n``), ``bounded_poly_exp`` or ``sq_poly`` (``g(u)^(2^attn_sq)``, never negative: see
``Calibration._attn_sq``), divided by a ``static_count`` plaintext ``1/(a + b n_keys)``, a Chebyshev ``1/Z``
(``soft_inv``: least squares on ``Z p(Z) ~ 1``), ``count_inv`` (``soft_inv`` of ``Z / (a + b n_keys)``) or ``staged``
(a ``relative_inverse`` after every squaring), with ``attn_newton`` Newton steps (``attn_norm:``). Mamba decay
(``decay:``) is ``static`` (one plaintext step per head) or ``poly_selective``: per head, ``dt`` and ``dA`` as degree
``decay_deg`` Chebyshev interpolants in ``u = dt_raw + dt_bias`` on its observed range widened by ``decay_margin``.

``diag`` loads the base model once, then per variant installs a fresh circuit, calibrates it on train-split rows and
scores it at alpha=1 with no clamp: WikiText-103 test perplexity, KL to the stock model on held-out chat rows, and
out-of-range fractions per op family.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from torch import nn

from competition.fhe_nemotron.gate_eval import arc_prompt, gsm8k_prompt, wikitext_windows
from competition.fhe_nemotron.patch_student import (
    FHECircuitController,
    install_fhe_circuit,
    op_family,
    unwrap_fhe_circuit,
)
from competition.fhe_nemotron.poly_ops import (
    FHEAttention,
    FHEMamba2Mixer,
    FHEMLP,
    FHEPolyModule,
    PolyMamba2Decay,
    PolyReLU2,
    PolyRMSNorm,
    PolySiLU,
    _PolyElementwiseAct,
    _repeat_kv,
    _torch_dt,
)
from competition.fhe_nemotron.schema import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    NORM_SITES,
    OP_FAMILIES,
    VALID_MAMBA_DECAY_MODES,
    ActPolyConfig,
    AttentionPolyConfig,
    FHECircuitConfig,
    GroupNormPolyConfig,
    MambaDecayPolyConfig,
    NormPolyConfig,
    _np_inv,
    _np_relu2,
    _np_rsqrt,
    _np_silu,
    build_default_fhe_config,
    eval_chebyshev_torch,
    fit_attention_exp_chebyshev,
    fit_chebyshev_1d,
    fit_mamba_decay_chebyshev,
)

# Values drawn per site for a least-squares fit; min and max always cover every value.
LSQ_SAMPLES = 1 << 21


@dataclass(frozen=True)
class CalibrationSpec:
    norm: str = "static"
    norm_deg: int = 7
    norm_margin: float = 1.0
    # Mamba gated group norms (default: norm_margin). Their rare excursions run past block norms' (probe_dead_windows).
    group_margin: float = -1.0
    norm_newton: int = 0
    # soft fits: the uniform grid's share of the least-squares weight
    soft_grid: float = 0.3
    # static/newton: a variance within [median / band, median * band] counts as in range (L_var hinge, telemetry).
    norm_band: float = 16.0
    act: str = "lsq"
    relu2_deg: int = 3
    silu_deg: int = 3
    act_margin: float = 0.25
    # per-activation domain margins (default: act_margin); ReLU^2's wide inputs need more room than SiLU's
    relu2_margin: float = -1.0
    silu_margin: float = -1.0
    # training only: the |x| each activation's L_range pulls its inputs below (0: 0.95 x its domain bound)
    relu2_target: float = 0.0
    silu_target: float = 0.0
    # a SiLU whose largest input exceeds silu_wide_above takes degree silu_wide_deg instead (0: off)
    silu_wide_deg: int = 0
    silu_wide_above: float = 20.0
    attn: str = "pow_exp"
    attn_deg: int = 32
    attn_norm: str = "static_count"
    attn_inv_deg: int = 7
    attn_B: float = 12.0
    # sq_poly: g's target (schema.VALID_SQ_POLY_KERNELS), its squarings, the score shift, and the domain's widening on
    # each side as a share of the observed range of u
    attn_kernel: str = "exp"
    attn_sq: int = 1
    attn_shift: str = "first_key"
    attn_margin: float = 0.25
    attn_newton: int = 0
    # staged: each stage's 1/z domain is its observed sums' range widened by this factor at each end
    attn_inv_margin: float = 2.0
    decay: str = "static"
    decay_deg: int = 7
    # poly_selective: each head's u domain is its observed range widened by this share of its width at each end
    decay_margin: float = 0.25
    # poly_selective: 1 divides each head's dA polynomial by its largest |value| on the domain when that exceeds 1, so
    # the recurrence cannot amplify its state inside the domain
    decay_stable: int = 0
    exact: tuple[str, ...] = ()
    # norm sites (schema.NORM_SITES) that take the static design with no Newton step whatever ``norm`` says: degree 0,
    # folded into the next linear layer, so the norm costs no level and its input needs no refresh
    static: tuple[str, ...] = ()
    # layers whose norms keep the ``norm`` design although their site is in ``static`` (+-joined indices)
    keep_soft: tuple[int, ...] = ()
    prefix: int = 5

    @classmethod
    def parse(cls, text: str) -> CalibrationSpec:
        """``key:value,key:value``; ``exact`` takes ``+``-joined op families and ``static`` ``+``-joined norm sites."""
        fields = {f.name: f for f in dataclasses.fields(cls)}
        values: dict = {}
        for item in filter(None, text.split(",")):
            key, _, raw = item.partition(":")
            if key not in fields:
                raise ValueError(f"unknown calibration key {key!r}; expected one of {sorted(fields)}")
            if key in ("exact", "static"):
                values[key] = tuple(op for op in raw.split("+") if op)
            elif key == "keep_soft":
                values[key] = tuple(int(i) for i in raw.split("+") if i)
            else:
                values[key] = type(getattr(cls(), key))(raw)
        spec = cls(**values)
        unknown = set(spec.exact) - set(OP_FAMILIES)
        if unknown:
            raise ValueError(f"exact {sorted(unknown)} not in {OP_FAMILIES}")
        if spec.decay not in VALID_MAMBA_DECAY_MODES:
            raise ValueError(f"decay {spec.decay!r} not in {VALID_MAMBA_DECAY_MODES}")
        unknown = set(spec.static) - set(NORM_SITES)
        if unknown:
            raise ValueError(f"static {sorted(unknown)} not in {NORM_SITES}")
        return spec


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


def norm_poly(design: str, samples: torch.Tensor, *, deg: int, margin: float, band: float,
              grid_weight: float = 0.3) -> tuple[int, float, float, list[float]]:
    """``(deg, v_min, v_max, cheb_coeffs)`` of one norm site (or group) from its observed variances."""
    s = samples.double()
    med = float(s.median())
    c = med**-0.5
    if design == "static":
        return 0, med / band, med * band, [c]
    if design in ("newton1", "newton2"):
        def newton(v: np.ndarray) -> np.ndarray:
            y = 0.5 * c * (3.0 - c * c * v)
            if design == "newton2":
                y = 0.5 * y * (3.0 - v * y * y)
            return y

        # Exact in any basis: the domain only sets the hinge and telemetry, here the band the step is positive on.
        d = 1 if design == "newton1" else 4
        lo, hi = med / band, 3.0 * med
        return d, lo, hi, fit_chebyshev_1d(newton, lo, hi, d)
    if design == "cheb":
        lo, hi = float(s.min()) / (1.0 + margin), float(s.max()) * (1.0 + margin)
        return deg, lo, hi, fit_chebyshev_1d(_np_rsqrt, lo, hi, deg)
    if design == "soft":
        hi = float(s.max()) * (1.0 + margin)
        lo, coeffs = soft_inverse_power(s, 0.5, deg, hi, grid_weight=grid_weight)
        return deg, lo, hi, coeffs
    raise ValueError(f"unknown norm design {design!r}")


def soft_inverse_power(samples: torch.Tensor, power: float, deg: int, hi: float, *, grid_weight: float = 0.3,
                       grid: int = 4096) -> tuple[float, list[float]]:
    """``(lo, coeffs)``: Chebyshev coefficients on ``[lo, hi]`` (``lo = 1e-6 hi``) of ``p`` with ``x^power p(x) ~ 1``,
    by least squares over the samples plus a grid uniform in ``x^power`` on ``(0, hi]`` carrying ``grid_weight`` of
    their weight. The grid keeps ``x^power p(x)`` bounded on the whole domain, not just where samples are dense."""
    x = samples.double().reshape(-1)
    x = x[(x > 0) & (x <= hi)]
    if x.numel() > LSQ_SAMPLES:
        x = x[torch.randperm(x.numel(), device=x.device)[:LSQ_SAMPLES]]
    lo = hi * 1e-6
    g = torch.linspace(0.0, 1.0, grid + 1, dtype=torch.float64, device=x.device)[1:] ** (1.0 / power) * hi
    pts = torch.cat([x, g])
    w = torch.cat([torch.ones_like(x), torch.full_like(g, grid_weight * max(x.numel(), 1) / grid)]).sqrt()
    basis = _cheb_basis((2.0 * pts - (hi + lo)) / (hi - lo), deg) * pts[:, None] ** power
    sol = torch.linalg.lstsq(basis * w[:, None], w[:, None]).solution
    return lo, [float(c) for c in sol[:, 0].cpu()]


def relative_inverse(samples: torch.Tensor, deg: int, *, margin: float = 2.0, grid_weight: float = 0.3,
                     grid: int = 4096, cover_max: float = 0.0) -> tuple[float, float, list[float]]:
    """``(lo, hi, coeffs)``: Chebyshev coefficients on ``[min / margin, max(max, cover_max) * margin]`` of ``p`` with
    ``x p(x) ~ 1``, by least squares over the samples plus a log-uniform grid carrying ``grid_weight`` of their weight:
    relative accuracy across every decade of the range, which a grid uniform in ``x`` (``soft_inverse_power``) leaves at
    its low end."""
    x = samples.double().reshape(-1)
    x = x[x > 0]
    if x.numel() > LSQ_SAMPLES:
        x = x[torch.randperm(x.numel(), device=x.device)[:LSQ_SAMPLES]]
    lo, hi = float(x.min()) / margin, max(float(x.max()), cover_max) * margin
    g = torch.logspace(math.log10(lo), math.log10(hi), grid, dtype=torch.float64, device=x.device)
    pts = torch.cat([x, g])
    w = torch.cat([torch.ones_like(x), torch.full_like(g, grid_weight * x.numel() / grid)]).sqrt()
    basis = _cheb_basis((2.0 * pts - (hi + lo)) / (hi - lo), deg) * pts[:, None]
    sol = torch.linalg.lstsq(basis * w[:, None], w[:, None]).solution
    return lo, hi, [float(c) for c in sol[:, 0].cpu()]


def _cheb_basis(t: torch.Tensor, deg: int) -> torch.Tensor:
    cols = [torch.ones_like(t), t]
    for _ in range(2, deg + 1):
        cols.append(2.0 * t * cols[-1] - cols[-2])
    return torch.stack(cols[: deg + 1], dim=-1)


def lsq_chebyshev(fn, x: torch.Tensor, bound: float, deg: int, *, grid_weight: float = 0.01) -> list[float]:
    """Chebyshev coefficients on ``[-bound, bound]`` minimizing squared error over the samples ``x``, plus a uniform
    grid carrying ``grid_weight`` of the samples' weight so the rarely sampled ends stay sane."""
    return lsq_chebyshev_on(fn, x, -bound, bound, deg, grid_weight=grid_weight)


def lsq_chebyshev_on(fn, x: torch.Tensor, lo: float, hi: float, deg: int, *, grid_weight: float = 0.01) -> list[float]:
    """``lsq_chebyshev`` on ``[lo, hi]``."""
    x = x.double().reshape(-1)
    grid = torch.linspace(lo, hi, 4096, dtype=torch.float64, device=x.device)
    pts = torch.cat([x, grid])
    w = torch.cat([torch.ones_like(x), torch.full_like(grid, grid_weight * x.numel() / grid.numel())]).sqrt()
    y = torch.as_tensor(fn(pts.cpu().numpy()), dtype=torch.float64, device=x.device)
    basis = _cheb_basis((2.0 * pts - (hi + lo)) / (hi - lo), deg)
    sol = torch.linalg.lstsq(basis * w[:, None], (y * w)[:, None]).solution
    return [float(c) for c in sol[:, 0].cpu()]


# sq_poly: the shifts b the affine and relu kernels try (u = s - s_first + b), and the query rows their total variation
# against the exact softmax is measured on.
SQ_SHIFT_GRID = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0)
TV_ROWS = 4096


def sq_poly_target(kernel: str, squarings: int):
    """The function ``g`` approximates (numpy), whose ``2^squarings``-th power is the kernel."""
    if kernel == "affine":
        return lambda v: v
    if kernel == "relu":
        return lambda v: np.maximum(v, 0.0)
    if kernel == "exp":
        return lambda v: np.exp(v / 2.0**squarings)
    raise ValueError(f"unknown sq_poly kernel {kernel!r}")


def sq_poly_kernel(kernel: str, u: torch.Tensor) -> torch.Tensor:
    """The exact kernel at ``u`` (``-inf``, a key off the row, weighs 0)."""
    fin = torch.isfinite(u)
    u0 = torch.where(fin, u, torch.zeros_like(u))
    k = {"affine": lambda: u0.square(), "relu": lambda: F.relu(u0).square(), "exp": lambda: u0.exp()}[kernel]()
    return torch.where(fin, k, torch.zeros_like(k))


def total_variation(p: torch.Tensor, q: torch.Tensor) -> float:
    """Mean over rows of half the L1 distance between two row-stochastic ``[R, T]`` matrices."""
    return float(0.5 * (p - q).abs().sum(-1).mean())


def _subsample(values: torch.Tensor, n: int, generator: torch.Generator) -> torch.Tensor:
    flat = values.reshape(-1)
    if flat.numel() <= n:
        return flat
    idx = torch.randint(0, flat.numel(), (n,), device=flat.device, generator=generator)
    return flat[idx]


# ---------------------------------------------------------------------------
# Loading fitted values into a live module
# ---------------------------------------------------------------------------


def _set(mod: FHEPolyModule, name: str, value) -> None:
    device = next(iter(mod._buffers.values())).device
    tensor = torch.as_tensor(value, dtype=torch.float32)
    mod.register_buffer(name, tensor.to(device), persistent=False)
    mod._exact_fp32_buffers[name] = tensor.clone()


class Calibration:
    """Pre-forward hooks that refit each op once, from the encrypted positions of its first input."""

    def __init__(self, ctrl: FHECircuitController, spec: CalibrationSpec, *, seed: int = 0) -> None:
        self.ctrl = ctrl
        self.spec = spec
        self.valid: torch.Tensor | None = None
        self.sites: dict[str, dict] = {}
        self.names = {id(m): n for n, m in ctrl.model.named_modules()}
        self.norm_site = {id(m): site for site, mods in ctrl.norm_sites().items() for m in mods}
        self.generator: torch.Generator | None = None
        self.seed = seed
        self.handles: dict[int, torch.utils.hooks.RemovableHandle] = {}

    def encrypted(self, mod: FHEPolyModule) -> torch.Tensor:
        plain = None if mod.prefix is None else mod.prefix.mask
        assert self.valid is not None
        return self.valid if plain is None else self.valid & ~plain

    def _check(self, mod: nn.Module, what: str, values: torch.Tensor) -> None:
        bad = ~torch.isfinite(values)
        if bad.any():
            raise RuntimeError(f"{self.names[id(mod)]}: {int(bad.sum())}/{values.numel()} non-finite {what} "
                               f"(calibrated so far: {len(self.sites)} sites)")

    def _done(self, mod: nn.Module, record: dict) -> None:
        self.handles.pop(id(mod)).remove()
        self.sites[self.names[id(mod)]] = record

    def run(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, dict]:
        model = self.ctrl.model
        self.generator = torch.Generator(device=input_ids.device).manual_seed(self.seed)
        hooks = {PolyRMSNorm: self._norm, _PolyElementwiseAct: self._act, FHEAttention: self._attn,
                 PolyMamba2Decay: self._decay}
        for mod in self.ctrl.poly_modules:
            if op_family(mod) in self.spec.exact or (isinstance(mod, PolyMamba2Decay) and mod.mode == "static"):
                continue
            for cls, hook in hooks.items():
                if isinstance(mod, cls):
                    self.handles[id(mod)] = mod.register_forward_pre_hook(hook, with_kwargs=True)
        self.valid = attention_mask.bool()
        with torch.no_grad():
            # The backbone alone: every op sits in it, and the LM head over a large calibration batch costs tens of GiB.
            try:
                model.base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            except Exception as exc:
                exc.calibration_sites = self.sites  # the sites fitted before the failure, for diag's report
                raise
        missed = [self.names[i] for i in self.handles]
        for handle in self.handles.values():
            handle.remove()
        if missed:
            raise RuntimeError(f"calibration forward never reached {missed[:4]}")
        return self.sites

    # -- hooks ----------------------------------------------------------------

    def _norm(self, mod: PolyRMSNorm, args: tuple, kwargs: dict) -> None:
        hidden = args[0] if args else kwargs["hidden_states"]
        gate = args[1] if len(args) > 1 else kwargs.get("gate")
        x = hidden.float()
        if gate is not None and not mod.norm_before_gate:
            x = x * mod._apply_gate(gate)  # calibrates the gate SiLU first
        groups = mod.n_groups if mod.group_size is not None else 1
        v = x.reshape(*x.shape[:-1], groups, -1).square().mean(-1) + mod.variance_epsilon
        v_enc = v[self.encrypted(mod)]  # [N, groups]
        self._check(mod, "input variance", v_enc)
        s = self.spec
        site = self.norm_site[id(mod)]
        layer = re.search(r"\.layers\.(\d+)\.", self.names[id(mod)])
        static = site in s.static and (layer is None or int(layer[1]) not in s.keep_soft)
        design, newton = ("static", 0) if static else (s.norm, s.norm_newton)
        margin = s.group_margin if (mod.group_size is not None and s.group_margin >= 0) else s.norm_margin
        fits = [norm_poly(design, v_enc[:, g], deg=s.norm_deg, margin=margin, band=s.norm_band,
                          grid_weight=s.soft_grid) for g in range(groups)]
        mod.deg, mod.newton_steps = fits[0][0], newton
        lo, hi, coeffs = [f[1] for f in fits], [f[2] for f in fits], [f[3] for f in fits]
        self._check(mod, "fitted coefficients", torch.tensor(coeffs))
        if mod.group_size is None:
            lo, hi, coeffs = lo[0], hi[0], coeffs[0]
        _set(mod, "v_min_buf", lo)
        _set(mod, "v_max_buf", hi)
        _set(mod, "cheb_coeffs", coeffs)
        # L_var pulls a variance back below the largest one calibration saw, well inside the domain's top.
        mod.register_buffer("var_hi_buf", v_enc.amax(0).reshape(torch.as_tensor(hi).shape).float(), persistent=False)
        med = v_enc.median(dim=0).values
        # Normalized amplitude sqrt(v) p(v) (after the Newton steps) over the domain and over the observed variances.
        span = torch.linspace(0.0, 1.0, 2049, device=v.device)[1:, None] ** 2 * mod.v_max_buf.reshape(1, -1)
        with torch.no_grad():
            h_span = span.sqrt() * mod._poly_inv_rms(span)
            h_seen = v_enc.sqrt() * mod._poly_inv_rms(v_enc)
        self._done(mod, {
            "family": op_family(mod),
            "site": site,
            "h_domain_min_max": [float(h_span[h_span.shape[0] // 8 :].min()), float(h_span.max())],
            "h_seen_p01_p50_p99": [float(h_seen.quantile(q)) for q in (0.01, 0.5, 0.99)],
            "median_v": med.tolist(),
            "max_over_median": (v_enc.amax(0) / med).tolist(),
            "min_over_median": (v_enc.amin(0) / med).tolist(),
            "p999_over_median": (v_enc.quantile(0.999, dim=0) / med).tolist(),
            "p01_p99_over_median": (v_enc.quantile(torch.tensor([0.01, 0.99], device=v.device), dim=0) / med).T.tolist(),
        })

    def _act(self, mod: _PolyElementwiseAct, args: tuple, kwargs: dict) -> None:
        x = (args[0] if args else kwargs["x"]).float()[self.encrypted(mod)]
        self._check(mod, "input", x)
        amax = float(x.abs().max())
        relu2 = isinstance(mod, PolyReLU2)
        margin = self.spec.relu2_margin if relu2 else self.spec.silu_margin
        bound = amax * (1.0 + (margin if margin >= 0 else self.spec.act_margin))
        fn = _np_relu2 if relu2 else _np_silu
        deg = self.spec.relu2_deg if relu2 else self.spec.silu_deg
        if not relu2 and self.spec.silu_wide_deg and amax > self.spec.silu_wide_above:
            deg = self.spec.silu_wide_deg
        if self.spec.act == "lsq":
            coeffs = lsq_chebyshev(fn, _subsample(x, LSQ_SAMPLES, self.generator), bound, deg)
        else:
            coeffs = fit_chebyshev_1d(fn, -bound, bound, deg)
        mod.deg, mod.bound = deg, bound
        mod.act_target = self.spec.relu2_target if relu2 else self.spec.silu_target
        _set(mod, "cheb_coeffs", coeffs)
        sample = _subsample(x, LSQ_SAMPLES, self.generator)
        exact = torch.as_tensor(fn(sample.double().cpu().numpy()), device=sample.device)
        err = (eval_cheb(sample, bound, coeffs) - exact).float()
        abs_s = sample.abs().float()
        self._done(mod, {
            "family": op_family(mod), "abs_max": amax, "bound": bound, "deg": deg,
            "rms_x": float(sample.float().square().mean().sqrt()), "rms_err": float(err.square().mean().sqrt()),
            "rms_y": float(exact.float().square().mean().sqrt()),
            "abs_q999_q9999": [float(abs_s.quantile(q)) for q in (0.999, 0.9999)],
        })

    def _decay(self, mod: PolyMamba2Decay, args: tuple, kwargs: dict) -> None:
        """``poly_selective`` per head: ``Q_h ~ dt(u)`` and ``P_h ~ exp(A_h dt(u))``, Chebyshev interpolants of degree
        ``decay_deg`` on the observed range of ``u = dt_raw + dt_bias`` widened by ``decay_margin`` of its width at each
        end. Records the fit errors on the observed ``u`` and where ``P_h`` leaves (0, 1)."""
        dt_raw, dt_bias, A_log = args[:3]
        limit = tuple(args[3] if len(args) > 3 else kwargs.get("time_step_limit", (0.0, math.inf)))
        seen = (dt_raw.float() + dt_bias.float())[self.encrypted(mod)]  # [N, H]
        self._check(mod, "u", seen)
        lo_o, hi_o = seen.amin(0), seen.amax(0)
        width = (hi_o - lo_o).clamp_min(1e-3)
        lo = (lo_o - self.spec.decay_margin * width).tolist()
        hi = (hi_o + self.spec.decay_margin * width).tolist()
        dt_c, dA_c = fit_mamba_decay_chebyshev(A_log, lo, hi, self.spec.decay_deg, dt_limit=limit)
        mod.deg = self.spec.decay_deg
        _set(mod, "u_min", lo)
        _set(mod, "u_max", hi)
        _set(mod, "dt_cheb_coeffs", dt_c)
        _set(mod, "dA_cheb_coeffs", dA_c)
        span = mod.u_min + (mod.u_max - mod.u_min) * torch.linspace(0.0, 1.0, 4097, device=seen.device)[:, None]
        scale = torch.ones_like(mod.u_min)
        if self.spec.decay_stable:
            peak = eval_chebyshev_torch(span, mod.u_min, mod.u_max, mod.dA_cheb_coeffs, cast_back=False).abs().amax(0)
            scale = peak.clamp_min(1.0)
            _set(mod, "dA_cheb_coeffs", (mod.dA_cheb_coeffs / scale[:, None]).tolist())
        rows = torch.randperm(seen.shape[0], device=seen.device, generator=self.generator)[: LSQ_SAMPLES // seen.shape[1]]
        u = seen[rows]
        a = -torch.exp(A_log.float())
        dt, dA = _torch_dt(u, limit), torch.exp(a * _torch_dt(u, limit))
        dt_p = eval_chebyshev_torch(u, mod.u_min, mod.u_max, mod.dt_cheb_coeffs, cast_back=False)
        dA_p = eval_chebyshev_torch(u, mod.u_min, mod.u_max, mod.dA_cheb_coeffs, cast_back=False)
        dA_span = eval_chebyshev_torch(span, mod.u_min, mod.u_max, mod.dA_cheb_coeffs, cast_back=False)
        # The recurrence's largest amplification over any run of encrypted positions in a row: max over t of
        # sum_{s<k<=t} log|P_h(u_k)|, from the full [B, T, H] u (other positions contribute log 1; a zero, which resets
        # the state, counts as log 1e-30 so no run spans it).
        u_all = dt_raw.float() + dt_bias.float()
        p_all = eval_chebyshev_torch(u_all, mod.u_min, mod.u_max, mod.dA_cheb_coeffs, cast_back=False).abs()
        log_p = torch.where(p_all == 0, torch.full_like(p_all, -69.0), p_all.log())
        log_p = torch.where(self.encrypted(mod)[..., None], log_p, torch.zeros_like(log_p))
        csum = log_p.cumsum(1)
        csum = torch.cat([torch.zeros_like(csum[:, :1]), csum], 1)
        growth = (csum - csum.cummin(1).values).amax((0, 1))  # [H]
        self._done(mod, {
            "family": op_family(mod), "deg": mod.deg, "u_lo_hi": torch.stack([lo_o, hi_o], -1).tolist(),
            "dA_max_abs_err": float((dA_p - dA).abs().max()),
            "dt_max_rel_err": float(((dt_p - dt).abs().amax(0) / dt.abs().amax(0).clamp_min(1e-30)).max()),
            "dA_seen_frac_negative": float((dA_p < 0).float().mean()),
            "dA_seen_frac_zero": float((dA_p == 0).float().mean()),
            "dA_seen_frac_above_1": float((dA_p > 1).float().mean()),
            # where the scan's former clamp to [1e-4, 0.99999] would have changed P_h
            "dA_seen_frac_outside_old_clamp": float(((dA_p < 1e-4) | (dA_p > 0.99999)).float().mean()),
            "dA_domain_min_max": [float(dA_span.min()), float(dA_span.max())],
            "dA_seen_max": float(dA_p.max()),
            "stable_scale_max": float(scale.max()),
            "dA_domain_max_by_head": dA_span.amax(0).tolist(),
            "log_growth_max": float(growth.max()),
            "log_growth_by_head": growth.tolist(),
        })

    def _attn(self, mod: FHEAttention, args: tuple, kwargs: dict) -> None:
        if self.spec.attn == "sq_poly":
            return self._attn_sq(mod, args, kwargs)
        hs = args[0] if args else kwargs["hidden_states"]
        bsz, q_len, _ = hs.shape
        q = mod.q_proj(hs).view(bsz, q_len, mod.num_heads, mod.head_dim).transpose(1, 2).float()
        k = mod.k_proj(hs).view(bsz, q_len, mod.num_key_value_heads, mod.head_dim).transpose(1, 2)
        k = _repeat_kv(k, mod.num_key_value_groups).float()
        allowed = mod._build_allowed_mask(
            bsz=bsz, q_len=q_len, k_len=q_len, device=hs.device,
            attention_mask=kwargs.get("attention_mask", args[1] if len(args) > 1 else None),
            position_ids=kwargs.get("position_ids"), cache_position=kwargs.get("cache_position"),
        ).expand(bsz, 1, q_len, q_len)
        rows = self.encrypted(mod)  # [B, T] query rows the circuit evaluates
        s = self.spec
        shifts, a_list, b_list, z_lo, z_hi, inv, x_min, zeta = [], [], [], [], [], [], [], []
        n_keys = allowed.sum(-1).float()  # [B, 1, T]
        for h in range(mod.num_heads):
            scores = (q[:, h] @ k[:, h].transpose(-2, -1)) * mod.scaling  # [B, T, T]
            scores = scores.masked_fill(~allowed[:, 0], float("-inf"))
            m = float(scores.amax(-1)[rows].max())
            if not math.isfinite(m):
                raise RuntimeError(f"{self.names[id(mod)]} head {h}: non-finite scores (overflow upstream)")
            x = (scores - m)[rows]  # [R, T], -inf off the allowed keys
            x_min.append(float(x[torch.isfinite(x)].min()))
            if s.attn == "pow_exp":
                w = 1.0 + x / s.attn_deg
                for _ in range(s.attn_deg.bit_length() - 1):
                    w = w.square()
            else:
                t = (2.0 * x + s.attn_B) / s.attn_B
                w = eval_cheb(x, None, fit_attention_exp_chebyshev(s.attn, s.attn_B, mod.exp_deg), t=t)
            w = torch.where(torch.isfinite(x), w, torch.zeros_like(w))
            z = w.sum(-1).double()  # [R]
            n = n_keys[:, 0][rows].double()
            shifts.append(m)
            if s.attn_norm == "static_count":
                design = torch.stack([torch.ones_like(n), n], dim=-1)
                a, b = torch.linalg.lstsq(design, z[:, None]).solution[:, 0].tolist()
                if not (a > 0.0 and b >= 0.0):
                    a, b = float(z.median()), 0.0
                a_list.append(a)
                b_list.append(b)
                ratio = z / (a + b * n)
                zeta.append([float(ratio.quantile(q_)) for q_ in (0.001, 0.5, 0.999)])
            elif s.attn_norm == "soft_inv":
                hi = float(z.max()) * (1.0 + s.norm_margin)
                lo, coeffs = soft_inverse_power(z, 1.0, s.attn_inv_deg, hi, grid_weight=s.soft_grid)
                z_lo.append(lo)
                z_hi.append(hi)
                inv.append(coeffs)
                h = z * eval_cheb(z, None, coeffs, t=(2.0 * z - (hi + lo)) / (hi - lo))
                zeta.append([float(h.quantile(q_)) for q_ in (0.001, 0.5, 0.999)])
            else:
                lo, hi = float(z.min()) / (1.0 + s.norm_margin), float(z.max()) * (1.0 + s.norm_margin)
                z_lo.append(lo)
                z_hi.append(hi)
                inv.append(fit_chebyshev_1d(_np_inv, lo, hi, s.attn_inv_deg))
        deg = s.attn_deg if s.attn == "pow_exp" else mod.exp_deg
        big_b = 1.75 * deg if s.attn == "pow_exp" else s.attn_B
        mod.mode, mod.exp_deg, mod.logit_range_B = s.attn, deg, big_b
        mod.norm_mode = "static_count" if s.attn_norm == "static_count" else "poly_inv"
        _set(mod, "shift_m", shifts)
        _set(mod, "exp_cheb_coeffs", fit_attention_exp_chebyshev(s.attn, big_b, deg))
        if s.attn_norm == "static_count":
            _set(mod, "z_intercept", a_list)
            _set(mod, "z_slope", b_list)
            for name in ("inv_sum_min", "inv_sum_max", "inv_cheb_coeffs"):
                _set(mod, name, [])
        else:
            mod.inv_deg = s.attn_inv_deg
            _set(mod, "inv_sum_min", z_lo)
            _set(mod, "inv_sum_max", z_hi)
            _set(mod, "inv_cheb_coeffs", inv)
        self._done(mod, {"family": "attn", "shift_m": shifts, "min_s_minus_m": x_min, "zeta_q001_q50_q999": zeta})

    def _attn_inputs(self, mod: FHEAttention, args: tuple, kwargs: dict):
        """``(q, k, allowed [B, 1, T, T], encrypted rows [B, T])`` of the layer's first call."""
        hs = args[0] if args else kwargs["hidden_states"]
        bsz, q_len, _ = hs.shape
        q = mod.q_proj(hs).view(bsz, q_len, mod.num_heads, mod.head_dim).transpose(1, 2).float()
        k = mod.k_proj(hs).view(bsz, q_len, mod.num_key_value_heads, mod.head_dim).transpose(1, 2)
        k = _repeat_kv(k, mod.num_key_value_groups).float()
        allowed = mod._build_allowed_mask(
            bsz=bsz, q_len=q_len, k_len=q_len, device=hs.device,
            attention_mask=kwargs.get("attention_mask", args[1] if len(args) > 1 else None),
            position_ids=kwargs.get("position_ids"), cache_position=kwargs.get("cache_position"),
        ).expand(bsz, 1, q_len, q_len)
        return q, k, allowed, self.encrypted(mod)

    def _attn_sq(self, mod: FHEAttention, args: tuple, kwargs: dict) -> None:
        """``sq_poly`` per head: shift the scores (``u = s - s_first - m_h`` or ``s - m_h``), fit ``g`` on the observed
        range of ``u`` widened by ``attn_margin`` on each side (``exp``: Chebyshev interpolation of ``exp(u/2^j)``;
        ``relu``: least squares over the observed ``u`` plus a ``soft_grid`` share of a uniform grid; ``affine``: exact),
        then the row normalization on the sums ``Z`` the fitted kernel gives. ``m_h`` is the median row maximum for
        ``exp`` (the shift cancels in ``w / Z``; it centres the typical row's top key at ``u = 0``), and for ``affine``
        and ``relu`` the ``-b`` from ``SQ_SHIFT_GRID`` whose exact kernel is closest to the softmax in total variation.
        Records the kernel's and the circuit's total variation to the exact softmax, the fit error and the ranges."""
        s = self.spec
        q, k, allowed, rows = self._attn_inputs(mod, args, kwargs)
        n_keys = allowed[:, 0].sum(-1).double()[rows]  # [R]
        n_rows = int(rows.sum())
        sub = torch.randperm(n_rows, device=q.device, generator=self.generator)[:TV_ROWS]
        target = sq_poly_target(s.attn_kernel, s.attn_sq)
        fields = ("shift_m", "g_lo", "g_hi", "g_coeffs", "z_intercept", "z_slope", "inv_sum_min", "inv_sum_max",
                  "inv_cheb_coeffs")
        staged = s.attn_norm == "staged"
        fit: dict[str, list] = {f: [] for f in (*fields, "stage_lo", "stage_hi", "stage_coeffs")}
        heads: dict[str, list] = {f: [] for f in ("b", "u_lo_hi", "g_fit_rel_err", "tv_kernel", "tv_circuit",
                                                  "row_max_q01_q50_q99", "z_q001_q50_q999", "zy_q001_q50_q999",
                                                  "stage_z_min_max", "stage_zy_q001_q50_q999",
                                                  "stage_domain_zy_min_max")}
        for h in range(mod.num_heads):
            scores = (q[:, h] @ k[:, h].transpose(-2, -1)) * mod.scaling  # [B, T, T]
            if s.attn_shift == "first_key":
                scores = scores - scores.gather(-1, allowed[:, 0].float().argmax(-1, keepdim=True))
            x = scores.masked_fill(~allowed[:, 0], float("-inf"))[rows]  # [R, T]
            del scores
            fin = torch.isfinite(x)
            row_max = x.amax(-1)
            self._check(mod, f"head {h} row maxima", row_max)
            p_exact = torch.softmax(x[sub], -1)
            b = None
            if s.attn_kernel == "exp":
                m = float(row_max.median())
            else:
                tvs = [total_variation(F.normalize(sq_poly_kernel(s.attn_kernel, x[sub] + c), p=1.0, dim=-1), p_exact)
                       for c in SQ_SHIFT_GRID]
                b = SQ_SHIFT_GRID[int(np.argmin(tvs))]
                m = -b
            u = x - m
            seen = u[fin]
            lo_o, hi_o = float(seen.min()), float(seen.max())
            width = max(hi_o - lo_o, 1e-3)
            lo, hi = lo_o - s.attn_margin * width, hi_o + s.attn_margin * width
            if s.attn_kernel == "affine":
                deg, coeffs = 1, [0.5 * (hi + lo), 0.5 * (hi - lo)]
            elif s.attn_kernel == "relu":
                deg = s.attn_deg
                coeffs = lsq_chebyshev_on(target, _subsample(seen, LSQ_SAMPLES, self.generator), lo, hi, deg,
                                          grid_weight=s.soft_grid)
            else:
                deg = s.attn_deg
                coeffs = fit_chebyshev_1d(target, lo, hi, deg)
            del seen
            grid = torch.linspace(lo_o, hi_o, 8193, dtype=torch.float64, device=q.device)
            want = torch.as_tensor(target(grid.cpu().numpy()), device=q.device)
            got = eval_cheb(grid, None, coeffs, t=(2.0 * grid - (hi + lo)) / (hi - lo))
            fit_err = float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))
            # The circuit's own fp32 arithmetic (FHEAttention._kernel), on the row's keys only.
            g = eval_chebyshev_torch(torch.where(fin, u, 0.5 * (lo + hi)), lo, hi, coeffs, cast_back=False)
            for _ in range(0 if staged else s.attn_sq):
                g = g.square()
            w = torch.where(fin, g, torch.zeros_like(g))
            del g
            z_raw = w.sum(-1).double()  # [R]
            self._check(mod, f"head {h} row sums", z_raw)
            a_c, b_c = 1.0, 0.0
            if s.attn_norm in ("static_count", "count_inv", "staged"):
                design = torch.stack([torch.ones_like(n_keys), n_keys], dim=-1)
                a_c, b_c = torch.linalg.lstsq(design, z_raw[:, None]).solution[:, 0].tolist()
                if not (a_c > 0.0 and b_c >= 0.0):
                    a_c, b_c = float(z_raw.median()), 0.0
            scale = 1.0 / (a_c + b_c * n_keys)
            z = z_raw * scale
            stages = []
            if staged:
                # Each stage fits the sums its predecessors' polynomials leave (downstream of itself, like every op). The
                # sum of squares of a near-distribution reaches 1 on a row with one dominant key, which the flat early
                # stages of calibration rows never show, so every domain covers 1.
                t = w * scale[:, None].float()
                for _ in range(s.attn_sq):
                    t = t.square()
                    z = t.sum(-1).double()
                    self._check(mod, f"head {h} stage {len(stages)} sums", z)
                    z_lo, z_hi, c = relative_inverse(z, s.attn_inv_deg, margin=s.attn_inv_margin, grid_weight=s.soft_grid,
                                                     cover_max=1.0)
                    y = eval_cheb(z, None, c, t=(2.0 * z - (z_hi + z_lo)) / (z_hi - z_lo))
                    for _ in range(s.attn_newton):
                        y = y * (2.0 - z * y)
                    t = t * y[:, None].float()
                    zy = z * y
                    # z p(z) over the whole domain before Newton: Newton converges where it lies in (0, 2).
                    span = torch.logspace(math.log10(z_lo), math.log10(z_hi), 4097, dtype=torch.float64, device=z.device)
                    span_zy = span * eval_cheb(span, None, c, t=(2.0 * span - (z_hi + z_lo)) / (z_hi - z_lo))
                    stages.append((z_lo, z_hi, c, [float(z.min()), float(z.max())],
                                   [float(zy.quantile(q_)) for q_ in (0.001, 0.5, 0.999)],
                                   [float(span_zy.min()), float(span_zy.max())]))
                inv, p_circuit = [], t[sub]
                del t
            elif s.attn_norm == "static_count":
                y, z_lo, z_hi, inv = torch.ones_like(z), 0.5, 2.0, []
            elif s.attn_norm in ("soft_inv", "count_inv"):
                z_hi = float(z.max()) * (1.0 + s.norm_margin)
                z_lo, inv = soft_inverse_power(z, 1.0, s.attn_inv_deg, z_hi, grid_weight=s.soft_grid)
                y = eval_cheb(z, None, inv, t=(2.0 * z - (z_hi + z_lo)) / (z_hi - z_lo))
                for _ in range(s.attn_newton):
                    y = y * (2.0 - z * y)
            else:
                raise ValueError(f"sq_poly takes attn_norm static_count, soft_inv, count_inv or staged, not {s.attn_norm!r}")
            if not staged:
                zy = z * y
                p_circuit = w[sub] * (y * scale)[sub, None].float()
            heads["b"].append(b)
            heads["u_lo_hi"].append([lo_o, hi_o])
            heads["g_fit_rel_err"].append(fit_err)
            heads["tv_kernel"].append(total_variation(
                F.normalize(sq_poly_kernel(s.attn_kernel, x[sub] - m), p=1.0, dim=-1), p_exact))
            heads["tv_circuit"].append(total_variation(torch.nan_to_num(p_circuit, nan=0.0), p_exact))
            heads["row_max_q01_q50_q99"].append([float(row_max.quantile(q_)) for q_ in (0.01, 0.5, 0.99)])
            heads["z_q001_q50_q999"].append([float(z_raw.quantile(q_)) for q_ in (0.001, 0.5, 0.999)])
            heads["zy_q001_q50_q999"].append([float(zy.quantile(q_)) for q_ in (0.001, 0.5, 0.999)])
            heads["stage_z_min_max"].append([st[3] for st in stages])
            heads["stage_zy_q001_q50_q999"].append([st[4] for st in stages])
            heads["stage_domain_zy_min_max"].append([st[5] for st in stages])
            for f, v in zip(fields, (m, lo, hi, coeffs, a_c, b_c, z_lo, z_hi, inv)):
                fit[f].append(v)
            for f, v in zip(("stage_lo", "stage_hi", "stage_coeffs"), zip(*stages) if stages else ((), (), ())):
                fit[f].append(list(v))
            del x, fin, u, w, p_exact
        mod.mode, mod.kernel, mod.squarings, mod.shift_mode = "sq_poly", s.attn_kernel, s.attn_sq, s.attn_shift
        mod.exp_deg, mod.inv_deg, mod.inv_newton = deg, s.attn_inv_deg, s.attn_newton
        mod.norm_mode = {"static_count": "static_count", "count_inv": "count_inv", "staged": "staged"}.get(
            s.attn_norm, "poly_inv")
        mod.logit_range_B = max(hi_ - lo_ for lo_, hi_ in zip(fit["g_lo"], fit["g_hi"]))
        _set(mod, "exp_cheb_coeffs", [])
        if not fit["inv_cheb_coeffs"][0]:  # static_count and staged: no single 1/z series
            for f in ("inv_sum_min", "inv_sum_max", "inv_cheb_coeffs"):
                fit[f] = []
        # Per head, a list over stages -> per stage, a list over heads.
        for f in ("stage_lo", "stage_hi", "stage_coeffs"):
            fit[f] = [list(stage) for stage in zip(*fit[f])]
        for f, v in fit.items():
            _set(mod, f, v)
        self._done(mod, {"family": "attn", "shift_m": fit["shift_m"],
                         "min_s_minus_m": [lo_hi[0] for lo_hi in heads["u_lo_hi"]],
                         "zeta_q001_q50_q999": heads["zy_q001_q50_q999"], "heads": heads})


def eval_cheb(x: torch.Tensor, bound: float | None, coeffs: list[float], *, t: torch.Tensor | None = None) -> torch.Tensor:
    """Chebyshev series in float64 at ``t = x / bound`` (or the given ``t``)."""
    t = (x.double() / bound) if t is None else t.double()
    c = torch.as_tensor(coeffs, dtype=torch.float64, device=t.device)
    b1, b2 = torch.zeros_like(t), torch.zeros_like(t)
    for k in range(len(coeffs) - 1, 0, -1):
        b1, b2 = 2.0 * t * b1 - b2 + c[k], b1
    return t * b1 - b2 + c[0]


# ---------------------------------------------------------------------------
# Writing the calibrated circuit back to its config
# ---------------------------------------------------------------------------


def _floats(buf: torch.Tensor):
    return buf.detach().float().cpu().tolist()


def _norm_cfg(mod: PolyRMSNorm):
    if mod.group_size is None:
        return NormPolyConfig(deg=mod.deg, v_min=float(mod.v_min_buf), v_max=float(mod.v_max_buf),
                              cheb_coeffs=_floats(mod.cheb_coeffs), newton_steps=mod.newton_steps)
    return GroupNormPolyConfig(deg=mod.deg, v_min=_floats(mod.v_min_buf), v_max=_floats(mod.v_max_buf),
                               cheb_coeffs=_floats(mod.cheb_coeffs), newton_steps=mod.newton_steps)


def _act_cfg(mod: _PolyElementwiseAct) -> ActPolyConfig:
    return ActPolyConfig(deg=mod.deg, bound=mod.bound, cheb_coeffs=_floats(mod.cheb_coeffs))


def _decay_cfg(mod: PolyMamba2Decay) -> MambaDecayPolyConfig:
    return MambaDecayPolyConfig(mode=mod.mode, deg=mod.deg, u_min=_floats(mod.u_min), u_max=_floats(mod.u_max),
                                dt_cheb_coeffs=_floats(mod.dt_cheb_coeffs), dA_cheb_coeffs=_floats(mod.dA_cheb_coeffs))


def _attn_cfg(mod: FHEAttention) -> AttentionPolyConfig:
    return AttentionPolyConfig(
        mode=mod.mode, shift_m=_floats(mod.shift_m), logit_range_B=mod.logit_range_B, exp_deg=mod.exp_deg,
        exp_cheb_coeffs=_floats(mod.exp_cheb_coeffs), inv_deg=mod.inv_deg, inv_sum_min=_floats(mod.inv_sum_min),
        inv_sum_max=_floats(mod.inv_sum_max), inv_cheb_coeffs=_floats(mod.inv_cheb_coeffs), norm_mode=mod.norm_mode,
        z_intercept=_floats(mod.z_intercept), z_slope=_floats(mod.z_slope), inv_newton=mod.inv_newton,
        kernel=mod.kernel, squarings=mod.squarings, shift_mode=mod.shift_mode, g_lo=_floats(mod.g_lo),
        g_hi=_floats(mod.g_hi), g_coeffs=_floats(mod.g_coeffs), stage_lo=_floats(mod.stage_lo),
        stage_hi=_floats(mod.stage_hi), stage_coeffs=_floats(mod.stage_coeffs),
    )


def write_back(ctrl: FHECircuitController) -> FHECircuitConfig:
    """The live modules' polynomials, domains and degrees, into ``ctrl.config``."""
    cfg = ctrl.config
    cfg.final_norm = _norm_cfg(ctrl._final_norm_wrapper)
    for key, wrappers in ctrl._layer_wrappers.items():
        lcfg = cfg.layers[key]
        lcfg.norm = _norm_cfg(wrappers["norm"])
        mixer = wrappers["mixer"]
        if isinstance(mixer, FHEMLP):
            lcfg.relu2 = _act_cfg(mixer.act_fn)
        elif isinstance(mixer, FHEMamba2Mixer):
            lcfg.conv_silu = _act_cfg(mixer.conv_silu)
            lcfg.gate_silu = _act_cfg(mixer.gate_silu)
            lcfg.group_norm = _norm_cfg(mixer.norm)
            if mixer.decay.mode == "poly_selective":
                lcfg.mamba_decay = _decay_cfg(mixer.decay)
        elif isinstance(mixer, FHEAttention):
            lcfg.attn = _attn_cfg(mixer)
    attn = [lc.attn for lc in cfg.layers.values() if lc.attn is not None]
    if attn:
        cfg.attn_mode = attn[0].mode
    cfg.calibration_digest_sha256 = ""
    cfg.refresh_summary()
    cfg.validate()
    return cfg


def calibrate_circuit(
    model: nn.Module, spec: CalibrationSpec, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    *, site_alpha: dict[str, float] | None = None,
) -> tuple[FHECircuitController, dict]:
    """Install a circuit with ``spec.decay`` Mamba decay on ``model`` (alpha=1, ``spec.exact`` held exact), calibrate
    it on the rows, and return its controller and the per-site calibration record. The config is ``ctrl.config``.
    ``site_alpha`` runs the norms of those sites (``schema.NORM_SITES``) at their own alpha in the calibration forward
    (a tapered norm mid-ramp); they are still fitted."""
    cfg = build_default_fhe_config(model, preset="medium", mamba_decay_mode=spec.decay)
    cfg.plaintext_prefix_tokens = spec.prefix
    cfg.exact_ops = sorted(spec.exact)
    ctrl = install_fhe_circuit(model, cfg, train_safety_clamp=False)
    norms = ctrl.norm_sites()
    for site, alpha in (site_alpha or {}).items():
        for mod in norms[site]:
            mod.alpha = alpha
    was_training = model.training
    model.eval()
    sites = Calibration(ctrl, spec).run(input_ids, attention_mask)
    model.train(was_training)
    write_back(ctrl)
    return ctrl, sites


# ---------------------------------------------------------------------------
# Calibration rows (train splits only)
# ---------------------------------------------------------------------------


def _chat(tokenizer, messages: list[dict]) -> list[int]:
    return tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=False, return_dict=False)


def chat_rows(tokenizer, *, n_each: int, max_length: int, seed: int, ultrachat_split: str = "train_sft") -> list[list[int]]:
    ultra = load_dataset("HuggingFaceH4/ultrachat_200k", split=ultrachat_split).shuffle(seed=seed).select(range(n_each))
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed).select(range(n_each))
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=seed).select(range(n_each))
    rows = [_chat(tokenizer, r["messages"]) for r in ultra]
    rows += [_chat(tokenizer, [{"role": "user", "content": gsm8k_prompt(r["question"])},
                               {"role": "assistant", "content": r["answer"].replace("####", "The answer is")}])
             for r in gsm]
    rows += [_chat(tokenizer, [{"role": "user", "content": arc_prompt(r)}, {"role": "assistant", "content": r["answerKey"]}])
             for r in arc]
    return [r[:max_length] for r in rows]


def pad_rows(rows: list[list[int]], pad_id: int, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded ``(input_ids, attention_mask)``: padding after a row's tokens never reaches them (causal)."""
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [pad_id] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device)
    return ids, mask


def corpus_chats(corpus: str, split: str) -> list[dict]:
    """The rows of ``data/<split>.jsonl`` in a Hub dataset named ``repo@revision`` (WS3's distillation corpus: chat
    ``messages`` plus ``domain`` and provenance)."""
    repo, _, revision = corpus.partition("@")
    path = hf_hub_download(repo, f"data/{split}.jsonl", repo_type="dataset", revision=revision or None)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def domain_round_robin(rows: list[dict], n: int, seed: int) -> list[dict]:
    """``n`` rows taken one per domain in turn after a seeded shuffle, so a rare domain is represented: a domain's
    extremes set the circuit's domains."""
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    by_domain: dict[str, list[dict]] = {}
    for row in shuffled:
        by_domain.setdefault(row["domain"], []).append(row)
    queues = [by_domain[d] for d in sorted(by_domain)]
    picked: list[dict] = []
    for i in range(max(len(q) for q in queues)):
        for q in queues:
            if i < len(q) and len(picked) < n:
                picked.append(q[i])
    return picked


def calibration_rows(tokenizer, *, n_wiki: int = 8, n_chat_each: int = 8, max_length: int = 1024, seed: int = 1234,
                     corpus: str | None = None, corpus_rows: int = 128):
    """WikiText-103 train windows past the profile's and the pilot's, plus UltraChat, GSM8K and ARC train chats; or,
    with ``corpus``, ``corpus_rows`` rows of its ``calib`` split drawn across its domains."""
    if corpus:
        rows = [_chat(tokenizer, r["messages"])[:max_length]
                for r in domain_round_robin(corpus_chats(corpus, "calib"), corpus_rows, seed)]
    else:
        wiki = wikitext_windows(tokenizer, "train", n_wiki * (max_length - 1), max_length, skip_tokens=8_000_000).tolist()
        rows = wiki + chat_rows(tokenizer, n_each=n_chat_each, max_length=max_length, seed=seed)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return pad_rows(rows, pad)


# ---------------------------------------------------------------------------
# diag: compare designs on one model
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_circuit(model, ctrl: FHECircuitController | None, ppl_windows: torch.Tensor, kl_ids, kl_mask, teacher_logp,
                  *, score_from: int, batch: int = 4) -> dict:
    """WikiText perplexity (positions >= score_from; a non-finite position scores log V), KL(stock || model) on the
    chat rows' encrypted positions, and per-family out-of-range fractions over the perplexity batches."""
    total, count, nonfinite, oor = 0.0, 0, 0, []
    if ctrl is not None:
        ctrl.set_collect_aux(True)
    for i in range(0, ppl_windows.shape[0], batch):
        ids = ppl_windows[i : i + batch].cuda()
        logits = model(input_ids=ids, use_cache=False).logits[:, score_from - 1 : -1].float()
        if ctrl is not None:
            oor.append(ctrl.out_of_range_by_family())
            ctrl.collect_and_reset_aux()
        finite = torch.isfinite(logits).all(-1)
        nonfinite += int((~finite).sum())
        nll = F.cross_entropy(torch.where(finite[..., None], logits, 0.0).flatten(0, 1), ids[:, score_from:].flatten(),
                              reduction="none")
        total += float(torch.where(finite.flatten(), nll, math.log(logits.shape[-1])).sum())
        count += nll.numel()
    if ctrl is not None:
        ctrl.set_collect_aux(False)
        ctrl.reset_aux()
    kl_rows = []
    for r in range(kl_ids.shape[0]):
        keep = kl_mask[r].bool().clone()
        keep[:score_from] = False
        s_logp = F.log_softmax(model(input_ids=kl_ids[r : r + 1], use_cache=False).logits[0].float(), -1)
        t_logp = teacher_logp[r].float()
        kl_rows.append((t_logp.exp() * (t_logp - s_logp)).sum(-1)[keep])
    kl_pos = torch.cat(kl_rows)
    kl_finite = torch.isfinite(kl_pos)
    out = {
        "ppl": math.exp(min(total / count, 700.0)), "nonfinite_positions": nonfinite, "tokens": count,
        "kl_mean": float(kl_pos[kl_finite].mean()) if kl_finite.any() else float("nan"),
        "kl_p99": float(kl_pos[kl_finite].quantile(0.99)) if kl_finite.any() else float("nan"),
        "kl_nonfinite": int((~kl_finite).sum()),
    }
    if oor:
        out["oor"] = {k: float((np.max if k.startswith("absmax_") else np.mean)([o.get(k, 0.0) for o in oor]))
                      for k in oor[0]}
    return out


def diag(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    revision = args.revision or None  # "" for a local checkpoint
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    calib_ids, calib_mask = calibration_rows(tok, n_wiki=args.calib_wiki, n_chat_each=args.calib_chat,
                                             corpus=args.corpus, corpus_rows=args.calib_rows)
    ppl_windows = wikitext_windows(tok, "test", args.ppl_windows * 1023, 1024)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    kl_ids, kl_mask = pad_rows(chat_rows(tok, n_each=args.kl_rows, max_length=1024, seed=99,
                                         ultrachat_split="test_sft"), pad)
    with torch.no_grad():
        # Unpadded rows, one at a time, as score_circuit runs the student; bf16 keeps them small.
        teacher_logp = [F.log_softmax(model(input_ids=kl_ids[r : r + 1], use_cache=False).logits[0].float(), -1)
                        .to(torch.bfloat16) for r in range(kl_ids.shape[0])]
    report: dict = {"model": args.model, "calibration": {"rows": int(calib_ids.shape[0]),
                                                         "tokens": int(calib_mask.sum()), "corpus": args.corpus},
                    "ppl_windows": int(ppl_windows.shape[0]), "kl_rows": int(kl_ids.shape[0]), "variants": {}}
    report["base"] = score_circuit(model, None, ppl_windows, kl_ids, kl_mask, teacher_logp, score_from=args.score_from)
    print(json.dumps({"base": report["base"]}), flush=True)

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")

    for item in args.variant:
        name, _, text = item.partition("=")
        spec = CalibrationSpec.parse(text)
        start = time.time()
        try:
            ctrl, sites = calibrate_circuit(model, spec, calib_ids, calib_mask)
        except Exception as exc:  # a design that cannot be fitted is a result, not a crash
            report["variants"][name] = {"spec": dataclasses.asdict(spec), "error": repr(exc),
                                        "sites": _site_summary(getattr(exc, "calibration_sites", {}))}
            print(json.dumps({name: repr(exc)}), flush=True)
            save()
            unwrap_fhe_circuit(model)
            continue
        result = score_circuit(model, ctrl, ppl_windows, kl_ids, kl_mask, teacher_logp, score_from=args.score_from)
        result.update(spec=dataclasses.asdict(spec), calib_s=round(time.time() - start, 1),
                      ckks=ctrl.config.summary.to_dict(), sites=_site_summary(sites))
        if args.save_configs:
            ctrl.config.save(args.out.parent / f"fhe_circuit_config_{name}.json")
        report["variants"][name] = result
        print(json.dumps({name: {k: result[k] for k in ("ppl", "nonfinite_positions", "kl_mean", "kl_p99")}}), flush=True)
        unwrap_fhe_circuit(ctrl)
        save()
    save()


def _site_summary(sites: dict[str, dict]) -> dict:
    """Per family: the worst excursion seen at calibration (norm variance over its median, activation rms error)."""
    out: dict[str, dict] = {}
    for name, rec in sites.items():
        fam = out.setdefault(rec["family"], {})
        if "max_over_median" in rec:
            fam["max_over_median"] = max(fam.get("max_over_median", 0.0), max(rec["max_over_median"]))
            fam["min_over_median"] = min(fam.get("min_over_median", 1.0), min(rec["min_over_median"]))
            site = out.setdefault(f"norm_site:{rec['site']}", {})
            site.setdefault("by_layer", {})[name.split(".")[2] if ".layers." in name else name] = {
                "median_v": rec["median_v"], "max_over_median": max(rec["max_over_median"]),
                "p01_over_median": min(p[0] for p in rec["p01_p99_over_median"]),
                "p99_over_median": max(p[1] for p in rec["p01_p99_over_median"])}
            site["max_over_median"] = max(v["max_over_median"] for v in site["by_layer"].values())
            site["p99_over_median"] = max(v["p99_over_median"] for v in site["by_layer"].values())
            site["p01_over_median"] = min(v["p01_over_median"] for v in site["by_layer"].values())
        if "rms_err" in rec:
            fam["max_rms_err_over_rms_x"] = max(fam.get("max_rms_err_over_rms_x", 0.0), rec["rms_err"] / max(rec["rms_x"], 1e-12))
            fam["max_bound"] = max(fam.get("max_bound", 0.0), rec["bound"])
            fam.setdefault("by_layer", {})[f"{name.split('.')[2]}.{name.rsplit('.', 1)[-1]}"] = {
                k: rec[k] for k in ("abs_max", "bound", "deg", "rms_x", "rms_y", "rms_err", "abs_q999_q9999")}
        if "dA_max_abs_err" in rec:
            for key in ("dA_max_abs_err", "dt_max_rel_err", "dA_seen_frac_negative", "dA_seen_frac_above_1",
                        "dA_seen_frac_outside_old_clamp", "dA_seen_max", "log_growth_max"):
                fam[f"max_{key}"] = max(fam.get(f"max_{key}", 0.0), rec[key])
            fam["dA_domain_min"] = min(fam.get("dA_domain_min", math.inf), rec["dA_domain_min_max"][0])
            fam["dA_domain_max"] = max(fam.get("dA_domain_max", -math.inf), rec["dA_domain_min_max"][1])
            fam.setdefault("by_layer", {})[name.split(".")[2]] = rec
        if "min_s_minus_m" in rec:
            fam["min_s_minus_m"] = min(fam.get("min_s_minus_m", 0.0), min(rec["min_s_minus_m"]))
            if rec["zeta_q001_q50_q999"]:
                fam.setdefault("zeta_q001_q50_q999_by_head", []).extend(rec["zeta_q001_q50_q999"])
            if "heads" in rec:
                fam.setdefault("heads", {})[name] = rec["heads"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("diag")
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    p.add_argument("--variant", action="append", required=True, help="name=key:value,... (CalibrationSpec)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ppl-windows", type=int, default=16)
    p.add_argument("--kl-rows", type=int, default=4, help="held-out chat rows per source (UltraChat test, GSM8K, ARC)")
    p.add_argument("--calib-wiki", type=int, default=8)
    p.add_argument("--calib-chat", type=int, default=8)
    p.add_argument("--corpus", help="calibrate on this Hub dataset's calib split (repo@revision) instead")
    p.add_argument("--calib-rows", type=int, default=128, help="with --corpus: rows drawn across its domains")
    p.add_argument("--score-from", type=int, default=5)
    p.add_argument("--save-configs", action="store_true")
    args = parser.parse_args()
    diag(args)


if __name__ == "__main__":
    main()
