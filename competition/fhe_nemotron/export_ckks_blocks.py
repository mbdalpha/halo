"""Export polynomial-student blocks as fixtures for the CKKS verifier in ``ckks_verify/``.

Each fixture is ``<name>.json`` (dimensions, polynomial coefficients read from the installed
student modules, tensor index) plus ``<name>.bin`` (little-endian tensors, float64 unless the index
gives a ``dtype``): the block's weights, a real input (the stock model's hidden state entering that
layer on a fixed prompt), the carried Mamba states, and the PyTorch polynomial student's output for
that input. A stack through the model's last layer also writes ``head.json``: the final norm and
lm_head, and the next-token logits of the chained student, the circuit's student and the stock model.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.fhe_nemotron.calibrate_ckks import build_calibrated_config
from competition.fhe_nemotron.patch_student import get_nemotron_backbone, install_fhe_circuit
from competition.fhe_nemotron.poly_ops import (
    FHEAttention,
    FHEMamba2Mixer,
    FHEMLP,
    FHEPolyModule,
    PolyRMSNorm,
    _repeat_kv,
)
from competition.fhe_nemotron.schema import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    FHECircuitConfig,
    _infer_block_type,
    _np_inv,
    eval_chebyshev_torch,
    fit_attention_exp_chebyshev,
    fit_chebyshev_1d,
)

FIXTURE_SCHEMA_VERSION = 4
# Weight tensors a compact export stores in the narrowest dtype that holds them exactly (bf16 for the BF16 checkpoint).
WEIGHT_TENSORS = frozenset({"up_proj", "down_proj", "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                            "lm_head"})
DEFAULT_PROMPT = (
    "The White Circle Halo competition asks whether a small hybrid language model can answer "
    "safety questions while every layer runs under homomorphic encryption."
)
TINY_CONFIG = {
    "vocab_size": 512,
    "hidden_size": 96,
    "intermediate_size": 200,
    "layers_block_type": ["mamba", "mlp", "attention"],
    "mamba_num_heads": 8,
    "mamba_head_dim": 12,
    "n_groups": 2,
    "ssm_state_size": 16,
    "conv_kernel": 4,
    "chunk_size": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
}


class _StopForward(Exception):
    pass


class _MaxAbs:
    """Forward hooks that record max |output| of named submodules (the refresh-site calibration)."""

    def __init__(self, sites: dict[str, tuple[nn.Module, Any]]) -> None:
        self.values: dict[str, float] = {}
        self.handles = [mod.register_forward_hook(self._hook(name, pick)) for name, (mod, pick) in sites.items()]

    def _hook(self, name: str, pick: Any):
        def fn(_m, _a, out):
            for key, t in pick(out).items():
                key = key or name
                self.values[key] = max(self.values.get(key, 0.0), float(t.detach().abs().max()))
        return fn

    def close(self) -> dict[str, float]:
        for h in self.handles:
            h.remove()
        return self.values


class _StepCache:
    """Conv and SSM state holder for one Mamba layer, read through poly_ops' cache helpers."""

    def __init__(self, layer_idx: int, mixer: FHEMamba2Mixer) -> None:
        self.conv_states = {layer_idx: torch.zeros(1, mixer.conv_dim, mixer.conv_kernel_size)}
        self.ssm_states = {layer_idx: torch.zeros(1, mixer.num_heads, mixer.head_dim, mixer.ssm_state_size)}
        self.seen = False

    def has_previous_state(self, layer_idx: int) -> bool:
        return self.seen


def load_stock_model(model_id: str, revision: str | None, tiny: bool) -> nn.Module:
    from transformers import AutoModelForCausalLM, NemotronHConfig  # noqa: PLC0415

    if tiny:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(NemotronHConfig(**_tiny_config_kwargs()))
        _randomize_tiny(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    return model.to(torch.float32).eval()


def _tiny_config_kwargs() -> dict[str, Any]:
    kwargs = dict(TINY_CONFIG)
    kinds = {"mamba": "linear_attention", "mlp": "mlp", "attention": "full_attention"}
    kwargs["layers_block_type"] = [kinds[k] for k in kwargs["layers_block_type"]]
    return kwargs


def _randomize_tiny(model: nn.Module) -> None:
    """Give the tiny model hidden states of the magnitude the default polynomial ranges expect."""
    gen = torch.Generator().manual_seed(1)
    backbone, _ = get_nemotron_backbone(model)
    with torch.no_grad():
        backbone.embeddings.weight.normal_(0.0, 0.8, generator=gen)
        for name, param in backbone.layers.named_parameters():
            if name.endswith(("dt_bias", "A_log", "D")) or "norm" in name:
                continue
            fan_in = param.shape[-1] if param.ndim > 1 else 1
            param.normal_(0.0, 0.5 / max(fan_in, 1) ** 0.5, generator=gen)


class _MinMax:
    """Running per-column min and max, the only statistics ``build_calibrated_config(coverage="0")`` reads."""

    def __init__(self, columns: int = 1) -> None:
        self.columns, self.lo, self.hi = columns, None, None

    def add(self, values: torch.Tensor) -> None:
        x = values.detach().float().reshape(-1, self.columns)
        lo, hi = x.amin(0), x.amax(0)
        self.lo = lo if self.lo is None else torch.minimum(self.lo, lo)
        self.hi = hi if self.hi is None else torch.maximum(self.hi, hi)

    def finish(self) -> dict[str, float] | list[dict[str, float]] | None:
        if self.lo is None:
            return None
        recs = [{"min": float(a), "max": float(b)} for a, b in zip(self.lo, self.hi, strict=True)]
        return recs if self.columns > 1 else recs[0]


def _norm_hook(stats: _MinMax, eps: float):
    return lambda _m, args: stats.add(args[0].float().square().mean(-1) + eps)


def _hook_layer(layer: nn.Module, handles: list) -> dict[str, Any]:
    """Register min/max hooks on every approximated op's input of one block (stock or student)."""
    bt = _infer_block_type(layer)
    rec: dict[str, Any] = {"block_type": bt, "norm_v": _MinMax()}
    handles.append(layer.norm.register_forward_pre_hook(_norm_hook(rec["norm_v"], float(layer.norm.variance_epsilon))))
    mixer = layer.mixer
    if bt == "mlp":
        rec["relu2_x"] = _MinMax()
        handles.append(mixer.up_proj.register_forward_hook(lambda _m, _a, out, s=rec["relu2_x"]: s.add(out)))
    elif bt == "mamba":
        heads, inner, conv_dim, conv = mixer.num_heads, mixer.intermediate_size, mixer.conv_dim, mixer.conv1d
        rec |= {
            "conv_silu_x": _MinMax(), "gate_silu_x": _MinMax(), "decay_u": _MinMax(heads),
            "group_norm_v": _MinMax(mixer.n_groups), "A_log": mixer.A_log.detach().float().tolist(),
            "time_step_limit": [float(v) for v in mixer.time_step_limit],
        }

        student = isinstance(mixer, FHEMamba2Mixer)

        def in_proj_hook(_m, _a, out):
            gate, xbc, dt_raw = out.split([inner, conv_dim, heads], dim=-1)
            rec["gate_silu_x"].add(gate)
            if not student:
                pre = F.conv1d(xbc.transpose(1, 2), conv.weight, conv.bias, padding=conv.kernel_size[0] - 1,
                               groups=conv_dim)[..., : xbc.shape[1]]
                rec["conv_silu_x"].add(pre)
            rec["decay_u"].add(dt_raw.float() + mixer.dt_bias.float())

        if student:
            # The student's SiLU sees the convolution over its cached inputs, also on a single-token step.
            handles.append(mixer.conv_silu.register_forward_pre_hook(lambda _m, args: rec["conv_silu_x"].add(args[0])))

        apply_gate = getattr(mixer.norm, "_apply_gate", F.silu)

        def group_norm_hook(_m, args):
            y, gate = args[0].float(), args[1].float()
            g = (y * apply_gate(gate)).reshape(*y.shape[:-1], -1, mixer.norm.group_size)
            rec["group_norm_v"].add(g.square().mean(-1) + float(mixer.norm.variance_epsilon))

        handles.append(mixer.in_proj.register_forward_hook(in_proj_hook))
        handles.append(mixer.norm.register_forward_pre_hook(group_norm_hook))
    else:
        heads = mixer.config.num_attention_heads
        rec |= {"row_max": _MinMax(heads), "row_lse": _MinMax(heads), "z_student": _MinMax(heads)}

        def attn_hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            bsz, t, _ = h.shape
            q = module.q_proj(h).view(bsz, t, -1, module.head_dim).transpose(1, 2).float()
            k = module.k_proj(h).view(bsz, t, -1, module.head_dim).transpose(1, 2).float()
            k = k.repeat_interleave(module.num_key_value_groups, dim=1)
            s = (q @ k.transpose(-1, -2)) * module.scaling
            causal = torch.ones(t, t, dtype=torch.bool).tril()
            masked = s.masked_fill(~causal, float("-inf"))
            rec["row_max"].add(masked.amax(-1).permute(0, 2, 1))
            rec["row_lse"].add(torch.logsumexp(masked, dim=-1).permute(0, 2, 1))
            if hasattr(module, "exp_cheb_coeffs"):
                shifted = s - module.shift_m.view(1, -1, 1, 1)
                w = eval_chebyshev_torch(shifted, -module.logit_range_B, 0.0, module.exp_cheb_coeffs, cast_back=False)
                rec["z_student"].add((w * causal).sum(-1).permute(0, 2, 1))

        handles.append(mixer.register_forward_pre_hook(attn_hook, with_kwargs=True))
    return rec


def _finish_layer(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: (v.finish() if isinstance(v, _MinMax) else v) for k, v in rec.items()}
    if rec["block_type"] == "attention":
        # calibrate_ckks reads row_max / row_lse per head; _fit_student_denominators reads attn_heads.
        z = out.pop("z_student") or [None] * len(out["row_max"])
        out["attn_heads"] = [{"row_max": m, "row_lse": l, "z_student": zz}
                             for m, l, zz in zip(out["row_max"], out["row_lse"], z, strict=True)]
    return out


def profile_prompt(model: nn.Module, input_ids: torch.Tensor, model_id: str, revision: str | None) -> dict[str, Any]:
    """Min/max of every approximated op's input on the stock model over ``input_ids``, in the profile layout
    ``calibrate_ckks.build_calibrated_config`` reads."""
    backbone, final_norm_attr = get_nemotron_backbone(model)
    handles: list = []
    sites = {str(idx): _hook_layer(layer, handles) for idx, layer in enumerate(backbone.layers)}
    final = _MinMax()
    final_norm = getattr(backbone, final_norm_attr)
    handles.append(final_norm.register_forward_pre_hook(_norm_hook(final, float(final_norm.variance_epsilon))))
    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    layers = {key: _finish_layer(rec) for key, rec in sites.items()}
    return {"layers": layers, "final_norm_v": final.finish(), "model": model_id, "revision": revision}


def _mark_prefix(module: nn.Module, start: int, seq: int) -> None:
    """Mark the plaintext prefix for the next direct call of ``module`` (or its submodules) on ``seq`` tokens at
    positions ``start..start+seq-1``. The circuit's own hook does this only on a backbone forward; the fixtures call
    blocks directly. A no-op when the circuit has no plaintext prefix."""
    prefix = next((m.prefix for m in module.modules() if isinstance(m, FHEPolyModule) and m.prefix is not None), None)
    if prefix is not None:
        prefix.mask = (torch.arange(start, start + seq) < prefix.length)[None]


def _norm_at(layer: nn.Module, x: torch.Tensor, start: int) -> torch.Tensor:
    _mark_prefix(layer, start, x.shape[1])
    return layer.norm(x)


def _mamba_steps(mixer: FHEMamba2Mixer, normed: torch.Tensor, cache: _StepCache, start: int = 0) -> torch.Tensor:
    """Run ``normed`` (positions ``start``...) token by token through the polynomial single-token step from
    ``cache``'s states, the recurrence the CKKS circuit evaluates (the parallel training scan clamps the decay inside
    a log)."""
    cache.seen = True
    outs = []
    with torch.no_grad():
        for t in range(normed.shape[1]):
            _mark_prefix(mixer, start + t, 1)
            outs.append(mixer(normed[:, t:t + 1], cache=cache))
    return torch.cat(outs, dim=1)


def _run_block(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """One block's full-sequence output ``x + mixer(norm(x))``, computed as the fixtures compute it: a Mamba block
    runs every token through its polynomial single-token step."""
    mixer = layer.mixer
    with torch.no_grad():
        normed = _norm_at(layer, x, 0)
        if isinstance(mixer, FHEMamba2Mixer):
            return x + _mamba_steps(mixer, normed, _StepCache(mixer.layer_idx, mixer))
        _mark_prefix(mixer, 0, x.shape[1])
        out = mixer(normed)
    return x + (out[0] if isinstance(out, tuple) else out)


def profile_layer(layer: nn.Module, x: torch.Tensor) -> dict[str, Any]:
    """Min/max of the op inputs of one (student) block run on ``x``."""
    handles: list = []
    rec = _hook_layer(layer, handles)
    try:
        _run_block(layer, x)
    finally:
        for h in handles:
            h.remove()
    return _finish_layer(rec)


def _union(a: Any, b: Any) -> Any:
    """Widen min/max records in ``a`` to cover ``b`` (same layout); other values are kept from ``a``."""
    if a is None:
        return b
    if isinstance(a, dict) and "min" in a and "max" in a and isinstance(b, dict):
        return {"min": min(a["min"], b["min"]), "max": max(a["max"], b["max"])}
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: (_union(v, b[k]) if k in b and b[k] is not None else v) for k, v in a.items()} | {
            k: v for k, v in b.items() if k not in a}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and a and isinstance(a[0], dict):
        return [_union(x, y) for x, y in zip(a, b, strict=True)]
    return a


def _fit_student_denominators(cfg: FHECircuitConfig, profile: dict[str, Any], margin: float) -> None:
    """Refit each attention head's 1/Z polynomial on the student's own polynomial denominators."""
    for key, layer in profile["layers"].items():
        attn = cfg.layers[key].attn if key in cfg.layers else None
        if attn is None or attn.mode != "bounded_poly_exp":
            continue
        for h, head in enumerate(layer["attn_heads"]):
            if head.get("z_student") is None:
                continue
            lo = max(head["z_student"]["min"] / (1.0 + margin), 1e-3)
            hi = max(head["z_student"]["max"] * (1.0 + margin), 2 * lo)
            attn.inv_sum_min[h], attn.inv_sum_max[h] = lo, hi
            attn.inv_cheb_coeffs[h] = fit_chebyshev_1d(_np_inv, lo, hi, attn.inv_deg)


def _drop_nonfinite(tree: Any) -> Any:
    """``tree`` with every non-finite min/max record replaced by None (which ``_union`` skips)."""
    if isinstance(tree, dict):
        if "min" in tree and "max" in tree:
            return tree if math.isfinite(tree["min"]) and math.isfinite(tree["max"]) else None
        return {k: _drop_nonfinite(v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_drop_nonfinite(v) for v in tree]
    return tree


def _find_nonfinite(tree: Any, path: str = "") -> str | None:
    """The path of the first non-finite min/max record, or None (time_step_limit may legitimately hold inf)."""
    if isinstance(tree, dict):
        if "min" in tree and "max" in tree:
            return None if math.isfinite(tree["min"]) and math.isfinite(tree["max"]) else path
        return next((p for k, v in tree.items() if (p := _find_nonfinite(v, f"{path}/{k}"))), None)
    if isinstance(tree, list):
        return next((p for i, v in enumerate(tree) if (p := _find_nonfinite(v, f"{path}[{i}]"))), None)
    return None


def _chained(context: torch.Tensor, last: torch.Tensor | None) -> torch.Tensor:
    """A stack layer's input: the stock hidden states of the earlier tokens (the context its carried state comes
    from) and, as the last token, the previous student layer's output."""
    return context if last is None else torch.cat([context[:, :-1], last], dim=1)


def calibrate_per_layer(
    stock: nn.Module, input_ids: torch.Tensor, model_id: str, revision: str | None, *, layers: list[int],
    layer_inputs: dict[int, torch.Tensor], chain: bool, preset: str, margin: float, max_passes: int = 8,
) -> tuple[FHECircuitConfig, dict[str, int]]:
    """Domains that hold every op's input of each requested layer on that layer's real input.

    Starts from the stock model's per-op ranges on the prompt. For each layer in order it installs the circuit on a
    copy, runs the student's block on its input (``layer_inputs[i]``, the stock hidden state; with ``chain`` its last
    token is the previous student block's output, see ``_chained``) and sets that layer's ranges to the stock ranges
    widened by the student's op inputs, until a pass reproduces them. Returns the config and, per layer, the passes
    it took (negative: not settled after ``max_passes``)."""
    profile = profile_prompt(stock, input_ids, model_id, revision)
    passes: dict[str, int] = {}
    last = None
    for i in layers:
        x = _chained(layer_inputs[i], last)
        key = str(i)
        base = profile["layers"][key]
        for n in range(1, max_passes + 1):
            cfg = build_calibrated_config(profile, preset, coverage="0", margin=margin)
            _fit_student_denominators(cfg, profile, margin)
            student = copy.deepcopy(stock)
            install_fhe_circuit(student, cfg)
            student.eval()
            block = get_nemotron_backbone(student)[0].layers[i]
            seen = profile_layer(block, x)
            # The next ranges are the stock ranges widened by this pass's inputs alone: an op fed from far outside an
            # earlier op's domain sees garbage (or overflows), which must not stay in its range once that domain
            # widens. Settled when a pass reproduces its own ranges.
            bad = _find_nonfinite(seen)
            widened = _union(base, _drop_nonfinite(seen))
            if widened == profile["layers"][key]:
                if bad:
                    raise ValueError(f"layer {i}: the student's op input {bad} is not finite on this prompt and no "
                                     f"range widens (pass {n})")
                passes[key] = n
                break
            profile["layers"][key] = widened
            del student
        else:
            passes[key] = -max_passes
            cfg = build_calibrated_config(profile, preset, coverage="0", margin=margin)
            _fit_student_denominators(cfg, profile, margin)
            student = copy.deepcopy(stock)
            install_fhe_circuit(student, cfg)
            student.eval()
            block = get_nemotron_backbone(student)[0].layers[i]
        if chain:
            last = _run_block(block, x)[:, -1:]
            if not bool(torch.isfinite(last).all()):
                raise ValueError(f"layer {i}: the student's output for the chained token is not finite (passes "
                                 f"{passes[key]}, input max |x| {float(x[0, -1].abs().max()):.4g}, ranges "
                                 f"{json.dumps(profile['layers'][key])[:2000]})")
        del student
    return cfg, passes


def capture_layer_inputs(model: nn.Module, input_ids: torch.Tensor, layers: list[int]) -> dict[int, torch.Tensor]:
    """Run the stock model and return the hidden state entering each requested layer."""
    backbone, _ = get_nemotron_backbone(model)
    captured: dict[int, torch.Tensor] = {}
    last = max(layers)

    def hook(idx: int):
        def fn(_module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            captured[idx] = hidden.detach().to(torch.float32).clone()
            if idx == last:
                raise _StopForward

        return fn

    handles = [backbone.layers[i].register_forward_pre_hook(hook(i), with_kwargs=True) for i in layers]
    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
    except _StopForward:
        pass
    finally:
        for h in handles:
            h.remove()
    return captured


def _f64(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float64).cpu().numpy()


def _values(t: torch.Tensor) -> Any:
    return t.detach().to(torch.float64).cpu().tolist()


def _norm_cfg(norm: PolyRMSNorm) -> dict[str, Any]:
    """The inverse RMS the circuit evaluates: the Chebyshev series in ``v``, then ``newton_steps`` Newton steps
    ``y <- y (3 - v y^2) / 2`` (WS2's soft norm is degree 15 and one step)."""
    return {
        "deg": norm.deg,
        "newton_steps": norm.newton_steps,
        "v_min": _values(norm.v_min_buf),
        "v_max": _values(norm.v_max_buf),
        "eps": norm.variance_epsilon,
        "cheb_coeffs": _values(norm.cheb_coeffs),
    }


_EXACT_FAMILY_ACTS = {
    "mlp": lambda mixer: [("relu2", mixer.act_fn)] if isinstance(mixer, FHEMLP) else [],
    "mamba_silu": lambda mixer: (
        [("conv_silu", mixer.conv_silu), ("gate_silu", mixer.gate_silu)] if isinstance(mixer, FHEMamba2Mixer) else []),
}


EXACT_OP_DEGREES = (15, 31, 63, 127)


def _fit_tracking(act: nn.Module, bound: float, rel_tol: float, max_deg: int) -> tuple[int, list[float], float]:
    """The lowest degree in ``EXACT_OP_DEGREES`` (up to ``max_deg``) whose Chebyshev fit of ``act``'s exact function on
    ``[-bound, bound]`` stays within ``rel_tol`` x max |f| on a dense grid; else ``max_deg``. Returns the degree, the
    coefficients and the fit's sup error relative to max |f|."""
    grid = np.linspace(-bound, bound, 20001)
    exact = act._np_exact(grid)
    scale = float(np.abs(exact).max())
    for deg in [d for d in EXACT_OP_DEGREES if d < max_deg] + [max_deg]:
        coeffs = fit_chebyshev_1d(act._np_exact, -bound, bound, deg)
        err = float(np.abs(np.polynomial.chebyshev.chebval(grid / bound, coeffs) - exact).max()) / scale
        if err <= rel_tol:
            break
    return deg, coeffs, err


def _refit_exact_acts(layer: nn.Module, x: torch.Tensor, families: list[str], margin: float, max_deg: int,
                      rel_tol: float = 1e-3) -> dict[str, Any]:
    """Polynomials for the activations the source circuit holds exact (P1 keeps ReLU^2 and the Mamba SiLUs in
    plaintext; an encrypted block must evaluate them) on ``[-b, b]``, ``b`` the largest |input| at an encrypted
    position of this block's fixture run, widened by ``margin``, at the lowest degree that tracks the exact op (see
    ``_fit_tracking``). The circuit was trained on the exact ops and its norm domains were calibrated on them: SiLU's
    poles at +-i pi make a Chebyshev fit on +-18 converge only ~1.19x per degree, and a degree-15 SiLU there sends
    P1c's layer-0 gated group norm 13x past its domain. No activation's input depends on its own output within a
    block, so one run sets the domains; a second run checks they hold."""
    acts = [pair for fam in families for pair in _EXACT_FAMILY_ACTS.get(fam, lambda _m: [])(layer.mixer)]
    if not acts:
        return {}

    def max_inputs() -> dict[str, float]:
        seen = {name: 0.0 for name, _ in acts}

        def hook(name: str, act: nn.Module):
            def fn(_m, args):
                v = args[0].detach().float()
                plain = act._plain_rows(v)
                seen[name] = max(seen[name], float((v if plain is None else v.masked_fill(plain, 0.0)).abs().max()))
            return fn

        handles = [act.register_forward_pre_hook(hook(name, act)) for name, act in acts]
        try:
            _run_block(layer, x)
        finally:
            for h in handles:
                h.remove()
        return seen

    seen = max_inputs()
    fitted = {}
    for name, act in acts:
        if isinstance(act.cheb_coeffs, nn.Parameter):
            raise ValueError(f"{name}: learnable coefficients cannot be refit for the encrypted circuit")
        bound = (1.0 + margin) * seen[name]
        deg, coeffs, err = _fit_tracking(act, bound, rel_tol, max_deg)
        act.bound, act.deg = bound, deg
        act._register_fp32_buffer("cheb_coeffs", coeffs)
        fitted[name] = {"deg": deg, "bound": bound, "max_abs_input": seen[name], "fit_sup_error_rel": err}
    check = max_inputs()
    if any(check[name] > act.bound for name, act in acts):
        raise ValueError(f"refit activation domains do not hold on a second run: {check} vs {fitted}")
    return fitted


def _act_cfg(act: nn.Module) -> dict[str, Any]:
    return {"deg": act.deg, "bound": act.bound, "cheb_coeffs": _values(act.cheb_coeffs)}


def _telemetry(modules: list[nn.Module]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for root in modules:
        for name, mod in root.named_modules():
            if isinstance(mod, FHEPolyModule):
                _, tel = mod.pop_aux_and_telemetry()
                if tel:
                    out[f"{type(root).__name__}.{name}" if name else type(root).__name__] = tel
    return out


def _set_collect(modules: list[nn.Module], enabled: bool) -> None:
    for m in modules:
        m.set_collect_aux(enabled)
        if enabled:
            m.reset_aux()


Export = tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], torch.Tensor]


def _export_mlp(layer: nn.Module, x: torch.Tensor) -> Export:
    """Last-token MLP fixture; also returns the student's output over the whole sequence."""
    norm, mixer = layer.norm, layer.mixer
    assert isinstance(mixer, FHEMLP)
    token = x[0, -1]
    _set_collect([norm, mixer], True)
    last = x.shape[1] - 1
    with torch.no_grad():
        out = token + mixer(_norm_at(layer, token[None, None], last))[0, 0]
        prefix = x[:, :-1] + mixer(_norm_at(layer, x[:, :-1], 0))
    bounds = {"input": float(token.abs().max())}
    tel = _telemetry([norm, mixer])
    _set_collect([norm, mixer], False)
    meta = {
        "block_type": "mlp",
        "hidden_size": mixer.hidden_size,
        "intermediate_size": mixer.intermediate_size,
        "norm": _norm_cfg(norm),
        "relu2": _act_cfg(mixer.act_fn),
        "refresh_bounds": bounds,
    }
    tensors = {
        "input": _f64(token),
        "norm_weight": _f64(norm.weight),
        "up_proj": _f64(mixer.up_proj.weight),
        "down_proj": _f64(mixer.down_proj.weight),
        "expected_output": _f64(out),
    }
    if mixer.up_proj.bias is not None:
        tensors["up_bias"] = _f64(mixer.up_proj.bias)
    if mixer.down_proj.bias is not None:
        tensors["down_bias"] = _f64(mixer.down_proj.bias)
    following = torch.cat([prefix, out[None, None]], dim=1)
    return meta, tensors, {"token_index": int(x.shape[1] - 1), "pytorch_domain_telemetry": tel}, following


def _export_mamba(layer: nn.Module, x: torch.Tensor, layer_idx: int) -> Export:
    """Single-step Mamba fixture after a prefill of all but the last token; also returns the
    student's output over the whole sequence (prefill outputs, then the step output)."""
    norm, mixer = layer.norm, layer.mixer
    assert isinstance(mixer, FHEMamba2Mixer)
    gnorm = mixer.norm
    if gnorm.norm_before_gate or gnorm.group_size != mixer.intermediate_size // mixer.n_groups:
        raise ValueError("ckks_verify packs the gated group norm as norm(y * silu(z)) over n_groups groups")
    if mixer.in_proj.bias is not None or mixer.out_proj.bias is not None or mixer.conv1d.bias is None:
        raise ValueError("ckks_verify supports bias-free in/out projections and a biased conv1d")
    if mixer.in_proj.out_features != 2 * mixer.intermediate_size + 2 * mixer.n_groups * mixer.ssm_state_size + mixer.num_heads:
        raise ValueError("in_proj carries extra d_mlp rows that ckks_verify does not model")
    if x.shape[1] < 2:
        raise ValueError("the Mamba fixture needs a prompt of at least two tokens (prefix + step)")

    cache = _StepCache(layer_idx, mixer)
    with torch.no_grad():
        prefix = x[:, :-1] + _mamba_steps(mixer, _norm_at(layer, x[:, :-1], 0), cache)
    conv_before = cache.conv_states[layer_idx].clone()
    ssm_before = cache.ssm_states[layer_idx].clone()

    token = x[0, -1]
    inner, gs = mixer.intermediate_size, mixer.n_groups * mixer.ssm_state_size
    probe = _MaxAbs({
        "conv": (mixer.conv_silu, lambda o: {"x_act": o[..., :inner], "b_act": o[..., inner:inner + gs],
                                             "c_act": o[..., inner + gs:]}),
        "z_gate": (mixer.gate_silu, lambda o: {"": o}),
        "decay": (mixer.decay, lambda o: {"dt": o[0], "dA": o[1]}),
    })
    gated: list[torch.Tensor] = []

    def gate_hook_fn(_m, args):
        g = (args[0].float() * gnorm._apply_gate(args[1])).abs()
        gated.append(g.reshape(-1, mixer.n_groups, gnorm.group_size).amax(dim=(0, 2)))

    gate_hook = gnorm.register_forward_pre_hook(gate_hook_fn)
    _set_collect([norm, mixer], True)
    with torch.no_grad():
        normed = _norm_at(layer, token[None, None], x.shape[1] - 1)
        _mark_prefix(mixer, x.shape[1] - 1, 1)
        out = token + mixer(normed, cache=cache)[0, 0]
    gate_hook.remove()
    gated_groups = torch.stack(gated).amax(0)
    ssm_after = cache.ssm_states[layer_idx]
    bounds = {"input": float(token.abs().max()), "gated": float(gated_groups.max()),
              "gated_groups": gated_groups.tolist(),
              "ssm_state": float(torch.maximum(ssm_before.abs().max(), ssm_after.abs().max())), **probe.close()}
    tel = _telemetry([norm, mixer])
    _set_collect([norm, mixer], False)

    decay = mixer.decay
    if decay.mode == "poly_selective":
        decay_cfg = {
            "mode": decay.mode,
            "deg": decay.deg,
            "u_min": _values(decay.u_min),
            "u_max": _values(decay.u_max),
            "dt_cheb_coeffs": _values(decay.dt_cheb_coeffs),
            "dA_cheb_coeffs": _values(decay.dA_cheb_coeffs),
        }
    else:
        if not decay._has_static_buffers:
            raise ValueError("static decay without frozen static_dt/static_dA buffers depends on training mode")
        decay_cfg = {"mode": decay.mode, "deg": 0, "static_dt": _values(decay.static_dt), "static_dA": _values(decay.static_dA)}
    meta = {
        "block_type": "mamba",
        "hidden_size": mixer.hidden_size,
        "mamba_num_heads": mixer.num_heads,
        "mamba_head_dim": mixer.head_dim,
        "n_groups": mixer.n_groups,
        "ssm_state_size": mixer.ssm_state_size,
        "conv_kernel": mixer.conv_kernel_size,
        "norm": _norm_cfg(norm),
        "conv_silu": _act_cfg(mixer.conv_silu),
        "gate_silu": _act_cfg(mixer.gate_silu),
        "mamba_decay": decay_cfg,
        "group_norm": _norm_cfg(gnorm),
        "refresh_bounds": bounds,
    }
    tensors = {
        "input": _f64(token),
        "norm_weight": _f64(norm.weight),
        "in_proj": _f64(mixer.in_proj.weight),
        "conv_weight": _f64(mixer.conv1d.weight.squeeze(1)),
        "conv_bias": _f64(mixer.conv1d.bias),
        "dt_bias": _f64(mixer.dt_bias),
        "D": _f64(mixer.D),
        "group_norm_weight": _f64(gnorm.weight),
        "out_proj": _f64(mixer.out_proj.weight),
        # Row k is the k-th oldest of the K-1 previous conv inputs (the cache after its roll).
        "conv_state": _f64(conv_before[0, :, 1:].transpose(0, 1)),
        "ssm_state": _f64(ssm_before[0]),
        "expected_output": _f64(out),
        "expected_ssm_state": _f64(cache.ssm_states[layer_idx][0]),
    }
    following = torch.cat([prefix, out[None, None]], dim=1)
    prov = {"prefix_tokens": int(x.shape[1] - 1), "token_index": int(x.shape[1] - 1), "pytorch_domain_telemetry": tel}
    return meta, tensors, prov, following


def _fit_decode_row(mixer: FHEAttention, normed: torch.Tensor, margin: float) -> dict[str, Any]:
    """Calibrate the attention circuit on the decode row (the last token's query against every key): each head's
    shift is that row's largest logit, the exp domain ``[-B, 0]`` widens to hold its smallest, and each head's 1/Z
    polynomial is fitted on ``[Z / (1 + margin), Z (1 + margin)]``. Returns what it set."""
    if mixer.mode != "bounded_poly_exp" or isinstance(mixer.exp_cheb_coeffs, nn.Parameter):
        raise ValueError("the decode-row fit supports bounded_poly_exp attention with frozen coefficients")
    t = normed.shape[1]
    q = mixer.q_proj(normed[:, -1:]).view(1, 1, mixer.num_heads, mixer.head_dim).transpose(1, 2).float()
    k = mixer.k_proj(normed).view(1, t, mixer.num_key_value_heads, mixer.head_dim).transpose(1, 2).float()
    s = (q @ _repeat_kv(k, mixer.num_key_value_groups).transpose(-1, -2))[0, :, 0] * mixer.scaling
    m = s.amax(-1)
    big_b = max(float(mixer.logit_range_B), float((m - s.amin(-1)).max()) * (1.0 + margin))
    exp_coeffs = fit_attention_exp_chebyshev(mixer.mode, big_b, mixer.exp_deg)
    z = eval_chebyshev_torch(s - m[:, None], -big_b, 0.0, exp_coeffs, cast_back=False).sum(-1)
    if bool((z <= 0).any()):
        raise ValueError("a head's polynomial softmax denominator is not positive on the decode row")
    lo, hi = z / (1.0 + margin), z * (1.0 + margin)
    inv = [fit_chebyshev_1d(_np_inv, float(a), float(b), mixer.inv_deg) for a, b in zip(lo, hi, strict=True)]
    mixer.logit_range_B = big_b
    for name, value in (("shift_m", m), ("exp_cheb_coeffs", exp_coeffs), ("inv_sum_min", lo), ("inv_sum_max", hi),
                        ("inv_cheb_coeffs", inv)):
        mixer._register_fp32_buffer(name, value)
    return {"logit_range_B": big_b, "denominator_min": float(z.min()), "denominator_max": float(z.max())}


def _export_attention(layer: nn.Module, x: torch.Tensor, seq_len: int, decode: bool, margin: float) -> Export:
    """Prefill fixture over the first seq_len tokens, or a decode fixture: the last prompt token against the keys and
    values of all the earlier ones (carried as an encrypted cache). Returns the student outputs of the tokens covered
    as the following hidden state."""
    norm, mixer = layer.norm, layer.mixer
    assert isinstance(mixer, FHEAttention)
    for proj in (mixer.q_proj, mixer.k_proj, mixer.v_proj, mixer.o_proj):
        if proj.bias is not None:
            raise ValueError("ckks_verify supports bias-free attention projections")
    tokens = x[0] if decode else x[0, :seq_len]
    probe = _MaxAbs({
        "q": (mixer.q_proj, lambda o: {"": o * mixer.scaling}),
        "k": (mixer.k_proj, lambda o: {"": o}),
        "v": (mixer.v_proj, lambda o: {"": o}),
    })
    # Staged sq_poly attention (P3) is evaluated with the circuit's own coefficients; bounded_poly_exp refits on the row.
    refit_row = decode and mixer.mode != "sq_poly"
    decode_fit = None
    if refit_row:
        with torch.no_grad():
            decode_fit = _fit_decode_row(mixer, _norm_at(layer, tokens[None], 0), margin)
    _set_collect([norm, mixer], True)
    with torch.no_grad():
        normed = _norm_at(layer, tokens[None], 0)
        _mark_prefix(mixer, 0, tokens.shape[0])
        out = tokens + mixer(normed)[0][0]
        k_all, v_all = mixer.k_proj(normed)[0], mixer.v_proj(normed)[0]
    encrypted = tokens[-1:] if decode else tokens
    bounds = {"input": float(encrypted.abs().max()), **probe.close()}
    tel = _telemetry([norm, mixer])
    _set_collect([norm, mixer], False)
    meta = {
        "block_type": "attention",
        "hidden_size": mixer.hidden_size,
        "num_attention_heads": mixer.num_heads,
        "num_key_value_heads": mixer.num_key_value_heads,
        "head_dim": mixer.head_dim,
        "seq_len": int(tokens.shape[0]),
        "decode": decode,
        "attention_scaling": mixer.scaling,
        "norm": _norm_cfg(norm),
        "attn": _attn_cfg(mixer),
        "refresh_bounds": bounds,
    }
    tensors = {
        "input": _f64(encrypted),
        "norm_weight": _f64(norm.weight),
        "q_proj": _f64(mixer.q_proj.weight),
        "k_proj": _f64(mixer.k_proj.weight),
        "v_proj": _f64(mixer.v_proj.weight),
        "o_proj": _f64(mixer.o_proj.weight),
        "expected_output": _f64(out[-1:] if decode else out),
    }
    if decode:
        tensors |= {"k_cache": _f64(k_all[:-1]), "v_cache": _f64(v_all[:-1])}
    last = int(tokens.shape[0]) - 1
    prov = {"token_index": last if decode else [0, last], "pytorch_domain_telemetry": tel}
    if decode_fit is not None:
        prov["decode_row_fit"] = decode_fit | {
            "note": "attention shift, exp domain and 1/Z refit on the decode row; the telemetry above covers every "
                    "prompt row, of which only the last is exported"}
    elif decode:
        prov["decode_row_fit"] = None
    return meta, tensors, prov, out[None]


def _attn_cfg(mixer: FHEAttention) -> dict[str, Any]:
    """The attention circuit's coefficients: bounded_poly_exp's exp and 1/Z series, or staged sq_poly's kernel g, count
    scale and per-stage 1/z series (poly_ops.FHEAttention._staged)."""
    if mixer.mode != "sq_poly":
        return {
            "mode": mixer.mode,
            "shift_m": _values(mixer.shift_m),
            "logit_range_B": mixer.logit_range_B,
            "exp_deg": mixer.exp_deg,
            "exp_cheb_coeffs": _values(mixer.exp_cheb_coeffs),
            "inv_deg": mixer.inv_deg,
            "inv_sum_min": _values(mixer.inv_sum_min),
            "inv_sum_max": _values(mixer.inv_sum_max),
            "inv_cheb_coeffs": _values(mixer.inv_cheb_coeffs),
        }
    if mixer.norm_mode != "staged" or mixer.shift_mode != "first_key" or mixer.kernel != "exp":
        raise ValueError("ws5_gpu_verify evaluates sq_poly attention with staged norm, first-key shift and exp kernel")
    return {
        "mode": mixer.mode,
        "kernel": mixer.kernel,
        "norm_mode": mixer.norm_mode,
        "shift_mode": mixer.shift_mode,
        "squarings": mixer.squarings,
        "inv_newton": mixer.inv_newton,
        "exp_deg": mixer.exp_deg,
        "inv_deg": mixer.inv_deg,
        "shift_m": _values(mixer.shift_m),
        "z_intercept": _values(mixer.z_intercept),
        "z_slope": _values(mixer.z_slope),
        "g_lo": _values(mixer.g_lo),
        "g_hi": _values(mixer.g_hi),
        "g_coeffs": _values(mixer.g_coeffs),
        "stage_lo": _values(mixer.stage_lo),
        "stage_hi": _values(mixer.stage_hi),
        "stage_coeffs": _values(mixer.stage_coeffs),
    }


def _narrowest(data: np.ndarray) -> tuple[np.ndarray, str]:
    """``data`` (float64) in the narrowest of bf16, f32 and f64 that holds every value exactly: bf16 as the upper half of
    the float32 bits, little-endian."""
    f32 = data.astype(np.float32)
    if not np.array_equal(f32.astype(np.float64), data):
        return data, "f64"
    bits = f32.view(np.uint32)
    if np.any(bits & 0xFFFF):
        return f32.astype("<f4"), "f32"
    return (bits >> 16).astype("<u2"), "bf16"


def write_fixture(out_dir: Path, name: str, meta: dict[str, Any], tensors: dict[str, np.ndarray],
                  compact: frozenset[str] = frozenset()) -> Path:
    """Write ``<name>.json`` and ``<name>.bin``; the tensors named in ``compact`` take their narrowest exact dtype. Every
    tensor starts 8-byte aligned."""
    bin_path = out_dir / f"{name}.bin"
    index: dict[str, dict[str, Any]] = {}
    offset = 0
    with bin_path.open("wb") as fh:
        for key, arr in tensors.items():
            data = np.ascontiguousarray(arr, dtype="<f8")
            if not np.all(np.isfinite(data)):
                raise ValueError(f"fixture {name}: tensor {key} has non-finite values")
            data, dtype = _narrowest(data) if key in compact else (data, "f64")
            fh.write(b"\0" * (-offset % 8))
            offset += -offset % 8
            fh.write(data.tobytes())
            index[key] = {"shape": list(arr.shape), "offset_bytes": offset, "length": int(data.size),
                          **({"dtype": dtype} if dtype != "f64" else {})}
            offset += data.nbytes
    manifest = {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "block_name": name,
        **meta,
        "weights_file": bin_path.name,
        "weights_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
        "tensors": index,
    }
    json_path = out_dir / f"{name}.json"
    json_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return json_path


def export_blocks(
    *,
    out_dir: Path,
    layers: list[int],
    model_id: str = DEFAULT_BASE_MODEL,
    revision: str | None = DEFAULT_BASE_REVISION,
    fhe_config: Path | None = None,
    preset: str = "medium",
    prompt: str = DEFAULT_PROMPT,
    attn_seq_len: int = 8,
    attn_decode: bool = False,
    tiny: bool = False,
    stack: bool = False,
    calibration_margin: float = 0.1,
    exact_op_deg: int = 127,
    compact_weights: bool = False,
    student_context: bool = False,
    prompt_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Export one fixture per layer; returns per-fixture provenance records.

    Each layer's input is the stock model's hidden state entering it. With ``stack`` the layers
    must be 0..k-1 and the last token's input is the polynomial student's own output of the
    previous layer (the embedding for layer 0), so the encrypted token chains exactly; the
    earlier tokens, whose recurrence builds the carried Mamba state, stay the stock hidden states
    (the untrained student's own recurrence diverges over a long context), or with ``student_context`` (and
    ``fhe_config``) the hidden states of that circuit's own student, its exact ops in plaintext, as eval_fhe runs it:
    the encrypted token then continues the context the trained student built. Attention joins a stack as a decode row
    (``attn_decode``): the chained token against the key/value cache of the earlier tokens. With ``fhe_config`` the
    circuit's plaintext prefix is kept: its positions take the exact ops in the reference, as in judged evaluation. A
    stack through the model's last layer also writes the head fixture (``_write_head``). ``compact_weights`` stores
    the weight matrices in the narrowest dtype that holds them exactly. ``prompt_tokens`` keeps the prompt's first that
    many tokens (a batch of users' fixtures share one context length).
    """
    from transformers import AutoTokenizer  # noqa: PLC0415

    if stack and layers != list(range(len(layers))):
        raise ValueError(f"a stack starts at layer 0 and runs consecutive layers, got {layers}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_stock_model(model_id, revision, tiny)
    if tiny:
        input_ids = torch.randint(3, TINY_CONFIG["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(2))
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        if prompt_tokens is not None:
            if input_ids.shape[1] < prompt_tokens:
                raise ValueError(f"the prompt has {input_ids.shape[1]} tokens, fewer than prompt_tokens={prompt_tokens}")
            input_ids = input_ids[:, :prompt_tokens]
    if student_context and (fhe_config is None or not stack):
        raise ValueError("student_context chains a stack on a calibrated circuit's student (fhe_config)")
    hidden = capture_layer_inputs(model, input_ids, layers)
    with_head = stack and layers[-1] == len(get_nemotron_backbone(model)[0].layers) - 1
    references: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        if with_head:
            references["stock"] = model(input_ids=input_ids, use_cache=False).logits[0, -1].float()
        if fhe_config is not None and (with_head or student_context):
            # The circuit's student as evaluated (eval_fhe): its own exact ops, every token through the model.
            student = copy.deepcopy(model)
            install_fhe_circuit(student, FHECircuitConfig.load(fhe_config))
            student.eval()
            if student_context:
                hidden = capture_layer_inputs(student, input_ids, layers)
            if with_head:
                references["circuit_student"] = student(input_ids=input_ids, use_cache=False).logits[0, -1].float()
            del student
    context = "the circuit's student's own hidden states" if student_context else "the stock model's hidden states"

    exact_families: list[str] = []
    if fhe_config is not None:
        cfg = FHECircuitConfig.load(fhe_config)
        exact_families = sorted(cfg.exact_ops)
        attn_modes = sorted({cfg.layers[str(i)].attn.mode for i in layers if cfg.layers[str(i)].block_type == "attention"})
        if not attn_decode and any(cfg.layers[str(i)].block_type == "attention" for i in layers):
            raise ValueError("with a calibrated circuit, attention is exported as a decode row (--attn-decode): its "
                             "polynomial is fit there, and prefill rows would encrypt the plaintext prefix")
        # Every op of an encrypted block is polynomial; the ones the source circuit held exact are fit per layer below.
        cfg.exact_ops = []
        coeff_source = {
            "kind": "calibrated circuit",
            "path": str(fhe_config),
            "sha256": hashlib.sha256(fhe_config.read_bytes()).hexdigest(),
            "weights": model_id,
            "plaintext_prefix_tokens": cfg.plaintext_prefix_tokens,
            "source_exact_ops": exact_families,
            "note": "norms, group norms and Mamba decays as calibrated in the source circuit. The op families it holds "
                    f"exact (plaintext) are made polynomial here on each layer's fixture input max |input| x "
                    f"{1 + calibration_margin}, at the lowest degree in {EXACT_OP_DEGREES} (at most {exact_op_deg}) "
                    "within 1e-3 of the exact op's range (exact_op_refit per block; null: none). "
                    + ("Decode attention (bounded_poly_exp) refits its shift, exp domain and 1/Z on the decode row"
                       if "bounded_poly_exp" in attn_modes else
                       "Attention (staged sq_poly) evaluates the circuit's own coefficients, no refit (decode_row_fit "
                       "null)" if attn_modes else "No attention layer"),
            "attention_modes": attn_modes,
        }
    else:
        # Schema-default (and stock-trajectory) domains overflow the untrained student on real hidden states.
        cfg, passes = calibrate_per_layer(model, input_ids, model_id, revision, layers=layers, layer_inputs=hidden,
                                          chain=stack, preset=preset, margin=calibration_margin)
        coeff_source = {
            "kind": "WS5 in-sample fit on the fixture prompt (not WS2's calibration)",
            "method": f"calibrate_ckks.build_calibrated_config(coverage='0' (min/max), margin={calibration_margin}) on the "
                      "model's per-op input min/max over the prompt, then per requested layer widened to the student "
                      "block's own op inputs on that layer's fixture input until a pass widens nothing; attention 1/Z "
                      "refit on the student's polynomial denominators",
            "passes_per_layer": passes,
            "preset": preset,
        }
    if cfg.poly_alpha != 1.0:
        raise ValueError(f"the encrypted circuit is the alpha=1 polynomial student; config has poly_alpha={cfg.poly_alpha}")
    install_fhe_circuit(model, cfg)
    model.eval()
    backbone, _ = get_nemotron_backbone(model)

    records = []
    last = None
    for idx in layers:
        layer = backbone.layers[idx]
        bt = cfg.layers[str(idx)].block_type
        x = _chained(hidden[idx], last)
        refit = _refit_exact_acts(layer, x, exact_families, calibration_margin, exact_op_deg)
        if bt == "mlp":
            meta, tensors, prov, following = _export_mlp(layer, x)
        elif bt == "mamba":
            meta, tensors, prov, following = _export_mamba(layer, x, idx)
        else:
            if stack and not attn_decode:
                raise ValueError(f"layer {idx} is attention; a stack takes it as a decode row (attn_decode)")
            meta, tensors, prov, following = _export_attention(layer, x, attn_seq_len, attn_decode, calibration_margin)
        if stack:
            last = following[:, -1:]
        name = f"{'stack_' if stack else ''}layer{idx:02d}_{bt}"
        meta = {"layer_index": idx, "preset": cfg.preset, **meta}
        path = write_fixture(out_dir, name, meta, tensors, WEIGHT_TENSORS if compact_weights else frozenset())
        if stack:
            source = ("token embedding" if idx == 0 else f"polynomial student output of layer {idx - 1}") + (
                f"; the carried state's earlier tokens are {context}")
        else:
            source = "tiny random NemotronH hidden state" if tiny else "stock model hidden state entering the layer"
        records.append({
            "block_name": name,
            "fixture": str(path),
            "layer_index": idx,
            "block_type": bt,
            "input_source": source,
            "prompt_tokens": int(input_ids.shape[1]),
            **({} if tiny else {"prompt": prompt}),
            "input_max_abs": float(x[0, -1].abs().max()),
            "reference_output_max_abs": float(np.abs(tensors["expected_output"]).max()),
            "coefficients": coeff_source,
            "exact_op_refit": refit or None,
            **prov,
        })
    if with_head:
        _write_head(out_dir, model, input_ids, last, references, compact_weights, model_id, revision)
    return records


def _top(logits: torch.Tensor, tokenizer: Any, k: int = 10) -> dict[str, Any]:
    values, ids = logits.topk(k)
    return {"ids": ids.tolist(), "logits": values.tolist(), "tokens": [tokenizer.decode([i]) for i in ids.tolist()]}


def _write_head(out_dir: Path, model: nn.Module, input_ids: torch.Tensor, hidden: torch.Tensor,
                references: dict[str, torch.Tensor], compact_weights: bool, model_id: str, revision: str | None) -> Path:
    """``head.json``: the student's final norm (polynomial under the circuit) and lm_head, the chained student's last
    hidden state ``hidden`` and its next-token logits, and the top tokens of every reference: ``chain`` (the stack's
    PyTorch reference, which the decrypted last layer is compared with), ``circuit_student`` (the circuit's own student,
    every token through the model, its exact ops in plaintext) and ``stock`` (the unmodified model)."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    backbone, norm_attr = get_nemotron_backbone(model)
    norm = getattr(backbone, norm_attr)
    if not isinstance(norm, PolyRMSNorm):
        raise ValueError("the head fixture expects the circuit's polynomial final norm")
    token = int(input_ids.shape[1]) - 1
    _mark_prefix(norm, token, 1)
    with torch.no_grad():
        logits = model.get_output_embeddings()(norm(hidden))[0, 0].float()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    meta = {
        "block_type": "head",
        "hidden_size": int(hidden.shape[-1]),
        "vocab_size": int(logits.shape[0]),
        "token_index": token,
        "norm": _norm_cfg(norm),
        "references": {"chain": _top(logits, tokenizer), **{k: _top(v, tokenizer) for k, v in references.items()}},
    }
    tensors = {
        "norm_weight": _f64(norm.weight),
        "lm_head": _f64(model.get_output_embeddings().weight),
        "hidden": _f64(hidden[0, 0]),
        "logits": _f64(logits),
    }
    return write_fixture(out_dir, "head", meta, tensors, WEIGHT_TENSORS if compact_weights else frozenset())


def _parse_layers(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layers", type=_parse_layers, default=[0, 1, 12])
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--fhe-config", type=Path, default=None, help="calibrated FHECircuitConfig JSON; default fits schema defaults")
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--attn-seq-len", type=int, default=8)
    parser.add_argument("--attn-decode", action="store_true", help="attention: last prompt token against a key/value cache")
    parser.add_argument("--tiny", action="store_true", help="random tiny NemotronH instead of the real checkpoint")
    parser.add_argument("--stack", action="store_true", help="chain layers 0..k-1 on the student's own hidden states")
    parser.add_argument("--compact-weights", action="store_true", help="weights in their narrowest exact dtype")
    parser.add_argument("--student-context", action="store_true",
                        help="stack: the earlier tokens' hidden states from the --fhe-config circuit's own student")
    args = parser.parse_args()
    records = export_blocks(
        out_dir=args.out_dir,
        layers=args.layers,
        model_id=args.model,
        revision=args.revision,
        fhe_config=args.fhe_config,
        preset=args.preset,
        prompt=args.prompt,
        attn_seq_len=args.attn_seq_len,
        attn_decode=args.attn_decode,
        tiny=args.tiny,
        stack=args.stack,
        compact_weights=args.compact_weights,
        student_context=args.student_context,
    )
    print(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
