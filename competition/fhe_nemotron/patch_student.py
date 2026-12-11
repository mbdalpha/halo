"""Student-only instance patcher for FHE-adapted ``NemotronHForCausalLM``.

CRITICAL INVARIANTS:
1. NEVER monkey-patch model classes globally — ONLY replace submodule instances on
   ``student_model`` so a frozen ``teacher_model`` of the same class in the same process
   stays 100% untouched.
2. Preserve exact stock ``NemotronHForCausalLM`` ``state_dict()`` keys (no wrapper key
   prefixes, non-persistent fp32 polynomial buffers, plus clean ``unwrap_fhe_circuit()``).
3. Auto-detect both native ``transformers 5.x`` (``model.model.layers`` / ``norm_f``)
   and HF ``auto_map`` (``model.backbone.layers`` / ``norm_f``) layouts cleanly.
"""

from __future__ import annotations

import weakref
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from competition.fhe_nemotron.poly_ops import (
    FHEAttention,
    FHEMamba2Mixer,
    FHEMLP,
    FHEPolyModule,
    GroupPolyRMSNorm,
    PlaintextPrefix,
    PolyMamba2Decay,
    PolyReLU2,
    PolyRMSNorm,
    PolySiLU,
    _torch_dt,
)
from competition.fhe_nemotron.schema import (
    NORM_SITES,
    OP_FAMILIES,
    FHECircuitConfig,
    LayerPolyConfig,
    _infer_block_type,
)

_ACTIVE_CONTROLLERS: weakref.WeakKeyDictionary[nn.Module, FHECircuitController] = weakref.WeakKeyDictionary()

# Extra parameter leaf names that ONLY exist when learnable_poly_coeffs=True.
_LEARNABLE_POLY_PARAM_SUFFIXES = (
    ".cheb_coeffs",
    ".dt_cheb_coeffs",
    ".dA_cheb_coeffs",
    ".exp_cheb_coeffs",
    ".inv_cheb_coeffs",
)


def get_nemotron_backbone(model: nn.Module) -> tuple[nn.Module, str]:
    """Locate the Nemotron-H backbone holding ``.layers`` and its final norm attribute name.

    Supports:
    - HF ``auto_map`` ``NemotronHForCausalLM`` (``model.backbone``)
    - Native ``transformers 5.x`` ``NemotronHForCausalLM`` (``model.model``)
    - Bare ``NemotronHModel`` (``model``)
    - PEFT-wrapped or composite VLM wrappers (``model.base_model.model``, ``model.language_model``)
    """
    candidates: list[nn.Module] = []
    for root in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(model, "language_model", None),
    ):
        if root is None:
            continue
        for attr in ("backbone", "model"):
            sub = getattr(root, attr, None)
            if isinstance(sub, nn.Module):
                candidates.append(sub)
        if isinstance(root, nn.Module):
            candidates.append(root)

    seen: set[int] = set()
    for cand in candidates:
        if id(cand) in seen:
            continue
        seen.add(id(cand))
        layers = getattr(cand, "layers", None)
        if isinstance(layers, (nn.ModuleList, list)) and len(layers) > 0:
            if hasattr(cand, "norm_f") and isinstance(cand.norm_f, nn.Module):
                return cand, "norm_f"
            if hasattr(cand, "norm") and isinstance(cand.norm, nn.Module):
                return cand, "norm"
    raise ValueError(
        f"Could not locate Nemotron-H backbone with `.layers` and `.norm_f`/`.norm` on {type(model).__name__}"
    )


def op_family(module: nn.Module) -> str | None:
    """The ``OP_FAMILIES`` entry ``module`` evaluates, or ``None`` for a wrapper that only holds others."""
    if isinstance(module, PolyReLU2):
        return "mlp"
    if isinstance(module, PolySiLU):
        return "mamba_silu"
    if isinstance(module, PolyRMSNorm):
        return "mamba_norm" if module.group_size is not None else "norm"
    if isinstance(module, FHEAttention):
        return "attn"
    if isinstance(module, PolyMamba2Decay):
        return "mamba_decay"
    return None


def _sync_wrapper_weights_back(wrapper: nn.Module, original: nn.Module) -> None:
    """Losslessly ensure ``original`` points to ``wrapper``'s live weights/submodules before unwrapping."""
    if isinstance(wrapper, PolyRMSNorm):
        original.weight = wrapper.weight
    elif isinstance(wrapper, FHEMLP):
        original.up_proj = wrapper.up_proj
        original.down_proj = wrapper.down_proj
    elif isinstance(wrapper, FHEAttention):
        original.q_proj = wrapper.q_proj
        original.k_proj = wrapper.k_proj
        original.v_proj = wrapper.v_proj
        original.o_proj = wrapper.o_proj
    elif isinstance(wrapper, FHEMamba2Mixer):
        original.in_proj = wrapper.in_proj
        original.conv1d = wrapper.conv1d
        original.A_log = wrapper.A_log
        original.dt_bias = wrapper.dt_bias
        original.D = wrapper.D
        original.out_proj = wrapper.out_proj
        if hasattr(original, "norm") and hasattr(wrapper, "norm"):
            original.norm.weight = wrapper.norm.weight


class FHECircuitController:
    """Lifecycle, homotopy, aux-loss, telemetry, and clean export controller for a patched student."""

    def __init__(
        self,
        model: nn.Module,
        config: FHECircuitConfig,
        *,
        patched_entries: list[tuple[nn.Module, str, nn.Module, FHEPolyModule]],
        layer_wrappers: dict[str, dict[str, FHEPolyModule]],
        final_norm_wrapper: PolyRMSNorm,
        stock_state_keys: set[str],
    ) -> None:
        self.model = model
        self.config = config
        self._patched_entries = patched_entries  # (parent, attr, original_module, wrapper_module)
        self._layer_wrappers = layer_wrappers
        self._final_norm_wrapper = final_norm_wrapper
        self._stock_state_keys = stock_state_keys
        self._unwrapped = False
        self._exact_ops: frozenset[str] = frozenset()
        self.prefix_hook: torch.utils.hooks.RemovableHandle | None = None

        # Collect every unique FHEPolyModule instance (including nested conv_silu, gate_poly, decay, norm, act_fn).
        self._all_poly_modules: list[FHEPolyModule] = []
        seen: set[int] = set()
        for _, _, _, wrapper in self._patched_entries:
            for mod in wrapper.modules():
                if isinstance(mod, FHEPolyModule) and id(mod) not in seen:
                    seen.add(id(mod))
                    self._all_poly_modules.append(mod)

    @property
    def alpha(self) -> float:
        return float(self.config.poly_alpha)

    @property
    def poly_modules(self) -> list[FHEPolyModule]:
        return list(self._all_poly_modules)

    @property
    def is_active(self) -> bool:
        return not self._unwrapped

    def norm_sites(self) -> dict[str, list[PolyRMSNorm]]:
        """Every norm by its ``NORM_SITES`` entry: each block's pre-norm under its block type, the Mamba-2 gated group
        norms under ``group`` and the final norm under ``final``."""
        sites: dict[str, list[PolyRMSNorm]] = {site: [] for site in NORM_SITES}
        sites["final"].append(self._final_norm_wrapper)
        for key, wrappers in self._layer_wrappers.items():
            sites[self.config.layers[key].block_type].append(wrappers["norm"])
            if isinstance(wrappers["mixer"], FHEMamba2Mixer):
                sites["group"].append(wrappers["mixer"].norm)
        return sites

    def set_alpha(self, alpha: float, *, exact_ops: Collection[str] | None = None) -> None:
        """Blend every op at ``alpha``, except the families in ``exact_ops`` (see ``OP_FAMILIES``), held exact;
        ``None`` takes the circuit's own ``exact_ops``."""
        exact_ops = self.config.exact_ops if exact_ops is None else exact_ops
        val = float(alpha)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        unknown = set(exact_ops) - set(OP_FAMILIES)
        if unknown:
            raise ValueError(f"unknown op families {sorted(unknown)}; expected a subset of {OP_FAMILIES}")
        self.config.poly_alpha = val
        self._exact_ops = frozenset(exact_ops)
        for mod in self._all_poly_modules:
            mod.alpha = 0.0 if op_family(mod) in exact_ops else val

    def set_collect_aux(self, enabled: bool) -> None:
        """Toggle aux-loss collection on every op the circuit evaluates; families held exact record none."""
        flag = bool(enabled)
        for mod in self._all_poly_modules:
            mod.collect_aux = flag and op_family(mod) not in self._exact_ops

    def set_train_safety_clamp(self, enabled: bool) -> None:
        flag = bool(enabled)
        for mod in self._all_poly_modules:
            mod.train_safety_clamp = flag

    def reset_aux(self) -> None:
        for mod in self._all_poly_modules:
            mod._aux_losses.clear()
            mod._telemetry.clear()

    def _infer_device(self, device: torch.device | str | None = None) -> torch.device:
        if device is not None:
            return torch.device(device)
        for param in self.model.parameters():
            if not param.is_meta:
                return param.device
        return torch.device("cpu")

    def out_of_range_by_family(self) -> dict[str, float]:
        """Mean out-of-range fraction per op family over the modules the last forward recorded, and the largest
        activation input |x| per family (``absmax_<family>``); read it before ``collect_and_reset_aux`` clears the
        records."""
        per_family: dict[str, list[float]] = {}
        absmax: dict[str, float] = {}
        for mod in self._all_poly_modules:
            family = op_family(mod)
            if family is not None and "out_of_range_frac" in mod._telemetry:
                per_family.setdefault(family, []).append(float(mod._telemetry["out_of_range_frac"]))
            if family is not None and "abs_max" in mod._telemetry:
                absmax[family] = max(absmax.get(family, 0.0), float(mod._telemetry["abs_max"]))
        return {**{f"oor_{family}": float(np.mean(vals)) for family, vals in per_family.items()},
                **{f"absmax_{family}": v for family, v in absmax.items()}}

    def collect_and_reset_aux(
        self,
        *,
        device: torch.device | str | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Aggregate differentiable aux losses and detached telemetry across all patched modules.

        Returns ``(aux_losses, telemetry)`` where:
        - ``aux_losses`` has keys ``"var_loss"``, ``"range_loss"``, ``"stab_loss"``, ``"rms_loss"`` (differentiable
          scalar tensors averaged over participating modules).
        - ``telemetry`` has keys ``"out_of_range_norm_frac"``, ``"out_of_range_act_frac"``,
          ``"median_var_ratio"``, ``"p99_var_ratio"`` (detached Python floats matching Section 4.2).
        """
        var_terms: list[torch.Tensor] = []
        range_terms: list[torch.Tensor] = []
        stab_terms: list[torch.Tensor] = []
        rms_terms: list[torch.Tensor] = []
        h_tel: dict[str, list[float]] = {"h_p01": [], "h_p99": [], "h_max": []}

        norm_oor_vals: list[float] = []
        act_oor_vals: list[float] = []
        var_ratios: list[float] = []

        for mod in self._all_poly_modules:
            losses, tel = mod.pop_aux_and_telemetry()
            if "var_loss" in losses:
                var_terms.append(losses["var_loss"])
            if "range_loss" in losses:
                range_terms.append(losses["range_loss"])
            if "stab_loss" in losses:
                stab_terms.append(losses["stab_loss"])
            if "rms_loss" in losses:
                rms_terms.append(losses["rms_loss"])
            for key, vals in h_tel.items():
                if key in tel:
                    vals.append(float(tel[key]))

            if "out_of_range_norm_frac" in tel:
                norm_oor_vals.append(float(tel["out_of_range_norm_frac"]))
            if "out_of_range_act_frac" in tel:
                act_oor_vals.append(float(tel["out_of_range_act_frac"]))
            if "var_ratio" in tel:
                var_ratios.append(float(tel["var_ratio"]))

        ref_device = (
            var_terms[0].device
            if var_terms
            else (
                range_terms[0].device
                if range_terms
                else (stab_terms[0].device if stab_terms else self._infer_device(device))
            )
        )
        zero = torch.zeros((), device=ref_device, dtype=torch.float32)

        aux_losses = {
            "var_loss": torch.stack(var_terms).mean() if var_terms else zero,
            "range_loss": torch.stack(range_terms).mean() if range_terms else zero,
            "stab_loss": torch.stack(stab_terms).mean() if stab_terms else zero,
            "rms_loss": torch.stack(rms_terms).mean() if rms_terms else zero,
        }

        if var_ratios:
            vr_arr = np.asarray(var_ratios, dtype=np.float64)
            median_vr = float(np.median(vr_arr))
            p99_vr = float(np.percentile(vr_arr, 99))
        else:
            median_vr = 1.0
            p99_vr = 1.0

        telemetry = {
            "out_of_range_norm_frac": float(np.mean(norm_oor_vals)) if norm_oor_vals else 0.0,
            "out_of_range_act_frac": float(np.mean(act_oor_vals)) if act_oor_vals else 0.0,
            "median_var_ratio": median_vr,
            "p99_var_ratio": p99_vr,
        }
        if h_tel["h_max"]:
            # The anchored norms' normalized amplitudes: the lowest 1st and highest 99th percentile and max over sites.
            telemetry |= {"h_p01": min(h_tel["h_p01"]), "h_p99": max(h_tel["h_p99"]), "h_max": max(h_tel["h_max"])}
        return aux_losses, telemetry

    def sync_config_from_modules(self) -> FHECircuitConfig:
        """Sync live polynomial coefficients (and static decay params if trained) into ``self.config``."""
        self.config.final_norm.cheb_coeffs = [
            float(c) for c in self._final_norm_wrapper.cheb_coeffs.detach().float().cpu().tolist()
        ]
        for key, wrappers in self._layer_wrappers.items():
            lcfg: LayerPolyConfig = self.config.layers[key]
            norm_w = wrappers["norm"]
            assert isinstance(norm_w, PolyRMSNorm)
            lcfg.norm.cheb_coeffs = [float(c) for c in norm_w.cheb_coeffs.detach().float().cpu().tolist()]

            mixer_w = wrappers["mixer"]
            if isinstance(mixer_w, FHEMLP) and lcfg.relu2 is not None:
                lcfg.relu2.cheb_coeffs = [float(c) for c in mixer_w.act_fn.cheb_coeffs.detach().float().cpu().tolist()]
            elif isinstance(mixer_w, FHEMamba2Mixer):
                if lcfg.conv_silu is not None:
                    lcfg.conv_silu.cheb_coeffs = [
                        float(c) for c in mixer_w.conv_silu.cheb_coeffs.detach().float().cpu().tolist()
                    ]
                if lcfg.gate_silu is not None:
                    lcfg.gate_silu.cheb_coeffs = [
                        float(c) for c in mixer_w.gate_silu.cheb_coeffs.detach().float().cpu().tolist()
                    ]
                if lcfg.group_norm is not None:
                    lcfg.group_norm.cheb_coeffs = [
                        [float(c) for c in row] for row in mixer_w.norm.cheb_coeffs.detach().float().cpu().tolist()
                    ]
                if lcfg.mamba_decay is not None:
                    if mixer_w.decay.mode == "poly_selective":
                        lcfg.mamba_decay.dt_cheb_coeffs = [
                            [float(c) for c in row]
                            for row in mixer_w.decay.dt_cheb_coeffs.detach().float().cpu().tolist()
                        ]
                        lcfg.mamba_decay.dA_cheb_coeffs = [
                            [float(c) for c in row]
                            for row in mixer_w.decay.dA_cheb_coeffs.detach().float().cpu().tolist()
                        ]
                    elif mixer_w.decay.mode == "static":
                        dt_s = _torch_dt(mixer_w.dt_bias.detach().float(), mixer_w.time_step_limit)
                        a_val = -torch.exp(mixer_w.A_log.detach().float())
                        dA_s = torch.exp(a_val * dt_s)
                        lcfg.mamba_decay.static_dt = [float(v) for v in dt_s.cpu().tolist()]
                        lcfg.mamba_decay.static_dA = [float(v) for v in dA_s.cpu().tolist()]
            elif isinstance(mixer_w, FHEAttention) and lcfg.attn is not None:
                lcfg.attn.exp_cheb_coeffs = [
                    float(c) for c in mixer_w.exp_cheb_coeffs.detach().float().cpu().tolist()
                ]
                lcfg.attn.inv_cheb_coeffs = [
                    [float(c) for c in row] for row in mixer_w.inv_cheb_coeffs.detach().float().cpu().tolist()
                ]

        self.config.refresh_summary()
        return self.config

    def export_clean_state_dict(self, model: nn.Module | None = None) -> dict[str, torch.Tensor]:
        """Return a ``state_dict`` containing ONLY stock ``NemotronHForCausalLM`` tensor keys."""
        target = self.model if model is None else model
        raw_sd = target.state_dict()
        clean_sd = {
            k: v
            for k, v in raw_sd.items()
            if not k.endswith(_LEARNABLE_POLY_PARAM_SUFFIXES)
        }
        if self._stock_state_keys and set(clean_sd.keys()) != self._stock_state_keys:
            extra = sorted(set(clean_sd.keys()) - self._stock_state_keys)
            missing = sorted(self._stock_state_keys - set(clean_sd.keys()))
            if extra or missing:
                raise RuntimeError(
                    f"Clean state_dict key mismatch vs stock model! extra={extra[:5]}, missing={missing[:5]}"
                )
        return clean_sd

    def save_fhe_config(self, output_dir: str | Path, filename: str = "fhe_circuit_config.json") -> Path:
        self.sync_config_from_modules()
        return self.config.save(Path(output_dir) / filename)

    def save_pretrained(
        self,
        output_dir: str | Path,
        *,
        fhe_config_filename: str = "fhe_circuit_config.json",
        **save_kwargs: Any,
    ) -> Path:
        """Save clean stock-key model checkpoint + ``fhe_circuit_config.json`` into ``output_dir``."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_sd = self.export_clean_state_dict()
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(out_dir, state_dict=clean_sd, **save_kwargs)
        else:
            torch.save(clean_sd, out_dir / "pytorch_model.bin")
        self.save_fhe_config(out_dir, filename=fhe_config_filename)
        return out_dir

    def unwrap_fhe_circuit(self, model: nn.Module | None = None) -> nn.Module:
        """Restore original stock ``NemotronH`` submodules in-place with trained weights preserved."""
        target = self.model if model is None else model
        if target is not self.model:
            raise ValueError("Passed model does not match the model managed by this FHECircuitController")
        if self._unwrapped:
            return target
        for parent, attr, orig_mod, wrapper in reversed(self._patched_entries):
            _sync_wrapper_weights_back(wrapper, orig_mod)
            setattr(parent, attr, orig_mod)
        if self.prefix_hook is not None:
            self.prefix_hook.remove()
            self.prefix_hook = None
        self._unwrapped = True
        _ACTIVE_CONTROLLERS.pop(self.model, None)
        return target


def install_fhe_circuit(
    student_model: nn.Module,
    fhe_cfg: FHECircuitConfig,
    *,
    learnable_poly_coeffs: bool | None = None,
    gamma_span: float | None = None,
    train_safety_clamp: bool = True,
) -> FHECircuitController:
    """Install FHE polynomial operators on ``student_model`` submodule instances ONLY.

    NEVER modifies any model class globally; any ``teacher_model`` of the same class in the
    same process remains 100% untouched.
    """
    if student_model in _ACTIVE_CONTROLLERS and _ACTIVE_CONTROLLERS[student_model].is_active:
        raise RuntimeError(
            "student_model already has an active FHE circuit installed; call unwrap_fhe_circuit() first."
        )

    fhe_cfg.validate()
    learnable = fhe_cfg.learnable_poly_coeffs if learnable_poly_coeffs is None else bool(learnable_poly_coeffs)
    g_span = fhe_cfg.gamma_span if gamma_span is None else float(gamma_span)
    alpha = float(fhe_cfg.poly_alpha)

    stock_state_keys = set(student_model.state_dict().keys())
    backbone, final_norm_attr = get_nemotron_backbone(student_model)
    layers = backbone.layers

    if len(fhe_cfg.layers) != len(layers):
        raise ValueError(
            f"FHECircuitConfig has {len(fhe_cfg.layers)} layers, but student_model has {len(layers)} layers"
        )

    patched_entries: list[tuple[nn.Module, str, nn.Module, FHEPolyModule]] = []
    layer_wrappers: dict[str, dict[str, FHEPolyModule]] = {}

    for idx, layer in enumerate(layers):
        key = str(idx)
        if key not in fhe_cfg.layers:
            raise ValueError(f"FHECircuitConfig missing layer {key!r}")
        lcfg = fhe_cfg.layers[key]
        actual_bt = _infer_block_type(layer)
        if actual_bt != lcfg.block_type:
            raise ValueError(
                f"Layer {idx} block_type mismatch: model has {actual_bt!r}, config has {lcfg.block_type!r}"
            )

        # 1. Replace block pre-norm instance
        orig_norm = layer.norm
        poly_norm = PolyRMSNorm(
            orig_norm=orig_norm,
            deg=lcfg.norm.deg,
            v_min=lcfg.norm.v_min,
            v_max=lcfg.norm.v_max,
            cheb_coeffs=lcfg.norm.cheb_coeffs,
            group_size=None,
            gate_poly=None,
            learnable=learnable,
            alpha=alpha,
            gamma_span=g_span,
            train_safety_clamp=train_safety_clamp,
            newton_steps=lcfg.norm.newton_steps,
        )
        layer.norm = poly_norm
        patched_entries.append((layer, "norm", orig_norm, poly_norm))

        # 2. Replace block mixer instance
        orig_mixer = layer.mixer
        if actual_bt == "mamba":
            poly_mixer: FHEPolyModule = FHEMamba2Mixer(
                orig_mixer=orig_mixer,
                layer_cfg=lcfg,
                learnable=learnable,
                alpha=alpha,
                gamma_span=g_span,
                train_safety_clamp=train_safety_clamp,
            )
        elif actual_bt == "mlp":
            poly_mixer = FHEMLP(
                orig_mlp=orig_mixer,
                layer_cfg=lcfg,
                learnable=learnable,
                alpha=alpha,
                train_safety_clamp=train_safety_clamp,
            )
        elif actual_bt == "attention":
            poly_mixer = FHEAttention(
                orig_attn=orig_mixer,
                layer_cfg=lcfg,
                learnable=learnable,
                alpha=alpha,
                train_safety_clamp=train_safety_clamp,
            )
        else:
            raise ValueError(f"Unsupported block_type {actual_bt!r} at layer {idx}")

        layer.mixer = poly_mixer
        patched_entries.append((layer, "mixer", orig_mixer, poly_mixer))
        layer_wrappers[key] = {"norm": poly_norm, "mixer": poly_mixer}

    # 3. Replace backbone final norm instance
    orig_final_norm = getattr(backbone, final_norm_attr)
    poly_final_norm = PolyRMSNorm(
        orig_norm=orig_final_norm,
        deg=fhe_cfg.final_norm.deg,
        v_min=fhe_cfg.final_norm.v_min,
        v_max=fhe_cfg.final_norm.v_max,
        cheb_coeffs=fhe_cfg.final_norm.cheb_coeffs,
        group_size=None,
        gate_poly=None,
        learnable=learnable,
        alpha=alpha,
        gamma_span=g_span,
        train_safety_clamp=train_safety_clamp,
        newton_steps=fhe_cfg.final_norm.newton_steps,
    )
    setattr(backbone, final_norm_attr, poly_final_norm)
    patched_entries.append((backbone, final_norm_attr, orig_final_norm, poly_final_norm))

    controller = FHECircuitController(
        model=student_model,
        config=fhe_cfg,
        patched_entries=patched_entries,
        layer_wrappers=layer_wrappers,
        final_norm_wrapper=poly_final_norm,
        stock_state_keys=stock_state_keys,
    )
    if fhe_cfg.plaintext_prefix_tokens > 0:
        prefix = PlaintextPrefix(fhe_cfg.plaintext_prefix_tokens)
        for mod in controller.poly_modules:
            mod.prefix = prefix
        controller.prefix_hook = backbone.register_forward_pre_hook(_prefix_mask_hook(prefix), with_kwargs=True)
    controller.set_alpha(alpha)
    _ACTIVE_CONTROLLERS[student_model] = controller
    return controller


def _prefix_mask_hook(prefix: PlaintextPrefix):
    """Before each backbone forward, mark the first ``prefix.length`` real tokens of every row (after any left
    padding, counting tokens a cache already holds) as the plaintext prefix, and padding with them: it is never
    encrypted, so no polynomial was fitted to it, and a polynomial blowing up there reaches the real positions through
    the zeros that mask it (0 * inf in the scan and in attention)."""

    def hook(_module: nn.Module, args: tuple, kwargs: dict) -> None:
        ref = kwargs.get("input_ids", args[0] if args else None)
        if ref is None:
            ref = kwargs["inputs_embeds"]
        bsz, seq = ref.shape[:2]
        mask = kwargs.get("attention_mask")
        if isinstance(mask, torch.Tensor) and mask.ndim == 2:
            real = mask[:, -seq:].bool()
            prefix.mask = (mask.long().cumsum(-1)[:, -seq:] <= prefix.length) | ~real
            return
        cache = kwargs.get("cache")
        past = cache.get_seq_length() if cache is not None else 0
        positions = torch.arange(past, past + seq, device=ref.device)
        prefix.mask = (positions < prefix.length).expand(bsz, seq)

    return hook


def get_fhe_controller(model: nn.Module) -> FHECircuitController | None:
    """Return the active ``FHECircuitController`` for ``model``, or ``None`` if not patched."""
    ctrl = _ACTIVE_CONTROLLERS.get(model)
    return ctrl if (ctrl is not None and ctrl.is_active) else None


def unwrap_fhe_circuit(model_or_controller: nn.Module | FHECircuitController) -> nn.Module:
    """Unwrap an FHE-patched student model back to stock ``NemotronH`` submodule instances."""
    if isinstance(model_or_controller, FHECircuitController):
        return model_or_controller.unwrap_fhe_circuit()
    ctrl = get_fhe_controller(model_or_controller)
    if ctrl is None:
        return model_or_controller
    return ctrl.unwrap_fhe_circuit()
