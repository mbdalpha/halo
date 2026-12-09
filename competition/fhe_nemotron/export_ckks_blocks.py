"""Export polynomial-student blocks as fixtures for the CKKS verifier in ``ckks_verify/``.

Each fixture is ``<name>.json`` (dimensions, polynomial coefficients read from the installed
student modules, tensor index) plus ``<name>.bin`` (little-endian float64 tensors): the block's
weights, a real input (the stock model's hidden state entering that layer on a fixed prompt),
the carried Mamba states, and the PyTorch polynomial student's output for that input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.fhe_nemotron.patch_student import get_nemotron_backbone, install_fhe_circuit
from competition.fhe_nemotron.poly_ops import FHEAttention, FHEMamba2Mixer, FHEMLP, FHEPolyModule, PolyRMSNorm
from competition.fhe_nemotron.schema import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    FHECircuitConfig,
    build_default_fhe_config,
)

FIXTURE_SCHEMA_VERSION = 2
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
    return {
        "deg": norm.deg,
        "v_min": _values(norm.v_min_buf),
        "v_max": _values(norm.v_max_buf),
        "eps": norm.variance_epsilon,
        "cheb_coeffs": _values(norm.cheb_coeffs),
    }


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


def _export_mlp(layer: nn.Module, x: torch.Tensor) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    norm, mixer = layer.norm, layer.mixer
    assert isinstance(mixer, FHEMLP)
    token = x[0, -1]
    _set_collect([norm, mixer], True)
    with torch.no_grad():
        out = token + mixer(norm(token[None, None]))[0, 0]
    tel = _telemetry([norm, mixer])
    _set_collect([norm, mixer], False)
    meta = {
        "block_type": "mlp",
        "hidden_size": mixer.hidden_size,
        "intermediate_size": mixer.intermediate_size,
        "norm": _norm_cfg(norm),
        "relu2": _act_cfg(mixer.act_fn),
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
    return meta, tensors, {"token_index": int(x.shape[1] - 1), "pytorch_domain_telemetry": tel}


def _export_mamba(layer: nn.Module, x: torch.Tensor, layer_idx: int) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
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
        mixer(norm(x[:, :-1]), cache=cache)
    cache.seen = True
    conv_before = cache.conv_states[layer_idx].clone()
    ssm_before = cache.ssm_states[layer_idx].clone()

    token = x[0, -1]
    _set_collect([norm, mixer], True)
    with torch.no_grad():
        out = token + mixer(norm(token[None, None]), cache=cache)[0, 0]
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
    return meta, tensors, {"prefix_tokens": int(x.shape[1] - 1), "token_index": int(x.shape[1] - 1), "pytorch_domain_telemetry": tel}


def _export_attention(layer: nn.Module, x: torch.Tensor, seq_len: int) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    norm, mixer = layer.norm, layer.mixer
    assert isinstance(mixer, FHEAttention)
    for proj in (mixer.q_proj, mixer.k_proj, mixer.v_proj, mixer.o_proj):
        if proj.bias is not None:
            raise ValueError("ckks_verify supports bias-free attention projections")
    tokens = x[0, :seq_len]
    _set_collect([norm, mixer], True)
    with torch.no_grad():
        out = tokens + mixer(norm(tokens[None]))[0][0]
    tel = _telemetry([norm, mixer])
    _set_collect([norm, mixer], False)
    meta = {
        "block_type": "attention",
        "hidden_size": mixer.hidden_size,
        "num_attention_heads": mixer.num_heads,
        "num_key_value_heads": mixer.num_key_value_heads,
        "head_dim": mixer.head_dim,
        "seq_len": int(tokens.shape[0]),
        "attention_scaling": mixer.scaling,
        "norm": _norm_cfg(norm),
        "attn": {
            "mode": mixer.mode,
            "shift_m": _values(mixer.shift_m),
            "logit_range_B": mixer.logit_range_B,
            "exp_deg": mixer.exp_deg,
            "exp_cheb_coeffs": _values(mixer.exp_cheb_coeffs),
            "inv_deg": mixer.inv_deg,
            "inv_sum_min": _values(mixer.inv_sum_min),
            "inv_sum_max": _values(mixer.inv_sum_max),
            "inv_cheb_coeffs": _values(mixer.inv_cheb_coeffs),
        },
    }
    tensors = {
        "input": _f64(tokens),
        "norm_weight": _f64(norm.weight),
        "q_proj": _f64(mixer.q_proj.weight),
        "k_proj": _f64(mixer.k_proj.weight),
        "v_proj": _f64(mixer.v_proj.weight),
        "o_proj": _f64(mixer.o_proj.weight),
        "expected_output": _f64(out),
    }
    return meta, tensors, {"token_index": [0, int(tokens.shape[0]) - 1], "pytorch_domain_telemetry": tel}


def write_fixture(out_dir: Path, name: str, meta: dict[str, Any], tensors: dict[str, np.ndarray]) -> Path:
    bin_path = out_dir / f"{name}.bin"
    index: dict[str, dict[str, Any]] = {}
    offset = 0
    with bin_path.open("wb") as fh:
        for key, arr in tensors.items():
            data = np.ascontiguousarray(arr, dtype="<f8")
            if not np.all(np.isfinite(data)):
                raise ValueError(f"fixture {name}: tensor {key} has non-finite values")
            fh.write(data.tobytes())
            index[key] = {"shape": list(data.shape), "offset_bytes": offset, "length": int(data.size)}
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
    tiny: bool = False,
) -> list[dict[str, Any]]:
    """Export one fixture per layer; returns per-fixture provenance records."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_stock_model(model_id, revision, tiny)
    if tiny:
        input_ids = torch.randint(3, TINY_CONFIG["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(2))
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    hidden = capture_layer_inputs(model, input_ids, layers)

    if fhe_config is not None:
        cfg = FHECircuitConfig.load(fhe_config)
        coeff_source = {"kind": "calibrated", "path": str(fhe_config), "sha256": hashlib.sha256(fhe_config.read_bytes()).hexdigest()}
    else:
        cfg = build_default_fhe_config(model, preset=preset, poly_alpha=1.0)
        coeff_source = {"kind": "schema.build_default_fhe_config", "preset": preset, "ranges": "defaults"}
    if cfg.poly_alpha != 1.0:
        raise ValueError(f"the encrypted circuit is the alpha=1 polynomial student; config has poly_alpha={cfg.poly_alpha}")
    install_fhe_circuit(model, cfg)
    model.eval()
    backbone, _ = get_nemotron_backbone(model)

    records = []
    for idx in layers:
        layer = backbone.layers[idx]
        bt = cfg.layers[str(idx)].block_type
        x = hidden[idx]
        if bt == "mlp":
            meta, tensors, prov = _export_mlp(layer, x)
        elif bt == "mamba":
            meta, tensors, prov = _export_mamba(layer, x, idx)
        else:
            meta, tensors, prov = _export_attention(layer, x, attn_seq_len)
        name = f"layer{idx:02d}_{bt}"
        meta = {"layer_index": idx, "preset": cfg.preset, **meta}
        path = write_fixture(out_dir, name, meta, tensors)
        records.append({
            "block_name": name,
            "fixture": str(path),
            "layer_index": idx,
            "block_type": bt,
            "input_source": "stock model hidden state entering the layer" if not tiny else "tiny random NemotronH hidden state",
            "prompt_tokens": int(input_ids.shape[1]),
            "coefficients": coeff_source,
            **prov,
        })
    return records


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
    parser.add_argument("--tiny", action="store_true", help="random tiny NemotronH instead of the real checkpoint")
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
        tiny=args.tiny,
    )
    print(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
