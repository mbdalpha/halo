"""Unit tests for FHE polynomial core, Nemotron-H student patcher, and schema contracts.

Runnable under both ``pytest`` and ``python -m unittest`` (no external GPU or network required).
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

# Ensure repo root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.fhe_nemotron import (
    PRESETS,
    FHEAttention,
    FHECircuitConfig,
    FHEMamba2Mixer,
    FHEMLP,
    GroupPolyRMSNorm,
    MambaDecayPolyConfig,
    PolyMamba2Decay,
    PolyReLU2,
    PolyRMSNorm,
    PolySiLU,
    build_default_fhe_config,
    compute_ckks_budget,
    eval_chebyshev_torch,
    fit_chebyshev_1d,
    fit_mamba_decay_chebyshev,
    get_fhe_controller,
    install_fhe_circuit,
    unwrap_fhe_circuit,
)
from competition.fhe_nemotron.schema import OP_FAMILIES
from competition.fhe_nemotron.poly_ops import _fhe_grouped_chunk_scan, _repeat_kv


# ---------------------------------------------------------------------------
# Faithful tiny NemotronH test models (HF auto_map AND native transformers 5.x layouts)
# ---------------------------------------------------------------------------


@dataclass
class TinyNemotronHConfig:
    vocab_size: int = 256
    hidden_size: int = 128
    intermediate_size: int = 256
    hybrid_override_pattern: str = "M-*M"
    layers_block_type: tuple[str, ...] = ("mamba", "mlp", "attention", "mamba")
    mamba_num_heads: int = 8
    mamba_head_dim: int = 16
    ssm_state_size: int = 16
    n_groups: int = 2
    conv_kernel: int = 4
    chunk_size: int = 8
    time_step_min: float = 0.001
    time_step_max: float = 0.1
    time_step_limit: tuple[float, float] = (0.0, float("inf"))
    use_conv_bias: bool = True
    use_bias: bool = False
    mlp_bias: bool = False
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    attention_head_dim: int = 32
    attention_bias: bool = False
    attention_dropout: float = 0.0
    layer_norm_epsilon: float = 1e-5
    residual_in_fp32: bool = False
    _name_or_path: str = "tiny-nemotron-h-4layer"

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layers_block_type)


class _SimpleHybridCache:
    """Minimal Mamba + Attention dynamic cache compatible with both layouts."""

    def __init__(self, config: TinyNemotronHConfig, batch_size: int, dtype: torch.dtype = torch.float32) -> None:
        conv_dim = config.mamba_num_heads * config.mamba_head_dim + 2 * config.n_groups * config.ssm_state_size
        self.conv_kernel_size = config.conv_kernel
        self.conv_states: list[torch.Tensor] = [
            torch.zeros(batch_size, conv_dim, config.conv_kernel, dtype=dtype)
            for _ in range(config.num_hidden_layers)
        ]
        self.ssm_states: list[torch.Tensor] = [
            torch.zeros(batch_size, config.mamba_num_heads, config.mamba_head_dim, config.ssm_state_size, dtype=dtype)
            for _ in range(config.num_hidden_layers)
        ]
        self.key_cache: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self.value_cache: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self._seen: list[bool] = [False] * config.num_hidden_layers

    def has_previous_state(self, layer_idx: int) -> bool:
        return self._seen[layer_idx]

    def mark_seen(self, layer_idx: int) -> None:
        self._seen[layer_idx] = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class _StockNemotronHRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        v = x.square().mean(-1, keepdim=True)
        return (self.weight.to(torch.float32) * (x * torch.rsqrt(v + self.variance_epsilon))).to(dtype)


class _StockMambaRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.norm_before_gate = False

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        if gate is not None:
            x = x * F.silu(gate.to(torch.float32))
        orig_shape = x.shape
        n_groups = orig_shape[-1] // self.group_size
        xg = x.reshape(*orig_shape[:-1], n_groups, self.group_size)
        v = xg.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
        out = (xg * torch.rsqrt(v)).reshape(orig_shape)
        return (out * self.weight.to(torch.float32)).to(dtype)


class _StockNemotronHMLP(nn.Module):
    def __init__(self, config: TinyNemotronHConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class _StockNemotronHAttention(nn.Module):
    """Exact NoPE GQA attention supporting either 3-tuple (auto_map) or 2-tuple (transformers 5.x)."""

    def __init__(self, config: TinyNemotronHConfig, layer_idx: int, *, return_3tuple: bool = True) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.scaling = self.head_dim ** -0.5
        self._return_3tuple = return_3tuple

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

    def _run(self, hidden_states, attention_mask=None, kv_cache=None):
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, self.layer_idx)
        k = _repeat_kv(k, self.num_key_value_groups)
        v = _repeat_kv(v, self.num_key_value_groups)
        k_len = k.shape[-2]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scaling
        if q_len > 1:
            causal = torch.tril(torch.ones(q_len, k_len, device=hidden_states.device, dtype=torch.bool), diagonal=k_len - q_len)
            scores = scores.masked_fill(~causal.view(1, 1, q_len, k_len), float("-inf"))
        if attention_mask is not None and attention_mask.ndim == 4:
            scores = scores + attention_mask[:, :, :q_len, :k_len].float()
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v.float()).to(hidden_states.dtype)
        out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out), None, kv_cache

    def forward(self, hidden_states, attention_mask=None, past_key_value=None, cache_position=None, **kwargs):
        out, w, kv = self._run(hidden_states, attention_mask=attention_mask, kv_cache=past_key_value)
        return out, w, kv


class _StockNemotronHAttentionV5(_StockNemotronHAttention):
    """Native transformers 5.x attention signature (``cache=``, 2-tuple return)."""

    def __init__(self, config: TinyNemotronHConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx, return_3tuple=False)

    def forward(self, hidden_states, attention_mask=None, cache=None, cache_position=None, **kwargs):
        out, w, _ = self._run(hidden_states, attention_mask=attention_mask, kv_cache=cache)
        return out, w


class _StockNemotronHMamba2Mixer(nn.Module):
    def __init__(self, config: TinyNemotronHConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_heads = config.mamba_num_heads
        self.hidden_size = config.hidden_size
        self.ssm_state_size = config.ssm_state_size
        self.conv_kernel_size = config.conv_kernel
        self.intermediate_size = config.mamba_num_heads * config.mamba_head_dim
        self.layer_idx = layer_idx
        self.use_conv_bias = config.use_conv_bias
        self.layer_norm_epsilon = config.layer_norm_epsilon
        self.n_groups = config.n_groups
        self.head_dim = config.mamba_head_dim
        self.chunk_size = config.chunk_size
        self.time_step_limit = config.time_step_limit
        self.time_step_min = config.time_step_min
        self.time_step_max = config.time_step_max
        self.use_bias = config.use_bias

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=config.use_conv_bias,
            kernel_size=config.conv_kernel,
            groups=self.conv_dim,
            padding=config.conv_kernel - 1,
        )
        proj_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = nn.Linear(self.hidden_size, proj_size, bias=config.use_bias)
        self.dt_bias = nn.Parameter(torch.linspace(-3.5, -2.5, self.num_heads))
        self.A_log = nn.Parameter(torch.log(torch.linspace(0.5, 4.0, self.num_heads)))
        self.norm = _StockMambaRMSNormGated(
            self.intermediate_size,
            group_size=self.intermediate_size // self.n_groups,
            eps=self.layer_norm_epsilon,
        )
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.out_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.use_bias)

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None, **kwargs):
        bsz, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        proj = self.in_proj(hidden_states)
        gate, x_b_c, dt = proj.split([self.intermediate_size, self.conv_dim, self.num_heads], dim=-1)
        conv_out = F.silu(self.conv1d(x_b_c.transpose(1, 2))[..., :seq_len].transpose(1, 2))
        g_s = self.n_groups * self.ssm_state_size
        x_s, B_s, C_s = torch.split(conv_out, [self.intermediate_size, g_s, g_s], dim=-1)

        dt_f = F.softplus(dt.float() + self.dt_bias.float())
        dt_f = torch.clamp(dt_f, self.time_step_limit[0], self.time_step_limit[1])
        A = -torch.exp(self.A_log.float())
        log_dA = dt_f * A

        y_scan, _ = _fhe_grouped_chunk_scan(
            hidden_states=x_s.reshape(bsz, seq_len, self.num_heads, self.head_dim),
            dt=dt_f,
            log_dA=log_dA,
            B=B_s.reshape(bsz, seq_len, self.n_groups, self.ssm_state_size),
            C=C_s.reshape(bsz, seq_len, self.n_groups, self.ssm_state_size),
            chunk_size=self.chunk_size,
            D=self.D,
        )
        y = y_scan.reshape(bsz, seq_len, self.intermediate_size)
        return self.out_proj(self.norm(y.to(dtype), gate).to(dtype))


class _StockNemotronHBlock(nn.Module):
    def __init__(self, config: TinyNemotronHConfig, layer_idx: int, *, v5_style: bool = False) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.v5_style = v5_style
        raw_bt = config.layers_block_type[layer_idx]
        if v5_style:
            self.block_type = {"mamba": "linear_attention", "attention": "full_attention", "mlp": "mlp"}[raw_bt]
        else:
            self.block_type = raw_bt
        self.norm = _StockNemotronHRMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        if raw_bt == "mamba":
            self.mixer: nn.Module = _StockNemotronHMamba2Mixer(config, layer_idx)
        elif raw_bt == "mlp":
            self.mixer = _StockNemotronHMLP(config, layer_idx)
        elif raw_bt == "attention":
            self.mixer = _StockNemotronHAttentionV5(config, layer_idx) if v5_style else _StockNemotronHAttention(config, layer_idx)
        else:
            raise ValueError(raw_bt)

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None, seq_idx=None, position_ids=None):
        residual = hidden_states
        h = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        if self.block_type in ("mamba", "linear_attention"):
            if self.v5_style:
                h = self.mixer(h, cache=cache_params, attention_mask=attention_mask, cache_position=cache_position, seq_idx=seq_idx)
            else:
                h = self.mixer(h, cache_params=cache_params, cache_position=cache_position, attention_mask=attention_mask, seq_idx=seq_idx)
        elif self.block_type in ("attention", "full_attention"):
            if self.v5_style:
                h, _ = self.mixer(h, attention_mask=attention_mask, position_ids=position_ids, cache=cache_params, cache_position=cache_position)
            else:
                h, _, _ = self.mixer(h, attention_mask=attention_mask, position_ids=position_ids, past_key_value=cache_params, cache_position=cache_position)
        else:
            h = self.mixer(h)
        return residual + h


class _StockNemotronHModel(nn.Module):
    def __init__(self, config: TinyNemotronHConfig, *, v5_style: bool = False) -> None:
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_StockNemotronHBlock(config, idx, v5_style=v5_style) for idx in range(config.num_hidden_layers)])
        self.norm_f = _StockNemotronHRMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(self, input_ids, attention_mask=None, position_ids=None, cache_params=None, cache_position=None, seq_idx=None):
        h = self.embeddings(input_ids)
        for layer in self.layers:
            h = layer(h, cache_params=cache_params, cache_position=cache_position, attention_mask=attention_mask, seq_idx=seq_idx, position_ids=position_ids)
        return self.norm_f(h)


@dataclass
class _CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class _TinyNemotronHForCausalLM(nn.Module):
    """Tiny 4-layer NemotronHForCausalLM supporting both ``backbone`` (auto_map) and ``model`` (v5) layouts."""

    def __init__(self, config: TinyNemotronHConfig, *, v5_style: bool = False) -> None:
        super().__init__()
        self.config = config
        self.v5_style = v5_style
        core = _StockNemotronHModel(config, v5_style=v5_style)
        if v5_style:
            self.model = core
        else:
            self.backbone = core
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, labels=None, attention_mask=None, position_ids=None, cache_params=None, cache_position=None, seq_idx=None):
        core = self.model if self.v5_style else self.backbone
        hidden = core(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_params=cache_params,
            cache_position=cache_position,
            seq_idx=seq_idx,
        )
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return _CausalLMOutput(logits=logits, loss=loss)


def _make_tiny_pair(seed: int = 42, *, v5_style: bool = False) -> tuple[_TinyNemotronHForCausalLM, _TinyNemotronHForCausalLM]:
    torch.manual_seed(seed)
    cfg = TinyNemotronHConfig()
    teacher = _TinyNemotronHForCausalLM(cfg, v5_style=v5_style)
    student = copy.deepcopy(teacher)
    return teacher, student


def _pure_poly_reference_forward(
    stock_model: _TinyNemotronHForCausalLM,
    fhe_cfg: FHECircuitConfig,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Independent pure-polynomial forward pass (ZERO exp/log/softplus/rsqrt/silu/relu/softmax!)."""
    core = stock_model.model if stock_model.v5_style else stock_model.backbone
    h = core.embeddings(input_ids).float()

    def poly_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, lo: float, hi: float, coeffs: list[float]) -> torch.Tensor:
        v = x.square().mean(dim=-1, keepdim=True) + eps
        inv_rms = eval_chebyshev_torch(v, lo, hi, coeffs, cast_back=False)
        return x * inv_rms * weight.float()

    for idx, layer in enumerate(core.layers):
        lcfg = fhe_cfg.layers[str(idx)]
        residual = h
        hn = poly_rmsnorm(h, layer.norm.weight, layer.norm.variance_epsilon, lcfg.norm.v_min, lcfg.norm.v_max, lcfg.norm.cheb_coeffs)
        bt = lcfg.block_type

        if bt == "mlp":
            assert lcfg.relu2 is not None
            up = F.linear(hn, layer.mixer.up_proj.weight.float(), layer.mixer.up_proj.bias.float() if layer.mixer.up_proj.bias is not None else None)
            act = eval_chebyshev_torch(up, -lcfg.relu2.bound, lcfg.relu2.bound, lcfg.relu2.cheb_coeffs, cast_back=False)
            out = F.linear(act, layer.mixer.down_proj.weight.float(), layer.mixer.down_proj.bias.float() if layer.mixer.down_proj.bias is not None else None)
        elif bt == "attention":
            assert lcfg.attn is not None
            m = layer.mixer
            bsz, seq_len, _ = hn.shape
            q = F.linear(hn, m.q_proj.weight.float()).view(bsz, seq_len, m.num_heads, m.head_dim).transpose(1, 2)
            k = F.linear(hn, m.k_proj.weight.float()).view(bsz, seq_len, m.num_key_value_heads, m.head_dim).transpose(1, 2)
            v = F.linear(hn, m.v_proj.weight.float()).view(bsz, seq_len, m.num_key_value_heads, m.head_dim).transpose(1, 2)
            k = _repeat_kv(k, m.num_key_value_groups)
            v = _repeat_kv(v, m.num_key_value_groups)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (m.head_dim ** -0.5)
            shift = torch.tensor(lcfg.attn.shift_m, dtype=torch.float32).view(1, m.num_heads, 1, 1)
            w = eval_chebyshev_torch(scores - shift, -lcfg.attn.logit_range_B, 0.0, lcfg.attn.exp_cheb_coeffs, cast_back=False)
            causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.float32)).view(1, 1, seq_len, seq_len)
            w = w * causal
            z = w.sum(dim=-1, keepdim=True)
            z_lo = torch.tensor(lcfg.attn.inv_sum_min, dtype=torch.float32).view(1, m.num_heads, 1, 1)
            z_hi = torch.tensor(lcfg.attn.inv_sum_max, dtype=torch.float32).view(1, m.num_heads, 1, 1)
            inv_c = torch.tensor(lcfg.attn.inv_cheb_coeffs, dtype=torch.float32).view(1, m.num_heads, 1, 1, -1)
            inv_z = eval_chebyshev_torch(z, z_lo, z_hi, inv_c, cast_back=False)
            attn_out = torch.matmul(w * inv_z, v).transpose(1, 2).contiguous().reshape(bsz, seq_len, m.num_heads * m.head_dim)
            out = F.linear(attn_out, m.o_proj.weight.float())
        elif bt == "mamba":
            assert lcfg.conv_silu is not None and lcfg.gate_silu is not None and lcfg.mamba_decay is not None and lcfg.group_norm is not None
            m = layer.mixer
            bsz, seq_len, _ = hn.shape
            proj = F.linear(hn, m.in_proj.weight.float(), m.in_proj.bias.float() if m.in_proj.bias is not None else None)
            gate, xbc, dt_raw = proj.split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            conv_raw = F.conv1d(xbc.transpose(1, 2), m.conv1d.weight.float(), m.conv1d.bias.float() if m.conv1d.bias is not None else None, padding=m.conv_kernel_size - 1, groups=m.conv_dim)[..., :seq_len].transpose(1, 2)
            conv_act = eval_chebyshev_torch(conv_raw, -lcfg.conv_silu.bound, lcfg.conv_silu.bound, lcfg.conv_silu.cheb_coeffs, cast_back=False)
            gs = m.n_groups * m.ssm_state_size
            x_seq, B_seq, C_seq = torch.split(conv_act, [m.intermediate_size, gs, gs], dim=-1)
            u = dt_raw + m.dt_bias.float()
            u_lo = torch.tensor(lcfg.mamba_decay.u_min, dtype=torch.float32)
            u_hi = torch.tensor(lcfg.mamba_decay.u_max, dtype=torch.float32)
            dt_poly = eval_chebyshev_torch(u, u_lo, u_hi, torch.tensor(lcfg.mamba_decay.dt_cheb_coeffs, dtype=torch.float32), cast_back=False)
            dA_poly = eval_chebyshev_torch(u, u_lo, u_hi, torch.tensor(lcfg.mamba_decay.dA_cheb_coeffs, dtype=torch.float32), cast_back=False)
            # Step-by-step pure polynomial recurrence (ZERO log/exp!)
            x_h = x_seq.reshape(bsz, seq_len, m.num_heads, m.head_dim)
            B_h = B_seq.reshape(bsz, seq_len, m.n_groups, m.ssm_state_size).repeat_interleave(m.num_heads // m.n_groups, dim=2)
            C_h = C_seq.reshape(bsz, seq_len, m.n_groups, m.ssm_state_size).repeat_interleave(m.num_heads // m.n_groups, dim=2)
            state = torch.zeros(bsz, m.num_heads, m.head_dim, m.ssm_state_size, dtype=torch.float32)
            ys = []
            for t in range(seq_len):
                state = state * dA_poly[:, t, :, None, None] + (dt_poly[:, t, :, None, None] * x_h[:, t, :, :, None]) * B_h[:, t, :, None, :]
                yt = torch.einsum("bhpn,bhn->bhp", state, C_h[:, t]) + m.D.float()[None, :, None] * x_h[:, t]
                ys.append(yt)
            y = torch.stack(ys, dim=1).reshape(bsz, seq_len, m.intermediate_size)
            # GroupPolyRMSNorm (norm_before_gate=False)
            g_act = eval_chebyshev_torch(gate, -lcfg.gate_silu.bound, lcfg.gate_silu.bound, lcfg.gate_silu.cheb_coeffs, cast_back=False)
            yg = (y * g_act).reshape(bsz, seq_len, m.n_groups, m.intermediate_size // m.n_groups)
            vg = yg.square().mean(dim=-1) + m.norm.variance_epsilon
            inv_g = eval_chebyshev_torch(
                vg,
                torch.tensor(lcfg.group_norm.v_min, dtype=torch.float32),
                torch.tensor(lcfg.group_norm.v_max, dtype=torch.float32),
                torch.tensor(lcfg.group_norm.cheb_coeffs, dtype=torch.float32),
                cast_back=False,
            )
            yn = (yg * inv_g.unsqueeze(-1)).reshape(bsz, seq_len, m.intermediate_size) * m.norm.weight.float()
            out = F.linear(yn, m.out_proj.weight.float(), m.out_proj.bias.float() if m.out_proj.bias is not None else None)
        else:
            raise ValueError(bt)
        h = residual + out

    fn = fhe_cfg.final_norm
    h = poly_rmsnorm(h, core.norm_f.weight, core.norm_f.variance_epsilon, fn.v_min, fn.v_max, fn.cheb_coeffs)
    return F.linear(h, stock_model.lm_head.weight.float())


# ---------------------------------------------------------------------------
# Test Suite (all 6 mandatory tests + edge-case verification tests)
# ---------------------------------------------------------------------------


def _stock_nemotron_h(dt_bias: torch.Tensor) -> NemotronHForCausalLM:
    """A tiny transformers 5.x ``NemotronHForCausalLM`` (Mamba, MLP, attention, Mamba) whose Mamba heads all take
    ``dt_bias``, at the stock ``time_step_limit`` of (0, inf)."""
    torch.manual_seed(5)
    config = NemotronHConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        layers_block_type=["linear_attention", "mlp", "full_attention", "linear_attention"],
        mamba_num_heads=dt_bias.numel(),
        mamba_head_dim=16,
        n_groups=2,
        ssm_state_size=16,
        conv_kernel=4,
        chunk_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = NemotronHForCausalLM(config).float().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            if layer.block_type == "linear_attention":
                layer.mixer.dt_bias.copy_(dt_bias)
    return model


class TestFHEPolyOps(unittest.TestCase):
    def test_alpha0_matches_stock_mixer_for_dt_above_0_1(self) -> None:
        """At alpha=0 the student's Mamba mixer and whole model equal stock transformers for dt = softplus(u) well
        above 0.1 (the dt_bias init bound the spec mistook for a forward clamp)."""
        dt_bias = torch.linspace(0.0, 2.0, 8)  # softplus: 0.69 .. 2.13
        teacher = _stock_nemotron_h(dt_bias)
        self.assertEqual(tuple(teacher.model.layers[0].mixer.time_step_limit), (0.0, float("inf")))
        student = copy.deepcopy(teacher)
        ctrl = install_fhe_circuit(student, build_default_fhe_config(student, preset="medium", poly_alpha=0.0))
        student.eval()

        torch.manual_seed(9)
        x = torch.randint(0, 128, (2, 20))
        hidden = torch.randn(2, 20, 64)
        with torch.no_grad():
            u = teacher.model.layers[0].mixer.in_proj(hidden)[..., -8:] + dt_bias
            self.assertGreater(F.softplus(u).min().item(), 0.1)
            mixer_diff = (student.model.layers[0].mixer(hidden) - teacher.model.layers[0].mixer(hidden)).abs().max()
            logits_diff = (student(x).logits - teacher(x).logits).abs().max()
        self.assertLess(mixer_diff.item(), 1e-5)
        self.assertLess(logits_diff.item(), 1e-4)
        self.assertIs(get_fhe_controller(student), ctrl)

    def test_decay_poly_static_and_stab_follow_teacher_dt_above_0_1(self) -> None:
        """Q_h fits softplus past 0.1, static dt equals softplus(dt_bias) unclamped, and L_stab is zero where the
        polynomial equals the exact step, however large dt is."""
        dt_bias = torch.linspace(0.0, 2.0, 8)
        a_log = torch.log(torch.linspace(0.5, 4.0, 8))
        u_min, u_max = (dt_bias - 2.0).tolist(), (dt_bias + 2.0).tolist()
        dt_c, dA_c = fit_mamba_decay_chebyshev(a_log, u_min, u_max, 15)
        decay = PolyMamba2Decay(
            MambaDecayPolyConfig(mode="poly_selective", deg=15, u_min=u_min, u_max=u_max, dt_cheb_coeffs=dt_c,
                                 dA_cheb_coeffs=dA_c),
            num_heads=8,
        ).eval()
        dt_raw = torch.linspace(-2.0, 2.0, 41)[:, None].expand(41, 8)
        dt_poly, dA_poly, _ = decay(dt_raw, dt_bias, a_log)
        dt_exact = F.softplus(dt_raw + dt_bias)
        self.assertGreater(dt_exact.max().item(), 4.0)
        self.assertLess((dt_poly - dt_exact).abs().max().item(), 1e-3)
        self.assertLess((dA_poly - torch.exp(-torch.exp(a_log) * dt_exact)).abs().max().item(), 1e-3)

        decay.set_collect_aux(True)
        decay(dt_raw, dt_bias, a_log)
        self.assertLess(decay.pop_aux_losses()["stab_loss"].item(), 1e-6)

        static = PolyMamba2Decay(MambaDecayPolyConfig(mode="static", deg=0), num_heads=8)
        dt_static, _, _ = static(dt_raw, dt_bias, a_log)
        self.assertTrue(torch.allclose(dt_static[0], F.softplus(dt_bias)))

    def test_plaintext_prefix_is_exact_and_the_rest_polynomial(self) -> None:
        """With a one-token plaintext prefix the student's first position equals the stock model's at alpha=1, the
        later positions differ, and left padding moves the prefix to each row's first real token."""
        teacher = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        student = copy.deepcopy(teacher)
        cfg = build_default_fhe_config(student, preset="medium", poly_alpha=1.0)
        cfg.plaintext_prefix_tokens = 1
        ctrl = install_fhe_circuit(student, cfg)
        student.eval()
        torch.manual_seed(3)
        x = torch.randint(0, 128, (2, 12))
        with torch.no_grad():
            t_logits, s_logits = teacher(x).logits, student(x).logits
            self.assertLess((s_logits[:, 0] - t_logits[:, 0]).abs().max().item(), 1e-4)
            self.assertGreater((s_logits[:, 1:] - t_logits[:, 1:]).abs().max().item(), 1e-3)

            padded = torch.cat([torch.zeros(2, 3, dtype=torch.long), x], dim=1)
            mask = torch.cat([torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 12, dtype=torch.long)], dim=1)
            s_padded = student(padded, attention_mask=mask).logits[:, 3:]
            self.assertLess((s_padded - s_logits).abs().max().item(), 1e-3)
        ctrl.unwrap_fhe_circuit()
        self.assertEqual(len(student.model._forward_pre_hooks), 0)

    def test_exact_ops_record_no_aux_and_run_exact(self) -> None:
        """Op families held exact contribute no aux loss (their hinges would otherwise steer training) and, with every
        family exact, the student equals the stock model."""
        teacher = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        student = copy.deepcopy(teacher)
        ctrl = install_fhe_circuit(student, build_default_fhe_config(student, preset="medium"))
        student.train()
        x = torch.randint(0, 128, (2, 12))
        ctrl.set_alpha(1.0, exact_ops={"attn"})
        ctrl.set_collect_aux(True)
        student(x)
        self.assertNotIn("oor_attn", ctrl.out_of_range_by_family())
        self.assertIn("oor_mlp", ctrl.out_of_range_by_family())
        ctrl.collect_and_reset_aux()
        ctrl.set_collect_aux(False)
        student.eval()
        ctrl.set_alpha(1.0, exact_ops=set(OP_FAMILIES))
        with torch.no_grad():
            self.assertLess((student(x).logits - teacher(x).logits).abs().max().item(), 1e-4)

        # A circuit that lists exact_ops keeps them exact through install, save/load and a plain set_alpha.
        ctrl.unwrap_fhe_circuit()
        cfg = build_default_fhe_config(student, preset="medium")
        cfg.exact_ops = ["attn", "mlp"]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FHECircuitConfig.load(cfg.save(Path(tmp) / "c.json"))
        ctrl = install_fhe_circuit(student, cfg)
        ctrl.set_alpha(1.0)
        alphas = {(type(m).__name__, m.alpha) for m in ctrl.poly_modules if type(m).__name__ in ("FHEAttention", "PolyReLU2")}
        self.assertEqual(alphas, {("FHEAttention", 0.0), ("PolyReLU2", 0.0)})

    def test_training_norm_takes_exact_rsqrt_outside_domain_eval_never(self) -> None:
        """In training a variance outside the domain is normalized exactly; eval evaluates the polynomial."""
        norm = PolyRMSNorm(_StockNemotronHRMSNorm(16), deg=7, v_min=0.5, v_max=2.0)
        x = torch.full((1, 3, 16), 4.0)  # v = 16, far above v_max
        norm.train()
        self.assertTrue(torch.allclose(norm(x), torch.ones_like(x), atol=1e-3))
        norm.eval()
        self.assertGreater((norm(x) - 1.0).abs().max().item(), 1.0)

    def test_teacher_untouched_student_polynomial(self) -> None:
        """Mandatory Test 1: teacher bit-identical (0.0 diff); student alpha=0 matches teacher (<1e-4);
        student alpha=1 matches independent pure-polynomial reference (<1e-5)."""
        teacher, student = _make_tiny_pair(seed=101)
        teacher.eval()
        student.eval()

        torch.manual_seed(7)
        x = torch.randint(0, teacher.config.vocab_size, (2, 16))

        with torch.no_grad():
            teacher_before = teacher(x).logits.clone()

        fhe_cfg = build_default_fhe_config(student, preset="medium", poly_alpha=1.0)
        ctrl = install_fhe_circuit(student, fhe_cfg)
        student.eval()

        # 1. Teacher must be 100% bit-identical (zero global monkey-patching!)
        with torch.no_grad():
            teacher_after = teacher(x).logits
        self.assertEqual((teacher_before - teacher_after).abs().max().item(), 0.0)
        self.assertIsNone(get_fhe_controller(teacher))
        self.assertIs(get_fhe_controller(student), ctrl)

        # 2. Student at alpha=0.0 matches teacher to <1e-4
        ctrl.set_alpha(0.0)
        with torch.no_grad():
            student_exact = student(x).logits
        exact_diff = (student_exact - teacher_before).abs().max().item()
        self.assertLess(exact_diff, 1e-4, f"alpha=0.0 max diff {exact_diff} >= 1e-4")

        # 3. Student at alpha=1.0 matches independent pure-polynomial reference to <1e-5
        ctrl.set_alpha(1.0)
        with torch.no_grad():
            student_poly = student(x).logits
            ref_poly = _pure_poly_reference_forward(teacher, fhe_cfg, x)
        poly_diff = (student_poly - ref_poly).abs().max().item()
        self.assertLess(poly_diff, 1e-5, f"alpha=1.0 vs pure-poly ref max diff {poly_diff} >= 1e-5")

        # Sanity: alpha=1.0 is genuinely distinct from alpha=0.0
        self.assertGreater((student_poly - student_exact).abs().max().item(), 1e-6)

    def test_parallel_ssd_matches_sequential_poly_recurrence(self) -> None:
        """Mandatory Test 2: parallel log-poly SSD scan matches step-by-step pure-polynomial
        recurrence (zero log/exp/softplus!) to <1e-4 on T=32 (and non-multiple T=27)."""
        _, student = _make_tiny_pair(seed=202)
        fhe_cfg = build_default_fhe_config(student, preset="medium", poly_alpha=1.0, u_half_width=4.0)
        install_fhe_circuit(student, fhe_cfg)
        student.eval()

        mixer = student.backbone.layers[0].mixer
        assert isinstance(mixer, FHEMamba2Mixer)

        for seq_len in (32, 27):
            torch.manual_seed(300 + seq_len)
            hidden = torch.randn(2, seq_len, student.config.hidden_size) * 0.5

            # 1. Parallel chunked SSD path
            with torch.no_grad():
                parallel_out = mixer(hidden)

            # 2. Full step-by-step sequential pure-polynomial recurrence via single-step cache
            cache = _SimpleHybridCache(student.config, batch_size=2, dtype=torch.float32)
            seq_steps: list[torch.Tensor] = []

            # Prove ZERO torch.log / torch.exp / F.softplus calls occur in single-step decode!
            def _forbid(*_args, **_kwargs):
                raise AssertionError("Non-polynomial transcendental called during single-step FHE decode!")

            with (
                torch.no_grad(),
                mock.patch.object(torch, "log", side_effect=_forbid),
                mock.patch.object(torch, "exp", side_effect=_forbid),
                mock.patch.object(F, "softplus", side_effect=_forbid),
            ):
                for t in range(seq_len):
                    pos = torch.tensor([t], dtype=torch.long)
                    step_out = mixer(hidden[:, t : t + 1, :], cache_params=cache, cache_position=pos)
                    cache.mark_seen(mixer.layer_idx)
                    seq_steps.append(step_out)

            sequential_out = torch.cat(seq_steps, dim=1)
            max_diff = (parallel_out - sequential_out).abs().max().item()
            self.assertLess(
                max_diff,
                1e-4,
                f"T={seq_len}: parallel SSD vs sequential poly max_diff={max_diff} >= 1e-4",
            )

            # 3. Prefill (0..15) + single-step decode (16..T-1) also matches parallel to <1e-4
            split = 16
            cache_split = _SimpleHybridCache(student.config, batch_size=2, dtype=torch.float32)
            with torch.no_grad():
                pre_out = mixer(
                    hidden[:, :split, :],
                    cache_params=cache_split,
                    cache_position=torch.arange(split, dtype=torch.long),
                )
                cache_split.mark_seen(mixer.layer_idx)
                dec_steps = [pre_out]
                for t in range(split, seq_len):
                    dec_steps.append(
                        mixer(
                            hidden[:, t : t + 1, :],
                            cache_params=cache_split,
                            cache_position=torch.tensor([t], dtype=torch.long),
                        )
                    )
            split_out = torch.cat(dec_steps, dim=1)
            split_diff = (parallel_out - split_out).abs().max().item()
            self.assertLess(split_diff, 1e-4, f"T={seq_len}: prefill+decode max_diff={split_diff} >= 1e-4")

    def test_prefill_is_the_recurrence_when_the_decay_polynomial_leaves_0_1(self) -> None:
        """A judged poly_selective P_h can be negative, zero, above 1 or within 1e-5 of 1. Prefill (the parallel scan)
        still equals the single-step recurrence, chunk by chunk and across chunks, with no clamp."""
        _, student = _make_tiny_pair(seed=203)
        install_fhe_circuit(student, build_default_fhe_config(student, preset="medium", poly_alpha=1.0))
        student.eval()
        mixer = student.backbone.layers[0].mixer
        decay = mixer.decay
        # P_h(t) = c0 + c1 t with t = (u - dt_bias) / 3 near 0: head 0 changes sign at t = 0, head 1 sits at 0.999995
        # (inside 1e-5 of 1), head 2 crosses 1 at t = 0, head 3 is 0 (each step forgets the state), the rest stay
        # inside (0.2, 1).
        coeffs = torch.zeros_like(decay.dA_cheb_coeffs)
        coeffs[:, 0], coeffs[:, 1] = 0.6, 0.39
        coeffs[0, :2] = torch.tensor([0.0, 0.9])
        coeffs[1, :2] = torch.tensor([0.999995, 1e-7])
        coeffs[2, :2] = torch.tensor([1.0, 0.05])
        coeffs[3] = 0.0
        decay.dA_cheb_coeffs = coeffs

        torch.manual_seed(77)
        seq_len = 27  # 3 full chunks of 8 and a padded one
        hidden = torch.randn(2, seq_len, student.config.hidden_size) * 0.5
        with torch.no_grad():
            parallel_out = mixer(hidden)
            cache = _SimpleHybridCache(student.config, batch_size=2, dtype=torch.float32)
            steps, dAs = [], []
            for t in range(seq_len):
                steps.append(mixer(hidden[:, t : t + 1, :], cache_params=cache, cache_position=torch.tensor([t])))
                cache.mark_seen(mixer.layer_idx)
            projected = mixer.in_proj(hidden)[..., -mixer.num_heads :]
            dA = decay(projected, mixer.dt_bias, mixer.A_log)[1]
        self.assertTrue((dA[..., 0] < 0).any() and (dA[..., 0] > 0).any())
        self.assertTrue(((dA[..., 1] > 0.99999) & (dA[..., 1] < 1.0)).all())
        self.assertTrue((dA[..., 2] > 1.0).any())
        self.assertTrue((dA[..., 3] == 0).all())
        diff = (parallel_out - torch.cat(steps, dim=1)).abs().max().item()
        self.assertLess(diff, 1e-4, f"prefill vs recurrence max_diff={diff}")

    def test_fhe_aux_loss_grads_nonzero(self) -> None:
        """Mandatory Test 3: L_var, L_range, L_stab require grad and backprop non-zero gradients
        into in_proj, up_proj, q_proj, and norm.weight."""
        _, student = _make_tiny_pair(seed=303)
        # Tight bounds ensure every range/var/stab hinge actively triggers on random inputs as well.
        fhe_cfg = build_default_fhe_config(
            student,
            preset="medium",
            poly_alpha=1.0,
            norm_v_range=(0.4, 0.8),
            act_bound=0.5,
            u_half_width=0.5,
            attn_inv_sum_range=(0.5, 2.0),
        )
        ctrl = install_fhe_circuit(student, fhe_cfg)
        student.train()
        ctrl.set_collect_aux(True)

        torch.manual_seed(11)
        x = torch.randint(0, student.config.vocab_size, (2, 16))
        out = student(x, labels=x)
        ctrl.set_collect_aux(False)

        aux_losses, telemetry = ctrl.collect_and_reset_aux()
        L_var = aux_losses["var_loss"]
        L_range = aux_losses["range_loss"]
        L_stab = aux_losses["stab_loss"]

        self.assertTrue(L_var.requires_grad, "L_var must require_grad")
        self.assertTrue(L_range.requires_grad, "L_range must require_grad")
        self.assertTrue(L_stab.requires_grad, "L_stab must require_grad")

        self.assertIn("out_of_range_norm_frac", telemetry)
        self.assertIn("out_of_range_act_frac", telemetry)
        self.assertIn("median_var_ratio", telemetry)
        self.assertIn("p99_var_ratio", telemetry)

        loss = out.loss + 0.05 * L_var + 0.02 * L_range + 0.10 * L_stab
        loss.backward()

        mamba_in_proj = student.backbone.layers[0].mixer.in_proj.weight.grad
        mlp_up_proj = student.backbone.layers[1].mixer.up_proj.weight.grad
        attn_q_proj = student.backbone.layers[2].mixer.q_proj.weight.grad
        norm_w = student.backbone.layers[0].norm.weight.grad
        final_norm_w = student.backbone.norm_f.weight.grad

        for name, grad in (
            ("in_proj.weight", mamba_in_proj),
            ("up_proj.weight", mlp_up_proj),
            ("q_proj.weight", attn_q_proj),
            ("layer0.norm.weight", norm_w),
            ("norm_f.weight", final_norm_w),
        ):
            self.assertIsNotNone(grad, f"Missing grad on {name}")
            self.assertTrue(torch.isfinite(grad).all().item(), f"Non-finite grad on {name}")
            self.assertGreater(grad.abs().max().item(), 0.0, f"Zero grad on {name}")

        # Also verify aux losses ALONE (without CE) produce non-zero gradients into model weights!
        student.zero_grad(set_to_none=True)
        ctrl.set_collect_aux(True)
        _ = student(x)
        ctrl.set_collect_aux(False)
        aux_only, _ = ctrl.collect_and_reset_aux()
        (aux_only["var_loss"] + aux_only["range_loss"] + aux_only["stab_loss"]).backward()
        self.assertGreater(student.backbone.layers[0].mixer.in_proj.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(student.backbone.layers[1].mixer.up_proj.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(student.backbone.layers[2].mixer.q_proj.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(student.backbone.layers[0].norm.weight.grad.abs().max().item(), 0.0)

    def test_state_dict_keys_match_stock_nemotron(self) -> None:
        """Mandatory Test 4: patched student state_dict keys match stock teacher 100% identically,
        and unwrap_fhe_circuit restores original stock classes with trained weights preserved."""
        teacher, student = _make_tiny_pair(seed=404)
        fhe_cfg = build_default_fhe_config(student, preset="medium", poly_alpha=1.0, learnable_poly_coeffs=False)
        ctrl = install_fhe_circuit(student, fhe_cfg)

        teacher_keys = set(teacher.state_dict().keys())
        student_keys = set(student.state_dict().keys())
        self.assertEqual(student_keys, teacher_keys)

        # Fresh stock model loads patched student's state_dict strictly!
        reloaded = _TinyNemotronHForCausalLM(teacher.config)
        missing, unexpected = reloaded.load_state_dict(student.state_dict(), strict=True)
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, [])

        # Mutate a weight on student, unwrap, verify restored stock module keeps updated weight!
        with torch.no_grad():
            student.backbone.layers[1].mixer.up_proj.weight.add_(0.25)
            expected_up = student.backbone.layers[1].mixer.up_proj.weight.clone()

        unwrap_fhe_circuit(student)
        self.assertIsNone(get_fhe_controller(student))
        self.assertIsInstance(student.backbone.layers[0].mixer, _StockNemotronHMamba2Mixer)
        self.assertIsInstance(student.backbone.layers[1].mixer, _StockNemotronHMLP)
        self.assertIsInstance(student.backbone.layers[2].mixer, _StockNemotronHAttention)
        self.assertIsInstance(student.backbone.layers[0].norm, _StockNemotronHRMSNorm)
        self.assertIsInstance(student.backbone.norm_f, _StockNemotronHRMSNorm)
        self.assertTrue(torch.equal(student.backbone.layers[1].mixer.up_proj.weight, expected_up))

        # Also check learnable_poly_coeffs=True + export_clean_state_dict()
        fhe_cfg_learn = build_default_fhe_config(student, preset="strict", poly_alpha=1.0, learnable_poly_coeffs=True)
        ctrl_learn = install_fhe_circuit(student, fhe_cfg_learn)
        clean_sd = ctrl_learn.export_clean_state_dict()
        self.assertEqual(set(clean_sd.keys()), teacher_keys)

    def test_chebyshev_error_bounds(self) -> None:
        """Mandatory Test 5: every Chebyshev operator matches Section 3 error bounds on synthetic grids,
        and 42-layer CKKS budget ordering holds across strict < medium < relaxed."""
        grid_act = torch.linspace(-6.0, 6.0, 4001)

        # 1. PolyReLU2 on [-6, 6]: deg=3 (~1.90%), deg=7 (~0.38%)
        exact_r2 = F.relu(grid_act).square()
        for deg, max_rel_bound in ((3, 0.020), (4, 0.020), (7, 0.0045)):
            op = PolyReLU2(deg=deg, bound=6.0, cheb_coeffs=None, alpha=1.0).eval()
            approx = op(grid_act)
            rel_err = ((approx - exact_r2).abs().max() / exact_r2.abs().max()).item()
            self.assertLess(rel_err, max_rel_bound, f"PolyReLU2 deg={deg} rel_err={rel_err:.4f} >= {max_rel_bound}")

        # 2. PolySiLU on [-6, 6]: deg=4 (~2.56%), deg=6 (~0.98%)
        exact_silu = F.silu(grid_act)
        for deg, max_rel_bound in ((4, 0.027), (6, 0.0105)):
            op = PolySiLU(deg=deg, bound=6.0, cheb_coeffs=None, alpha=1.0).eval()
            approx = op(grid_act)
            rel_err = ((approx - exact_silu).abs().max() / exact_silu.abs().max()).item()
            self.assertLess(rel_err, max_rel_bound, f"PolySiLU deg={deg} rel_err={rel_err:.4f} >= {max_rel_bound}")

        # 3. PolyRMSNorm (rsqrt): deg=3 (4x <=0.9%), deg=7 (10x <=0.3%), deg=15 (25x <=0.1%)
        for ratio, deg, max_pt_rel in ((4.0, 3, 0.009), (10.0, 7, 0.003), (25.0, 15, 0.001)):
            lo, hi = 1.0 / ratio, 1.0
            v_grid = torch.linspace(lo, hi, 4001)
            coeffs = fit_chebyshev_1d(lambda v: 1.0 / np.sqrt(v), lo, hi, deg)
            approx = eval_chebyshev_torch(v_grid, lo, hi, coeffs)
            exact = torch.rsqrt(v_grid)
            pt_rel = ((approx - exact).abs() / exact).max().item()
            self.assertLess(pt_rel, max_pt_rel, f"rsqrt ratio={ratio}x deg={deg} pt_rel={pt_rel:.5f} >= {max_pt_rel}")

        # 4. Bounded poly exp on [-B, 0]: deg=4 (B=8), deg=7 (B=12), deg=15 (B=16)
        for B, deg, max_abs_bound in ((8.0, 4, 0.03), (12.0, 7, 0.004), (16.0, 15, 1e-5)):
            s_grid = torch.linspace(-B, 0.0, 4001)
            coeffs = fit_chebyshev_1d(np.exp, -B, 0.0, deg)
            approx = eval_chebyshev_torch(s_grid, -B, 0.0, coeffs)
            max_abs = (approx - torch.exp(s_grid)).abs().max().item()
            self.assertLess(max_abs, max_abs_bound, f"exp [-{B},0] deg={deg} max_abs={max_abs:.6f} >= {max_abs_bound}")

        # 5. Inv denom 1/Z on [1.0, 10.0]: deg=7 (<0.8% peak rel), deg=15 (<1e-4 peak rel)
        z_grid = torch.linspace(1.0, 10.0, 4001)
        exact_inv = 1.0 / z_grid
        for deg, max_peak_rel in ((7, 0.008), (15, 1e-4)):
            coeffs = fit_chebyshev_1d(lambda z: 1.0 / z, 1.0, 10.0, deg)
            approx = eval_chebyshev_torch(z_grid, 1.0, 10.0, coeffs)
            rel_err = ((approx - exact_inv).abs().max() / exact_inv.abs().max()).item()
            self.assertLess(rel_err, max_peak_rel, f"inv deg={deg} rel_err={rel_err:.6f} >= {max_peak_rel}")

        # 6. Full 42-layer Nemotron-3-Nano-4B CKKS budget across strict/medium/relaxed
        pattern_42 = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
        self.assertEqual(len(pattern_42), 42)
        bt_map = {"M": "mamba", "-": "mlp", "*": "attention"}
        cfg_42_model = TinyNemotronHConfig(
            hidden_size=16,
            intermediate_size=32,
            mamba_num_heads=4,
            mamba_head_dim=4,
            ssm_state_size=4,
            n_groups=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            attention_head_dim=8,
            hybrid_override_pattern=pattern_42,
            layers_block_type=tuple(bt_map[ch] for ch in pattern_42),
        )
        m42 = _TinyNemotronHForCausalLM(cfg_42_model)
        budgets = {
            p: compute_ckks_budget(build_default_fhe_config(m42, preset=p))
            for p in ("strict", "medium", "relaxed")
        }
        self.assertEqual(budgets["medium"]["layer_counts"], {"mamba": 21, "mlp": 17, "attention": 4})
        self.assertLess(budgets["strict"]["total_ckks_levels"], budgets["medium"]["total_ckks_levels"])
        self.assertLess(budgets["medium"]["total_ckks_levels"], budgets["relaxed"]["total_ckks_levels"])
        self.assertGreaterEqual(budgets["medium"]["estimated_refreshes_per_token"], 50)
        self.assertLessEqual(budgets["medium"]["estimated_refreshes_per_token"], 65)

    def test_json_roundtrip(self) -> None:
        """Mandatory Test 6: save & reload fhe_circuit_config.json and assert bit-exact outputs."""
        _, student_a = _make_tiny_pair(seed=505)
        student_b = copy.deepcopy(student_a)

        cfg_orig = build_default_fhe_config(student_a, preset="medium", poly_alpha=1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "fhe_circuit_config.json"
            cfg_orig.save(json_path)
            cfg_reloaded = FHECircuitConfig.load(json_path)

        self.assertEqual(cfg_orig.to_dict(), cfg_reloaded.to_dict())
        self.assertEqual(cfg_orig.calibration_digest_sha256, cfg_reloaded.calibration_digest_sha256)
        self.assertTrue(len(cfg_reloaded.calibration_digest_sha256) == 64)

        install_fhe_circuit(student_a, cfg_orig)
        install_fhe_circuit(student_b, cfg_reloaded)
        student_a.eval()
        student_b.eval()

        torch.manual_seed(99)
        x = torch.randint(0, student_a.config.vocab_size, (2, 16))
        with torch.no_grad():
            logits_a = student_a(x).logits
            logits_b = student_b(x).logits
        self.assertTrue(torch.equal(logits_a, logits_b), "Reloaded JSON config must yield bit-exact outputs")

    # -----------------------------------------------------------------------
    # Additional high-signal invariant tests
    # -----------------------------------------------------------------------

    def test_native_transformers5_layout_and_save_pretrained(self) -> None:
        """Verify native transformers 5.x layout (model.model.layers, 2-tuple attn, linear_attention/full_attention)."""
        teacher, student = _make_tiny_pair(seed=606, v5_style=True)
        teacher.eval()
        student.eval()
        x = torch.randint(0, teacher.config.vocab_size, (2, 12))

        with torch.no_grad():
            t_before = teacher(x).logits.clone()

        cfg = build_default_fhe_config(student, preset="strict", poly_alpha=1.0)
        ctrl = install_fhe_circuit(student, cfg)
        student.eval()

        self.assertEqual(set(student.state_dict().keys()), set(teacher.state_dict().keys()))
        with torch.no_grad():
            t_after = teacher(x).logits
            self.assertEqual((t_before - t_after).abs().max().item(), 0.0)
            ctrl.set_alpha(0.0)
            s_exact = student(x).logits
            self.assertLess((s_exact - t_before).abs().max().item(), 1e-4)
            ctrl.set_alpha(1.0)
            s_poly = student(x).logits
            ref_poly = _pure_poly_reference_forward(teacher, cfg, x)
            self.assertLess((s_poly - ref_poly).abs().max().item(), 1e-5)

        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl.save_pretrained(tmpdir)
            self.assertTrue((Path(tmpdir) / "fhe_circuit_config.json").is_file())
            self.assertTrue((Path(tmpdir) / "pytorch_model.bin").is_file())

    def test_packed_seq_idx_isolation_mamba_and_attention(self) -> None:
        """Verify Halo multi-document packing isolation in FHEMamba2Mixer (seq_idx) and FHEAttention (position_ids)."""
        _, student = _make_tiny_pair(seed=707)
        cfg = build_default_fhe_config(student, preset="medium", poly_alpha=1.0)
        install_fhe_circuit(student, cfg)
        student.eval()

        lengths = (7, 11, 6)
        total = sum(lengths)
        torch.manual_seed(77)
        x = torch.randint(0, student.config.vocab_size, (1, total))
        seq_idx = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(lengths)]).unsqueeze(0)
        pos_ids = torch.cat([torch.arange(n, dtype=torch.long) for n in lengths]).unsqueeze(0)

        with torch.no_grad():
            packed_logits = student(x, seq_idx=seq_idx, position_ids=pos_ids).logits
            offset = 0
            for n in lengths:
                alone_logits = student(x[:, offset : offset + n]).logits
                diff = (packed_logits[:, offset : offset + n] - alone_logits).abs().max().item()
                self.assertLess(diff, 1e-4, f"Packed doc len={n} leaked across boundary: diff={diff}")
                offset += n

    def test_bf16_preserves_fp32_chebyshev_buffers_and_eval_no_clamping(self) -> None:
        """Casting student to bf16 must keep polynomial buffers in fp32; eval() must NEVER clamp inputs."""
        _, student = _make_tiny_pair(seed=808)
        cfg = build_default_fhe_config(student, preset="relaxed", poly_alpha=1.0)
        ctrl = install_fhe_circuit(student, cfg)

        student.to(torch.bfloat16)
        for mod in ctrl.poly_modules:
            for buf_name in mod._exact_fp32_buffers:
                buf = getattr(mod, buf_name)
                self.assertEqual(buf.dtype, torch.float32, f"{type(mod).__name__}.{buf_name} truncated to {buf.dtype}")

        # Verify eval() applies ZERO safety clamping (out-of-range x = 10*bound matches raw Chebyshev exactly!)
        r2 = PolyReLU2(deg=3, bound=2.0, alpha=1.0, train_safety_clamp=True)
        extreme = torch.tensor([20.0])  # 10x bound > 4x training clamp threshold
        r2.eval()
        eval_out = r2(extreme)
        raw_out = eval_chebyshev_torch(extreme, -2.0, 2.0, r2.cheb_coeffs)
        self.assertTrue(torch.allclose(eval_out, raw_out, atol=1e-4, rtol=1e-5))

        # Whereas train() clamps extreme outliers in Chebyshev coordinates (1 + 2/d^2) while keeping grad != 0!
        r2.train()
        extreme_train = torch.tensor([20.0], requires_grad=True)
        train_out = r2(extreme_train)
        safe_hi = 2.0 * (1.0 + 2.0 / (3.0 ** 2))
        clamped_out = eval_chebyshev_torch(torch.tensor([safe_hi]), -2.0, 2.0, r2.cheb_coeffs)
        self.assertTrue(torch.allclose(train_out, clamped_out, atol=1e-4, rtol=1e-5))
        train_out.sum().backward()
        self.assertGreater(extreme_train.grad.abs().item(), 0.0)

    def test_static_mamba_and_power_relu2_ablation_modes(self) -> None:
        """Verify Mode B ablations (static Mamba decay + power_relu2 attention) run & reduce CKKS depth."""
        _, student_poly = _make_tiny_pair(seed=909)
        student_ablation = copy.deepcopy(student_poly)

        cfg_poly = build_default_fhe_config(student_poly, preset="medium", mamba_decay_mode="poly_selective", attn_mode="bounded_poly_exp")
        cfg_ablation = build_default_fhe_config(student_ablation, preset="medium", mamba_decay_mode="static", attn_mode="power_relu2")

        b_poly = compute_ckks_budget(cfg_poly)
        b_ablation = compute_ckks_budget(cfg_ablation)
        self.assertLess(b_ablation["total_ckks_levels"], b_poly["total_ckks_levels"])
        self.assertEqual(b_ablation["per_layer"]["0"]["mamba_decay"], 0)
        self.assertEqual(b_ablation["per_layer"]["2"]["attn_exp"] + b_ablation["per_layer"]["2"]["attn_inv"], 4)

        ctrl = install_fhe_circuit(student_ablation, cfg_ablation)
        student_ablation.train()
        ctrl.set_collect_aux(True)
        x = torch.randint(0, student_ablation.config.vocab_size, (2, 12))
        out = student_ablation(x, labels=x)
        ctrl.set_collect_aux(False)
        aux, _ = ctrl.collect_and_reset_aux()
        (out.loss + aux["var_loss"] + aux["range_loss"] + aux["stab_loss"]).backward()
        self.assertIsNotNone(student_ablation.backbone.layers[0].mixer.dt_bias.grad)
        self.assertIsNotNone(student_ablation.backbone.layers[2].mixer.q_proj.weight.grad)


class TestChebyshevSeriesGradient(unittest.TestCase):
    def test_gradient_matches_autograd_through_clenshaw(self) -> None:
        """The series' backward (the derivative series at the saved argument) gives the gradient autograd through the
        Clenshaw recurrence gives, for a degree-31 series on [-3, 3]."""
        from competition.fhe_nemotron.schema import _clenshaw

        torch.manual_seed(0)
        coeffs = torch.randn(32) / torch.arange(1, 33, dtype=torch.float32)
        x = (6.0 * torch.rand(1000) - 3.0).requires_grad_()
        weight = torch.cos(x.detach())
        y = eval_chebyshev_torch(x, -3.0, 3.0, coeffs, cast_back=False)
        (y * weight).sum().backward()
        ref_x = x.detach().clone().requires_grad_()
        ref = _clenshaw(ref_x / 3.0, coeffs)
        (ref * weight).sum().backward()
        self.assertTrue(torch.allclose(y, ref, atol=1e-5))
        self.assertTrue(torch.allclose(x.grad, ref_x.grad, rtol=1e-4, atol=1e-4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
