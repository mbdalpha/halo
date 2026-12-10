"""Profile the input of every op the FHE circuit approximates, on a stock ``NemotronHForCausalLM``.

    python competition/fhe_nemotron/profile_activations.py --out activation_telemetry.json [--num-samples 256]

Read-only forward hooks record, per site: block and final RMSNorm variance ``v``; MLP ``up_proj`` output (ReLU^2
input); Mamba conv1d pre-SiLU, gate ``z``, per-head ``u = dt_raw + dt_bias`` and 8-group gated-norm variance; per-head
attention row max and row logsumexp of the pre-softmax logits, and a logit sample. Each record holds min, max, count
and the percentiles in ``PCTS``. The calibration rows come from train splits only (WikiText-103, GSM8K, ARC-Challenge).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.gate_eval import arc_prompt, gsm8k_prompt, wikitext_windows
from competition.fhe_nemotron.patch_student import get_nemotron_backbone
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION, _infer_block_type

PCTS = (0.01, 0.1, 0.5, 1, 5, 50, 95, 99, 99.5, 99.9, 99.99)
# Values kept per forward from a site whose every token carries thousands of values (MLP, SiLU inputs, logits).
SAMPLE_PER_FORWARD = 32768
# dt = softplus(u) exceeds 0.1, the bound the spec took for a clamp, exactly when u exceeds softplus^-1(0.1).
U_AT_DT_0_1 = math.log(math.expm1(0.1))


class SiteStats:
    """Streaming record of one site: exact min/max/count over every value, percentiles over the kept values.

    ``columns`` keeps heads or groups apart (values arrive as ``[N, columns]``); ``sample`` caps the values kept per
    call, drawn uniformly, else every value is kept."""

    def __init__(self, columns: int = 1, sample: int | None = None) -> None:
        self.columns = columns
        self.sample = sample
        self.kept: list[torch.Tensor] = []
        self.min: torch.Tensor | None = None
        self.max: torch.Tensor | None = None
        self.count = 0
        self.above: torch.Tensor | None = None

    def add(self, values: torch.Tensor, *, above: float | None = None) -> None:
        x = values.detach().float().reshape(-1, self.columns)
        lo, hi = x.amin(0), x.amax(0)
        self.min = lo if self.min is None else torch.minimum(self.min, lo)
        self.max = hi if self.max is None else torch.maximum(self.max, hi)
        if above is not None:
            n_above = (x > above).sum(0)
            self.above = n_above if self.above is None else self.above + n_above
        self.count += x.shape[0]
        if self.sample is not None and x.shape[0] > self.sample:
            x = x[torch.randint(0, x.shape[0], (self.sample,), device=x.device)]
        self.kept.append(x)

    def finish(self) -> list[dict]:
        kept = torch.cat(self.kept).sort(dim=0).values
        n = kept.shape[0]
        idx = [min(n - 1, max(0, round(p / 100.0 * (n - 1)))) for p in PCTS]
        pct = kept[idx].T.tolist()  # [columns, len(PCTS)]
        out = []
        for c in range(self.columns):
            rec = {
                "min": _r(self.min[c]),
                "max": _r(self.max[c]),
                "count": self.count,
                "pct": {_pkey(p): _r(v) for p, v in zip(PCTS, pct[c])},
            }
            if self.above is not None:
                rec["frac_above"] = _r(self.above[c] / self.count)
            out.append(rec)
        return out


def _r(x) -> float:
    return float(f"{float(x):.6g}")


def _pkey(p: float) -> str:
    return f"{p:g}"


def calibration_rows(tokenizer, *, num_wiki: int, num_gsm8k: int, num_arc: int, max_length: int) -> list[list[int]]:
    """Token rows from train splits only: ``max_length`` WikiText-103 windows, then GSM8K and ARC-Challenge
    conversations rendered with the chat template (reasoning off) and their gold answers."""
    rows = [w.tolist() for w in wikitext_windows(tokenizer, "train", num_wiki * (max_length - 1), max_length)]
    gsm = load_dataset("openai/gsm8k", "main", split="train").select(range(num_gsm8k))
    for item in gsm:
        rows.append(_chat_ids(tokenizer, gsm8k_prompt(item["question"]), item["answer"].replace("####", "The answer is")))
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").select(range(num_arc))
    for item in arc:
        rows.append(_chat_ids(tokenizer, arc_prompt(item), item["answerKey"]))
    return [r[:max_length] for r in rows]


def _chat_ids(tokenizer, user: str, assistant: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
        tokenize=True,
        enable_thinking=False,
        return_dict=False,
    )


class ActivationProfiler:
    """Registers read-only hooks on a stock Nemotron-H backbone and turns what they see into the telemetry JSON."""

    def __init__(self, model, skip_positions: int = 0) -> None:
        self.skip = skip_positions
        self.backbone, final_norm_attr = get_nemotron_backbone(model)
        self.layers: dict[str, dict] = {}
        self.handles = []
        for idx, layer in enumerate(self.backbone.layers):
            bt = _infer_block_type(layer)
            rec: dict = {"block_type": bt, "norm_v": SiteStats()}
            self._hook_norm(layer.norm, rec["norm_v"])
            mixer = layer.mixer
            if bt == "mlp":
                rec["relu2_x"] = SiteStats(sample=SAMPLE_PER_FORWARD)
                self.handles.append(mixer.up_proj.register_forward_hook(self._capture_output(rec["relu2_x"], self.skip)))
            elif bt == "mamba":
                self._hook_mamba(mixer, rec)
            else:
                self._hook_attention(mixer, rec)
            self.layers[str(idx)] = rec
        self.final_norm_v = SiteStats()
        self._hook_norm(getattr(self.backbone, final_norm_attr), self.final_norm_v)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()

    def _hook_norm(self, norm, stats: SiteStats) -> None:
        eps = float(norm.variance_epsilon)

        def hook(_module, args):
            x = args[0][:, self.skip :].float()
            stats.add(x.square().mean(-1) + eps)

        self.handles.append(norm.register_forward_pre_hook(hook))

    @staticmethod
    def _capture_output(stats: SiteStats, skip: int):
        def hook(_module, _args, output):
            stats.add(output[:, skip:])

        return hook

    def _hook_mamba(self, mixer, rec: dict) -> None:
        heads, inner, conv_dim = mixer.num_heads, mixer.intermediate_size, mixer.conv_dim
        rec["conv_silu_x"] = SiteStats(sample=SAMPLE_PER_FORWARD)
        rec["gate_silu_x"] = SiteStats(sample=SAMPLE_PER_FORWARD)
        rec["decay_u"] = SiteStats(columns=heads)
        rec["group_norm_v"] = SiteStats(columns=mixer.n_groups)
        rec["A_log"] = [_r(v) for v in mixer.A_log.detach().float().cpu()]
        rec["dt_bias"] = [_r(v) for v in mixer.dt_bias.detach().float().cpu()]
        rec["time_step_limit"] = [float(v) for v in mixer.time_step_limit]
        conv = mixer.conv1d

        def in_proj_hook(_module, _args, output):
            gate, xbc, dt_raw = output.split([inner, conv_dim, heads], dim=-1)
            skip = self.skip
            rec["gate_silu_x"].add(gate[:, skip:])
            seq_len = xbc.shape[1]
            pre = F.conv1d(xbc.transpose(1, 2), conv.weight, conv.bias, padding=conv.kernel_size[0] - 1,
                           groups=conv_dim)[..., skip:seq_len]
            rec["conv_silu_x"].add(pre)
            rec["decay_u"].add(dt_raw[:, skip:].float() + mixer.dt_bias.float(), above=U_AT_DT_0_1)

        group_size = mixer.norm.group_size
        eps = float(mixer.norm.variance_epsilon)

        def group_norm_hook(_module, args):
            y, gate = args[0][:, self.skip :].float(), args[1][:, self.skip :].float()
            g = (y * F.silu(gate)).reshape(*y.shape[:-1], -1, group_size)
            rec["group_norm_v"].add(g.square().mean(-1) + eps)

        self.handles.append(mixer.in_proj.register_forward_hook(in_proj_hook))
        self.handles.append(mixer.norm.register_forward_pre_hook(group_norm_hook))

    def _hook_attention(self, mixer, rec: dict) -> None:
        heads = mixer.config.num_attention_heads
        rec["row_max"] = SiteStats(columns=heads)
        rec["row_lse"] = SiteStats(columns=heads)
        rec["logit"] = SiteStats(columns=heads, sample=SAMPLE_PER_FORWARD)
        # Logits relative to each row's logit on key 0, the first prefix token (the anchored circuit's shift).
        rec["anchor_gap"] = SiteStats(columns=heads)
        rec["anchored_lse"] = SiteStats(columns=heads)
        rec["anchored_logit"] = SiteStats(columns=heads, sample=SAMPLE_PER_FORWARD)

        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            bsz, seq_len, _ = h.shape
            q = module.q_proj(h).view(bsz, seq_len, -1, module.head_dim).transpose(1, 2).float()
            k = module.k_proj(h).view(bsz, seq_len, -1, module.head_dim).transpose(1, 2).float()
            k = k.repeat_interleave(module.num_key_value_groups, dim=1)
            s = (q @ k.transpose(-1, -2)) * module.scaling  # [B, H, T, T]
            causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=s.device).tril()
            masked = s.masked_fill(~causal, float("-inf"))[:, :, self.skip :]
            rec["row_max"].add(masked.amax(-1).permute(0, 2, 1))
            rec["row_lse"].add(torch.logsumexp(masked, dim=-1).permute(0, 2, 1))
            rows = causal.clone()
            rows[: self.skip] = False
            rec["logit"].add(s.permute(0, 2, 3, 1)[:, rows])
            anchored = masked - s[:, :, self.skip :, :1]
            rec["anchor_gap"].add(anchored.amax(-1).permute(0, 2, 1))
            rec["anchored_lse"].add(torch.logsumexp(anchored, dim=-1).permute(0, 2, 1))
            rec["anchored_logit"].add((s - s[..., :1]).permute(0, 2, 3, 1)[:, rows])

        self.handles.append(mixer.register_forward_pre_hook(hook, with_kwargs=True))

    def telemetry(self) -> dict:
        layers = {}
        for key, rec in self.layers.items():
            out = {}
            for name, value in rec.items():
                if isinstance(value, SiteStats):
                    stats = value.finish()
                    out[name] = stats if value.columns > 1 else stats[0]
                else:
                    out[name] = value
            layers[key] = out
        return {"layers": layers, "final_norm_v": self.final_norm_v.finish()[0]}


def dt_summary(telemetry: dict) -> dict:
    """Per Mamba layer: the largest dt = softplus(u) per head at p50/p99/max, and how many tokens take dt > 0.1."""

    def softplus(u: float) -> float:
        return u if u > 20 else math.log1p(math.exp(u))

    out = {}
    for key, layer in telemetry["layers"].items():
        if layer["block_type"] != "mamba":
            continue
        heads = layer["decay_u"]
        dt_p50 = [softplus(h["pct"]["50"]) for h in heads]
        dt_p99 = [softplus(h["pct"]["99"]) for h in heads]
        dt_max = [softplus(h["max"]) for h in heads]
        frac = [h["frac_above"] for h in heads]
        out[key] = {
            "u_min": min(h["min"] for h in heads),
            "u_max": max(h["max"] for h in heads),
            "dt_p50_median_over_heads": _r(sorted(dt_p50)[len(dt_p50) // 2]),
            "dt_p99_max_over_heads": _r(max(dt_p99)),
            "dt_max": _r(max(dt_max)),
            "heads_with_p50_dt_above_0.1": sum(v > 0.1 for v in dt_p50),
            "heads_with_max_dt_above_0.1": sum(v > 0.1 for v in dt_max),
            "frac_tokens_dt_above_0.1_mean_over_heads": _r(sum(frac) / len(frac)),
            "time_step_limit": layer["time_step_limit"],
        }
    return out


def load_stock_model(model_id: str, revision: str, device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    return model, tokenizer


@torch.no_grad()
def profile(model, rows: list[list[int]], skip_positions: int = 0) -> dict:
    profiler = ActivationProfiler(model, skip_positions)
    device = next(model.parameters()).device
    try:
        for row in rows:
            model(input_ids=torch.tensor([row], device=device), use_cache=False)
    finally:
        profiler.remove()
    return profiler.telemetry()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--num-samples", type=int, default=256, help="WikiText windows get half, GSM8K and ARC a quarter")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-positions", type=int, default=0, help="leading positions left out (a plaintext prefix)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    start = time.time()
    model, tokenizer = load_stock_model(args.model, args.revision)
    quarter = args.num_samples // 4
    rows = calibration_rows(
        tokenizer, num_wiki=args.num_samples - 2 * quarter, num_gsm8k=quarter, num_arc=quarter,
        max_length=args.max_length,
    )
    telemetry = profile(model, rows, args.skip_positions)
    telemetry.update(
        model=args.model,
        revision=args.revision,
        num_samples=len(rows),
        tokens=sum(map(len, rows)),
        max_length=args.max_length,
        seed=args.seed,
        skip_positions=args.skip_positions,
        loaded_time_step_limit=[float(v) for v in model.config.time_step_limit],
        dt_summary=dt_summary(telemetry),
        wall_s=round(time.time() - start, 1),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(telemetry, separators=(",", ":")) + "\n")
    print(json.dumps({"loaded_time_step_limit": telemetry["loaded_time_step_limit"],
                      "tokens": telemetry["tokens"], "dt_summary": telemetry["dt_summary"]}, indent=1))


if __name__ == "__main__":
    main()
