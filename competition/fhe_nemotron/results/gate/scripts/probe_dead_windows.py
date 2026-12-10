"""For a checkpoint under its circuit (alpha=1, no clamp), name what kills each non-finite WikiText test window: the
first polynomial op whose output goes non-finite, the token there, and every norm whose variance left its domain.

    python probe_dead_windows.py <checkpoint dir> [n_windows=32] > probe.jsonl
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.gate_eval import wikitext_windows
from competition.fhe_nemotron.patch_student import install_fhe_circuit, op_family
from competition.fhe_nemotron.poly_ops import FHEPolyModule, PolyRMSNorm
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, FHECircuitConfig

ckpt, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
tok = AutoTokenizer.from_pretrained(DEFAULT_BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
ctrl = install_fhe_circuit(model, FHECircuitConfig.load(f"{ckpt}/fhe_circuit_config.json"))
model.eval()
ctrl.set_alpha(1.0)
names = {id(m): name for name, m in model.named_modules()}
windows = wikitext_windows(tok, "test", n * 1023, 1024)
state: dict = {}


def norm_variance(mod: PolyRMSNorm, args: tuple) -> torch.Tensor:
    x = args[0].float()
    if len(args) > 1 and args[1] is not None and not mod.norm_before_gate:
        x = x * mod._apply_gate(args[1]).float()
    groups = mod.n_groups if mod.group_size is not None else 1
    return x.reshape(*x.shape[:-1], groups, -1).square().mean(-1) + mod.variance_epsilon  # [1, T, groups]


def pre(mod, args):
    if isinstance(mod, PolyRMSNorm) and op_family(mod) not in ctrl.config.exact_ops:
        v = norm_variance(mod, args)[0, ctrl.config.plaintext_prefix_tokens :]
        ratio = v / mod.v_max_buf.reshape(1, -1)
        worst = float(ratio.max())
        if worst > 1.0:
            pos = int(ratio.amax(-1).argmax()) + ctrl.config.plaintext_prefix_tokens
            state["excursions"].append({"site": names[id(mod)], "v_over_domain_top": round(worst, 3), "pos": pos})


def post(mod, args, output):
    out = output[0] if isinstance(output, tuple) else output
    if "first" not in state and isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
        bad = (~torch.isfinite(out.float())).reshape(out.shape[0], out.shape[1], -1).any(-1)[0]
        pos = int(bad.nonzero()[0])
        state["first"] = {"site": names[id(mod)], "family": op_family(mod), "pos": pos}


for mod in ctrl.poly_modules:
    if isinstance(mod, FHEPolyModule):
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

with torch.no_grad():
    for i in range(windows.shape[0]):
        state.clear()
        state["excursions"] = []
        ids = windows[i : i + 1].cuda()
        finite = bool(torch.isfinite(model(input_ids=ids, use_cache=False).logits).all())
        rec = {"window": i, "finite": finite, "excursions": sorted(state["excursions"],
                                                                     key=lambda e: -e["v_over_domain_top"])[:8]}
        if "first" in state:
            p = state["first"]["pos"]
            rec["first_nonfinite"] = {**state["first"], "token": tok.decode(ids[0, p : p + 1]),
                                      "context": tok.decode(ids[0, max(p - 8, 0) : p + 1])}
        print(json.dumps(rec), flush=True)
