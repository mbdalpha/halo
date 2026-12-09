"""On a trained checkpoint under its circuit in eval mode (alpha 1, no clamp), name the first module whose output goes
non-finite on a few WikiText test windows, and how far each norm's variance leaves its domain.

    python first_nonfinite.py <checkpoint dir> [n_windows]
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.gate_eval import wikitext_windows
from competition.fhe_nemotron.patch_student import install_fhe_circuit, op_family
from competition.fhe_nemotron.poly_ops import PolyRMSNorm
from competition.fhe_nemotron.schema import DEFAULT_BASE_MODEL, FHECircuitConfig

ckpt, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
tok = AutoTokenizer.from_pretrained(DEFAULT_BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
ctrl = install_fhe_circuit(model, FHECircuitConfig.load(f"{ckpt}/fhe_circuit_config.json"))
model.eval()
ctrl.set_alpha(1.0)
windows = wikitext_windows(tok, "test", n * 1023, 1024)
first: list[str] = []
excursion: dict[str, float] = {}


def hook(name):
    def fn(module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        if not first and isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
            first.append(f"{name} ({type(module).__name__}, family {op_family(module)})")
        if isinstance(module, PolyRMSNorm):
            x = args[0].float()
            if module.group_size is not None and len(args) > 1 and args[1] is not None:
                x = x * torch.nn.functional.silu(args[1].float())
                v = x.reshape(*x.shape[:-1], module.n_groups, module.group_size).square().mean(-1)
            else:
                v = x.square().mean(-1, keepdim=True)
            v = v[:, 5:] + module.variance_epsilon
            hi = (v / module.v_max_buf).max().item()
            lo = (module.v_min_buf / v).max().item()
            excursion[name] = max(excursion.get(name, 0.0), hi, lo)

    return fn


for name, mod in model.named_modules():
    if mod is not model and len(list(mod.children())) == 0 or isinstance(mod, PolyRMSNorm):
        mod.register_forward_hook(hook(name))
with torch.no_grad():
    for i in range(n):
        first.clear()
        logits = model(input_ids=windows[i : i + 1].cuda(), use_cache=False).logits
        worst = sorted(excursion.items(), key=lambda kv: -kv[1])[:6]
        print(json.dumps({"window": i, "finite": bool(torch.isfinite(logits).all()), "first_nonfinite": first[:1],
                          "worst_norm_excursions_x_domain": [(k, round(v, 2)) for k, v in worst]}))
        excursion.clear()
