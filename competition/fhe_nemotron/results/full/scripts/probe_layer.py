"""Inside the mixers of a few layers, on one corpus domain's calib rows: the largest |value| and the non-finite count of
every submodule's output and of the gated norm's inputs, at encrypted positions, with stock ops and then during the
circuit's calibration forward (which stops at the first non-finite norm input).

    python probe_layer.py <model> <revision or ""> <corpus> <spec> <domain> <layer,layer,...>
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import competition.fhe_nemotron.seq_calibrate as sc
from competition.fhe_nemotron.patch_student import unwrap_fhe_circuit
from competition.fhe_nemotron.poly_ops import FHEPolyModule

model_id, revision, corpus, spec_text, domain, layer_list = sys.argv[1:7]
layers = [int(x) for x in layer_list.split(",")]
spec = sc.CalibrationSpec.parse(spec_text)
tok = AutoTokenizer.from_pretrained(model_id, revision=revision or None)
model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision or None, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").cuda().eval()
chats = [c for c in sc.corpus_chats(corpus, "calib") if c["domain"] == domain][:10]
rows = [sc._chat(tok, c["messages"])[:1024] for c in chats]
ids, mask = sc.pad_rows(rows, tok.pad_token_id if tok.pad_token_id is not None else 0)
enc = mask.bool().clone()
enc[:, : spec.prefix] = False
stats: dict[str, dict] = {}


def summarize(name: str, t) -> None:
    if isinstance(t, tuple):
        t = t[0]
    if not isinstance(t, torch.Tensor) or t.dim() < 2 or tuple(t.shape[:2]) != tuple(enc.shape):
        return
    x = t.detach().float()
    m = enc if x.dim() == 2 else enc[..., None]
    vals = x[enc]
    bad = ~torch.isfinite(vals)
    finite = vals[~bad].abs()
    row_max = torch.where(m, x.abs().nan_to_num(float("inf")), 0.0).reshape(x.shape[0], -1).amax(-1)
    stats[name] = {"max_abs": float(finite.max()) if finite.numel() else None, "nonfinite": int(bad.sum()),
                   "row_max": [f"{v:.3g}" for v in row_max.tolist()]}


def norm_inputs(name: str):
    def hook(mod, args, kwargs) -> None:
        for j, x in enumerate([*args, *kwargs.values()]):
            summarize(f"{name}.in{j}", x)

    return hook


def add_hooks(m) -> None:
    for i in layers:
        layer = m.model.layers[i]
        layer.register_forward_hook(lambda mod, a, o, n=f"L{i}.out": summarize(n, o))
        for name, sub in layer.mixer.named_children():
            sub.register_forward_hook(lambda mod, a, o, n=f"L{i}.mixer.{name}": summarize(n, o))
            if name == "norm":
                sub.register_forward_pre_hook(norm_inputs(f"L{i}.mixer.norm"), with_kwargs=True)


add_hooks(model)
with torch.no_grad():
    model.base_model(input_ids=ids, attention_mask=mask, use_cache=False)
print(json.dumps({"domain": domain, "tokens": [len(r) for r in rows], "stock": stats}), flush=True)
for mod in model.modules():
    mod._forward_hooks.clear()
    mod._forward_pre_hooks.clear()
stats.clear()

install = sc.install_fhe_circuit


def install_and_hook(m, cfg, **kw):
    ctrl = install(m, cfg, **kw)
    add_hooks(m)  # on the circuit's modules, before its calibration forward
    return ctrl


sc.install_fhe_circuit = install_and_hook
try:
    sc.calibrate_circuit(model, spec, ids, mask)
    outcome = "ok"
except RuntimeError as exc:
    outcome = str(exc)[:200]
print(json.dumps({"domain": domain, "calibration": outcome, "circuit": stats}), flush=True)
if any(isinstance(m, FHEPolyModule) for m in model.modules()):
    unwrap_fhe_circuit(model)
