"""The arguments one Mamba layer's circuit mixer receives during calibration on one corpus domain's calib rows, and
where its scan output first goes non-finite in each row; then the same with the rows reversed and one row at a time.

    python probe_scan.py <model> <revision or ""> <corpus> <spec> <domain> <layer>
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import competition.fhe_nemotron.seq_calibrate as sc
from competition.fhe_nemotron.patch_student import unwrap_fhe_circuit
from competition.fhe_nemotron.poly_ops import FHEPolyModule

model_id, revision, corpus, spec_text, domain, layer = sys.argv[1:7]
layer = int(layer)
spec = sc.CalibrationSpec.parse(spec_text)
tok = AutoTokenizer.from_pretrained(model_id, revision=revision or None)
model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision or None, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").cuda().eval()
chats = [c for c in sc.corpus_chats(corpus, "calib") if c["domain"] == domain][:10]
rows = [sc._chat(tok, c["messages"])[:1024] for c in chats]
pad = tok.pad_token_id if tok.pad_token_id is not None else 0
seen: dict = {}


def describe(x):
    if isinstance(x, torch.Tensor):
        d = {"shape": list(x.shape), "dtype": str(x.dtype)}
        if x.dtype in (torch.int32, torch.int64, torch.bool) and x.numel() < 50_000:
            d["per_row_unique"] = [sorted(set(r.tolist()))[:6] for r in x.reshape(x.shape[0], -1)][:10]
        return d
    return type(x).__name__


def install_and_hook(m, cfg, **kw):
    ctrl = install(m, cfg, **kw)
    mixer = m.model.layers[layer].mixer

    def pre(mod, args, kwargs):
        seen["args"] = [describe(a) for a in args]
        seen["kwargs"] = {k: describe(v) for k, v in kwargs.items()}

    def norm_pre(mod, args, kwargs):
        y = (args[0] if args else kwargs["hidden_states"]).float()
        bad = ~torch.isfinite(y).all(-1)  # [B, T]
        seen["first_nonfinite_pos"] = [int(r.nonzero()[0]) if r.any() else None for r in bad]
        seen["prefix_mask_rows"] = None if mod.prefix is None or mod.prefix.mask is None else \
            [int(r.sum()) for r in mod.prefix.mask]

    mixer.register_forward_pre_hook(pre, with_kwargs=True)
    mixer.norm.register_forward_pre_hook(norm_pre, with_kwargs=True)
    return ctrl


install = sc.install_fhe_circuit
sc.install_fhe_circuit = install_and_hook


def calibrate(order: list[int]) -> dict:
    seen.clear()
    ids, mask = sc.pad_rows([rows[i] for i in order], pad)
    try:
        sc.calibrate_circuit(model, spec, ids, mask)
        outcome = "ok"
    except RuntimeError as exc:
        outcome = str(exc)[:160]
    if any(isinstance(m, FHEPolyModule) for m in model.modules()):
        unwrap_fhe_circuit(model)
    return {"order": order, "lengths": [len(rows[i]) for i in order], "outcome": outcome, **seen}


print(json.dumps(calibrate(list(range(len(rows))))), flush=True)
print(json.dumps(calibrate(list(reversed(range(len(rows)))))), flush=True)
for i in range(len(rows)):
    r = calibrate([i])
    print(json.dumps({k: r[k] for k in ("order", "lengths", "outcome", "first_nonfinite_pos") if k in r}), flush=True)
