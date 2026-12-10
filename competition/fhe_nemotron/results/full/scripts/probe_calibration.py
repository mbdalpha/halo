"""Why a circuit's calibration forward goes non-finite on a set of rows: per row, the largest residual-stream value after
every decoder layer (encrypted positions only) and the first polynomial op whose output went non-finite; then the same
calibration on each corpus domain alone, and on the gate's original rows.

    python probe_calibration.py <model> <revision or ""> <corpus> <spec> [rows=128]
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.patch_student import unwrap_fhe_circuit
from competition.fhe_nemotron.poly_ops import FHEPolyModule
from competition.fhe_nemotron.seq_calibrate import (
    CalibrationSpec,
    _chat,
    calibrate_circuit,
    calibration_rows,
    corpus_chats,
    domain_round_robin,
    pad_rows,
)

model_id, revision, corpus, spec_text = sys.argv[1:5]
n_rows = int(sys.argv[5]) if len(sys.argv) > 5 else 128
spec = CalibrationSpec.parse(spec_text)
tok = AutoTokenizer.from_pretrained(model_id, revision=revision or None)
model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision or None, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").cuda().eval()
pad = tok.pad_token_id if tok.pad_token_id is not None else 0
chats = domain_round_robin(corpus_chats(corpus, "calib"), n_rows, 1234)
rows = [_chat(tok, c["messages"])[:1024] for c in chats]
ids, mask = pad_rows(rows, pad)
enc = mask.bool().clone()
enc[:, : spec.prefix] = False


def run(ids, mask, record: bool) -> dict:
    """Calibrate on (ids, mask); with ``record``, keep per-row layer maxima and first non-finite op."""
    layer_max: list[torch.Tensor] = []
    first_bad: dict[int, str] = {}
    handles = []
    if record:
        def layer_hook(mod, args, out):
            h = (out[0] if isinstance(out, tuple) else out).float().abs()
            layer_max.append(torch.where(enc[..., None], h, 0.0).amax((1, 2)).cpu())

        for layer in model.model.layers:
            handles.append(layer.register_forward_hook(layer_hook))
    try:
        ctrl, _ = calibrate_circuit(model, spec, ids, mask)
    except RuntimeError as exc:
        result = {"ok": False, "error": str(exc)[:300]}
    else:
        result = {"ok": True}
        unwrap_fhe_circuit(ctrl)
    finally:
        for h in handles:
            h.remove()
        if any(isinstance(m, FHEPolyModule) for m in model.modules()):
            unwrap_fhe_circuit(model)
    if record and layer_max:
        lm = torch.stack(layer_max)  # [layers seen, rows]
        growth = lm / lm[:1].clamp_min(1e-6)
        worst = growth[-1].nan_to_num(float("inf")).argsort(descending=True)[:8].tolist()
        result["rows"] = [{
            "row": r, "domain": chats[r]["domain"], "source": chats[r]["source"], "tokens": len(rows[r]),
            "layer_max": [f"{v:.3g}" for v in lm[:, r].tolist()],
        } for r in worst]
        nonfinite = (~torch.isfinite(lm)).any(0)
        result["rows_nonfinite"] = [{"row": r, "domain": chats[r]["domain"],
                                     "first_layer": int((~torch.isfinite(lm[:, r])).nonzero()[0])}
                                    for r in nonfinite.nonzero()[:, 0].tolist()]
    return result


print(json.dumps({"all_rows": run(ids, mask, record=True)}), flush=True)
for domain in sorted({c["domain"] for c in chats}):
    keep = [i for i, c in enumerate(chats) if c["domain"] == domain]
    d_ids, d_mask = pad_rows([rows[i] for i in keep], pad)
    print(json.dumps({"domain": domain, "rows": len(keep), **run(d_ids, d_mask, record=False)}), flush=True)
g_ids, g_mask = calibration_rows(tok)
print(json.dumps({"gate_rows": run(g_ids, g_mask, record=False)}), flush=True)
