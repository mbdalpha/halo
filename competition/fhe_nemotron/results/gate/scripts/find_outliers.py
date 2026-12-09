import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.profile_activations import calibration_rows

M, R = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
tok = AutoTokenizer.from_pretrained(M, revision=R)
model = AutoModelForCausalLM.from_pretrained(M, revision=R, dtype=torch.bfloat16).cuda().eval()
rows = calibration_rows(tok, num_wiki=6, num_gsm8k=6, num_arc=6, max_length=1024)
layers = model.model.layers
seen = {}
for idx in (10, 20, 32):
    def hook(_m, args, idx=idx):
        v = args[0].float().pow(2).mean(-1)[0]
        seen[idx] = v
    layers[idx].norm.register_forward_pre_hook(hook)
out = []
with torch.no_grad():
    for r, row in enumerate(rows):
        model(input_ids=torch.tensor([row], device="cuda"), use_cache=False)
        for idx, v in seen.items():
            med = v[1:].median()
            hits = (v > 20 * med).nonzero().flatten().tolist()
            out.append({"row": r, "layer": idx, "len": len(row), "median_v": round(float(med), 4),
                        "hits": [(p, round(float(v[p]), 1), tok.decode([row[p]])) for p in hits[:8]],
                        "first_tokens": [tok.decode([t]) for t in row[:6]]})
for o in out:
    print(json.dumps(o))
