"""Where a staged sq_poly circuit goes non-finite on WikiText test windows: one window alone, the 4-window batch the
scorer uses, and that batch with telemetry on. Per attention layer: the kernel g, then every stage's sum z against its
domain, its 1/z (after Newton) and whether t stays finite.

    python debug_nonfinite.py <circuit.json>
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.fhe_nemotron.gate_eval import wikitext_windows
from competition.fhe_nemotron.patch_student import install_fhe_circuit
from competition.fhe_nemotron.poly_ops import FHEAttention
from competition.fhe_nemotron.schema import FHECircuitConfig, eval_chebyshev_torch

MODEL, REV = "mbdalpha/nemotron-3-nano-4b-fhe", "028bf61efe95ac2543b7d01eaa7e7c9d4381da48"
cfg = FHECircuitConfig.load(sys.argv[1])
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
ctrl = install_fhe_circuit(model, cfg)
model.eval()
ctrl.set_alpha(1.0, exact_ops=cfg.exact_ops)
names = {id(m): n for n, m in model.named_modules()}
log: list[dict] = []


def staged(self, g, mask_f, heads):
    rec = {"layer": names[id(self)].split(".")[2], "heads": f"{heads.start}:{heads.stop}",
           "g_finite": bool(torch.isfinite(g).all()), "g_min_max": [float(g.min()), float(g.max())]}
    n_keys = mask_f.sum(dim=-1, keepdim=True)
    t = g / (self.z_intercept[heads].view(1, -1, 1, 1) + self.z_slope[heads].view(1, -1, 1, 1) * n_keys)
    rec["t0_max"] = float(t.max())
    stages = []
    for j in range(self.squarings):
        t = t.square()
        z = t.sum(dim=-1, keepdim=True)
        lo, hi = self.stage_lo[j, heads].view(1, -1, 1, 1), self.stage_hi[j, heads].view(1, -1, 1, 1)
        y = eval_chebyshev_torch(z, lo, hi, self.stage_coeffs[j, heads].view(1, g.shape[1], 1, 1, -1), cast_back=False)
        for _ in range(self.inv_newton):
            y = y * (2.0 - z * y)
        t = t * y
        stages.append({"z_min_max": [float(z.min()), float(z.max())], "below": float((z < lo).float().mean()),
                       "above": float((z > hi).float().mean()), "zy_min_max": [float((z * y).min()), float((z * y).max())],
                       "t_finite": bool(torch.isfinite(t).all())})
    rec["stages"] = stages
    log.append(rec)
    return orig(self, g, mask_f, heads)


orig = FHEAttention._staged
FHEAttention._staged = staged
windows = wikitext_windows(tok, "test", 4 * 1023, 1024).cuda()
with torch.no_grad():
    for label, ids, aux in (("window0", windows[:1], False), ("batch4", windows, False), ("batch4_aux", windows, True)):
        log.clear()
        ctrl.set_collect_aux(aux)
        logits = model(input_ids=ids, use_cache=False).logits
        ctrl.set_collect_aux(False)
        ctrl.reset_aux()
        bad = (~torch.isfinite(logits).all(-1)).sum(-1).tolist()
        print(json.dumps({"run": label, "nonfinite_positions_per_row": bad}))
        for rec in log:
            print(json.dumps(rec))
