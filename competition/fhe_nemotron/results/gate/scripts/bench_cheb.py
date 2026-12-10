"""Eager vs fused (FHE_FUSED_CHEBYSHEV=1) Chebyshev evaluation of every activation polynomial in a circuit, on inputs
spread over each one's domain: max difference relative to the output scale, and the time of one degree-d call on an
MLP-sized activation.

    python bench_cheb.py <circuit.json>
"""

import json
import os
import sys
import time

import torch

os.environ["FHE_FUSED_CHEBYSHEV"] = "1"
from competition.fhe_nemotron import schema  # noqa: E402
from competition.fhe_nemotron.schema import FHECircuitConfig, eval_chebyshev_torch  # noqa: E402


def timed(fn, *args) -> float:
    fn(*args)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 5


cfg = FHECircuitConfig.load(sys.argv[1])
fused = schema._fused_clenshaw()
worst = 0.0
for layer in cfg.layers.values():
    for act in (layer.relu2, layer.conv_silu, layer.gate_silu):
        if act is None:
            continue
        x = torch.linspace(-act.bound, act.bound, 1 << 20, device="cuda")
        c = torch.tensor(act.cheb_coeffs, device="cuda")
        t = x / act.bound
        diff = (fused(t, c) - schema._clenshaw(t, c)).abs().max().item()
        worst = max(worst, diff / max(abs(c).sum().item(), 1e-12))
act = next(layer.relu2 for layer in cfg.layers.values() if layer.relu2 is not None)
t = torch.rand(4, 1024, 12288, device="cuda") * 2 - 1
c = torch.tensor(act.cheb_coeffs, device="cuda")
print(json.dumps({"deg": act.deg, "max_diff_over_sum_abs_c": worst,
                  "eager_ms": 1e3 * timed(schema._clenshaw, t, c), "fused_ms": 1e3 * timed(fused, t, c),
                  "api_fused_ms": 1e3 * timed(lambda: eval_chebyshev_torch(t, -1.0, 1.0, c))}), flush=True)
