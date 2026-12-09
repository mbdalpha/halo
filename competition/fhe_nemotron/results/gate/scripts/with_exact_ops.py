"""Write a copy of a circuit config that holds the given op families exact, with its digest recomputed.

    python with_exact_ops.py <in.json> <out.json> attn,mlp,mamba_silu
"""

import sys
from pathlib import Path

from competition.fhe_nemotron.schema import FHECircuitConfig

cfg = FHECircuitConfig.load(sys.argv[1])
cfg.exact_ops = sorted(op for op in sys.argv[3].split(",") if op)
cfg.refresh_summary()
print(cfg.save(Path(sys.argv[2])), cfg.exact_ops, cfg.calibration_digest_sha256)
