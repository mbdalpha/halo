"""Run the lattice estimator (malb/lattice-estimator; the commit cloned is recorded) on the Cheddar parameter set's LWE instance, on one Modal
CPU container, and write results/ckks/security_estimate_h192.json.

    modal run competition/fhe_nemotron/ckks_verify/cheddar/security_estimate.py

The instance is the key's: dimension N = 2^log_degree, modulus PQ (every main, terminal and auxiliary prime of the
parameter file, as key switching uses them), ternary secret of Hamming weight h (dense_hamming_weight), and the
encryption error a discrete Gaussian with sigma 3.2. LWE.estimate.rough is the estimator's quick pass (uSVP and the
dual hybrid with the core-SVP cost model); LWE.estimate runs every attack it has. The sparse secret of the bootstrapping
key encapsulation (sparse_hamming_weight) is not estimated here.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import modal

_HERE = Path(__file__).resolve().parent
_RESULTS = _HERE.parent.parent / "results" / "ckks"

image = (
    modal.Image.from_registry("sagemath/sagemath:10.4", add_python="3.12", setup_dockerfile_commands=["USER root"])
    .apt_install("git")
    .run_commands("git clone https://github.com/malb/lattice-estimator /est")
)
app = modal.App(os.environ.get("WS5_MODAL_APP", "ws5-security"), image=image)

SAGE = r"""
import sys, json, math
sys.path.insert(0, "/est")
from estimator import *
n, q, h, full = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
# h = 0: a uniform ternary secret (the HE standard's tables).
Xs = ND.UniformMod(3) if h == 0 else ND.SparseTernary(n=n, p=h // 2, m=h - h // 2)
params = LWE.Parameters(n=n, q=q, Xs=Xs, Xe=ND.DiscreteGaussian(3.2))
res = LWE.estimate(params) if full else LWE.estimate.rough(params)
out = {}
for k, v in res.items():
    try:
        out[k] = {"rop_log2": math.log2(float(v["rop"])), **({"beta": int(v["beta"])} if "beta" in v else {}),
                  **({"zeta": int(v["zeta"])} if "zeta" in v else {})}
    except Exception as e:
        out[k] = {"error": str(e)}
print("RESULT " + json.dumps(out))
"""


@app.function(cpu=8, memory=16384, timeout=3000)
def estimate(instances: list[dict]) -> list[dict]:
    Path("/tmp/est.sage.py").write_text(SAGE)
    head = subprocess.run(["git", "-C", "/est", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = []
    for inst in instances:
        proc = subprocess.run(["sage", "-python", "/tmp/est.sage.py", str(inst["n"]), inst["q"],
                              str(inst["h"]), "1" if inst["full"] else "0"], capture_output=True, text=True)
        line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
        out.append({**inst, "estimator_commit": head, "mode": "LWE.estimate" if inst["full"] else "LWE.estimate.rough",
                    "attacks": json.loads(line[7:]) if line else None,
                    "log": None if line else (proc.stdout[-3000:] + proc.stderr[-3000:])})
    return out


def _bits(primes: list[int]) -> float:
    return sum(math.log2(p) for p in primes)


@app.local_entrypoint()
def main(params: str = "bootparam_40_l18_stc_first_h192.json", full: bool = False) -> None:
    j = json.loads((_HERE / "params" / params).read_text())
    n = 1 << j["log_degree"]
    log_q = _bits(j["main_primes"]) + _bits(j["terminal_primes"])
    log_p = _bits(j["auxiliary_primes"])
    pq = math.prod(j["main_primes"] + j["terminal_primes"] + j["auxiliary_primes"])
    ours = {"n": n, "log_q": log_q + log_p, "q": str(pq), "h": j["dense_hamming_weight"]}
    instances = [{"what": "this parameter set's key (rough)", **ours, "full": False},
                 {"what": "reference: HE standard 128-bit point, uniform ternary, log Q 1772 (rough)", "n": n,
                  "log_q": 1772, "q": str(2 ** 1772), "h": 0, "full": False},
                 {"what": "reference: Lattigo's 128-bit h = 192 bootstrapping set, log QP 1546 (rough)", "n": n,
                  "log_q": 1546, "q": str(2 ** 1546), "h": 192, "full": False}]
    if full:
        instances += [{"what": "this parameter set's key (full)", **ours, "full": True},
                      {"what": "reference: HE standard 128-bit point (full)", "n": n, "log_q": 1772,
                       "q": str(2 ** 1772), "h": 0, "full": True}]
    results = estimate.remote(instances)
    lam = {r["what"]: min((a["rop_log2"] for a in (r["attacks"] or {}).values() if "rop_log2" in a), default=None)
           for r in results}
    report = {"params": params, "n": n, "log_q": log_q, "log_p": log_p, "log_pq": log_q + log_p,
              "dense_hamming_weight": j["dense_hamming_weight"], "sparse_hamming_weight": j.get("sparse_hamming_weight"),
              "error_sigma": 3.2, "results": results, "lambda_log2_min_over_attacks": lam}
    path = _RESULTS / f"security_estimate_{params.removesuffix('.json')}{'_full' if full else ''}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(lam, indent=2))
    print(f"wrote {path}")
