"""Run the lattice estimator (malb/lattice-estimator; the commit cloned is recorded) on the Cheddar parameter set's
LWE instance, on one Modal CPU container, and write results/ckks/security_estimate_<params>[_<mode>].json.

    modal run competition/fhe_nemotron/ckks_verify/cheddar/security_estimate.py [--mode rough|targeted|full]

The instance is the key's: dimension N = 2^log_degree, modulus PQ (every main, terminal and auxiliary prime of the
parameter file, as key switching uses them; passed as an exact integer), ternary secret of Hamming weight h
(dense_hamming_weight), and the encryption error a discrete Gaussian with sigma 3.2. rough is LWE.estimate.rough (uSVP
and the dual hybrid, core-SVP cost), next to two references in the same model: the HE standard's 128-bit point
(uniform ternary, log Q 1772) and Lattigo's 128-bit h = 192 bootstrapping set (log QP 1546). targeted runs uSVP, BDD,
the primal hybrid (no meet in the middle), the dual and the dual hybrid one by one with the default MATZOV cost model,
keeping what finishes within each instance's time limit; full is LWE.estimate (every attack). The bootstrapping key
encapsulation's sparse secret (sparse_hamming_weight) is not estimated here.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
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
n, q, h, mode = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
# h = 0: a uniform ternary secret (the HE standard's tables).
Xs = ND.UniformMod(3) if h == 0 else ND.SparseTernary(n=n, p=h // 2, m=h - h // 2)
params = LWE.Parameters(n=n, q=q, Xs=Xs, Xe=ND.DiscreteGaussian(3.2))
def summary(v):
    return {"rop_log2": math.log2(float(v["rop"])), **({"beta": int(v["beta"])} if "beta" in v else {}),
            **({"zeta": int(v["zeta"])} if "zeta" in v else {}), **({"h1": int(v["h1"])} if "h1" in v else {})}
out = {}
if mode == "targeted":
    # One attack at a time, each printed when done, with the estimator's default cost model (MATZOV): the lattice
    # attacks and the hybrids that guess part of a sparse secret, without the slow meet-in-the-middle variants.
    attacks = {"usvp": lambda: LWE.primal_usvp(params, red_cost_model=RC.MATZOV),
               "bdd": lambda: LWE.primal_bdd(params, red_cost_model=RC.MATZOV),
               "bdd_hybrid": lambda: LWE.primal_hybrid(params, mitm=False, babai=False, red_cost_model=RC.MATZOV),
               "dual": lambda: LWE.dual(params, red_cost_model=RC.MATZOV),
               "dual_hybrid": lambda: LWE.dual_hybrid(params, red_cost_model=RC.MATZOV)}
    for k, f in attacks.items():
        try:
            out[k] = summary(f())
        except Exception as e:
            out[k] = {"error": str(e)}
        print("PART " + json.dumps({k: out[k]}), flush=True)
else:
    res = LWE.estimate(params) if mode == "full" else LWE.estimate.rough(params)
    for k, v in res.items():
        try:
            out[k] = summary(v)
        except Exception as e:
            out[k] = {"error": str(e)}
print("RESULT " + json.dumps(out))
"""


@app.function(cpu=8, memory=32768, timeout=3000)
def estimate(instances: list[dict]) -> list[dict]:
    Path("/tmp/est.sage.py").write_text(SAGE)
    head = subprocess.run(["git", "-C", "/est", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    def one(inst: dict) -> dict:
        cmd = ["sage", "-python", "/tmp/est.sage.py", str(inst["n"]), inst["q"], str(inst["h"]), inst["mode"]]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=inst.get("timeout_s"))
            stdout, log, timed_out = proc.stdout, proc.stdout[-3000:] + proc.stderr[-3000:], False
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            log, timed_out = f"stopped after {inst['timeout_s']} s", True
        line = next((l for l in stdout.splitlines() if l.startswith("RESULT ")), None)
        attacks = json.loads(line[7:]) if line else {}
        for l in stdout.splitlines():
            if l.startswith("PART "):
                attacks.update(json.loads(l[5:]))
        return {**inst, "estimator_commit": head, "attacks": attacks or None, "timed_out": timed_out,
                "log": None if line else log}

    # One process per instance, all at once (the estimator is single-threaded).
    with ThreadPoolExecutor(max_workers=len(instances)) as pool:
        out = list(pool.map(one, instances))
    return out


def _bits(primes: list[int]) -> float:
    return sum(math.log2(p) for p in primes)


@app.local_entrypoint()
def main(params: str = "bootparam_40_l18_stc_first_h192.json", mode: str = "rough", weights: str = "") -> None:
    j = json.loads((_HERE / "params" / params).read_text())
    n = 1 << j["log_degree"]
    log_q = _bits(j["main_primes"]) + _bits(j["terminal_primes"])
    log_p = _bits(j["auxiliary_primes"])
    pq = math.prod(j["main_primes"] + j["terminal_primes"] + j["auxiliary_primes"])
    ours = {"n": n, "log_q": log_q + log_p, "q": str(pq), "h": j["dense_hamming_weight"]}
    std = {"n": n, "log_q": 1772, "q": str(2 ** 1772), "h": 0}
    lattigo = {"n": n, "log_q": 1546, "q": str(2 ** 1546), "h": 192}
    if mode == "rough":
        instances = [{"what": "this parameter set's key (rough)", **ours, "mode": "rough"},
                     {"what": "reference: HE standard 128-bit point, uniform ternary, log Q 1772 (rough)", **std,
                      "mode": "rough"},
                     {"what": "reference: Lattigo's 128-bit h = 192 bootstrapping set, log QP 1546 (rough)",
                      **lattigo, "mode": "rough"}]
    elif weights:
        # The same modulus with other secret weights: which h clears 128 bits.
        instances = [{"what": f"this modulus with secret weight h = {h} ({mode})", **ours, "h": int(h), "mode": mode,
                      "timeout_s": 2400} for h in weights.split(",")]
    else:
        instances = [{"what": f"this parameter set's key ({mode})", **ours, "mode": mode, "timeout_s": 1500},
                     {"what": f"reference: Lattigo's 128-bit h = 192 bootstrapping set ({mode})", **lattigo,
                      "mode": mode, "timeout_s": 1200}]
    results = estimate.remote(instances)
    lam = {r["what"]: min((a["rop_log2"] for a in (r["attacks"] or {}).values() if "rop_log2" in a), default=None)
           for r in results}
    report = {"params": params, "n": n, "log_q": log_q, "log_p": log_p, "log_pq": log_q + log_p,
              "dense_hamming_weight": j["dense_hamming_weight"], "sparse_hamming_weight": j.get("sparse_hamming_weight"),
              "error_sigma": 3.2, "results": results, "lambda_log2_min_over_attacks": lam}
    suffix = ("" if mode == "rough" else "_" + mode) + ("_weights" if weights else "")
    path = _RESULTS / f"security_estimate_{params.removesuffix('.json')}{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(lam, indent=2))
    print(f"wrote {path}")
