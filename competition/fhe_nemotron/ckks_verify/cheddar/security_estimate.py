"""Run the lattice estimator (malb/lattice-estimator; the commit cloned is recorded) on the Cheddar parameter set's
LWE instance, on one Modal CPU container, and write results/ckks/security_estimate_<params>[_<mode>].json.

    modal run competition/fhe_nemotron/ckks_verify/cheddar/security_estimate.py [--mode rough|targeted|full]

The instance is the key's: dimension N = 2^log_degree, modulus PQ (every main, terminal and auxiliary prime of the
parameter file, as key switching uses them; passed as an exact integer), ternary secret of Hamming weight h
(dense_hamming_weight), and the encryption error a discrete Gaussian with sigma 3.2. rough is LWE.estimate.rough (uSVP
and the dual hybrid, core-SVP cost), next to two references in the same model: the HE standard's 128-bit point
(uniform ternary, log Q 1772) and Lattigo's 128-bit h = 192 bootstrapping set (log QP 1546). targeted runs uSVP, BDD,
the primal hybrid (no meet in the middle), the dual and the dual hybrid one by one with the default MATZOV cost model,
keeping what finishes within each instance's time limit; full is LWE.estimate (every attack).

    modal run competition/fhe_nemotron/ckks_verify/cheddar/security_estimate.py --key encapsulation [--mode targeted]

estimates the bootstrapping key encapsulation instead: Cheddar's dense-to-sparse switching key is an RLWE sample under
the sparse secret (sparse_hamming_weight) modulo the short base Q'P' (UserInterface::GetNPForEvk(-1): the level-0
configuration's primes less additional_base, and as many auxiliary primes), so the instance is n = 2^log_degree, that
modulus, and a ternary secret of weight sparse_hamming_weight. The targeted mode then also runs the primal hybrid with
meet in the middle, which is cheap at this modulus. The sparse-to-dense key is under the dense secret at the full PQ,
the instance of the default key.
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
extra = sys.argv[5] if len(sys.argv) > 5 else ""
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
    if extra == "mitm":
        attacks["bdd_mitm_hybrid"] = lambda: LWE.primal_hybrid(params, mitm=True, babai=True, red_cost_model=RC.MATZOV)
        # LWE.dual_hybrid is MATZOV's dual; the dual hybrid with meet in the middle is [EspJouKha20]'s.
        from estimator.lwe_dual import dual_hybrid as dual_hybrid_ejk
        attacks["dual_mitm_hybrid"] = lambda: dual_hybrid_ejk(params, mitm_optimization=True, red_cost_model=RC.MATZOV)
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
        cmd = ["sage", "-python", "/tmp/est.sage.py", str(inst["n"]), inst["q"], str(inst["h"]), inst["mode"],
               inst.get("extra", "")]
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


def short_base(j: dict) -> list[int]:
    """The primes of Cheddar's short base, the modulus of the dense-to-sparse key: Parameter's short_base_np_ (level 0's
    main and terminal primes less additional_base) and as many auxiliary primes (UserInterface::GetNPForEvk(-1)). Q's
    primes are the terminal primes reversed, then the main ones; a level takes the last num_ter terminal primes of that
    order (Parameter::GetPrimeVector), which are terminal_primes[:num_ter]."""
    (main, ter), (add_main, add_ter) = j["level_config"][0], j.get("additional_base", [0, 0])
    num_main, num_ter = main - add_main, ter - add_ter
    return j["terminal_primes"][:num_ter] + j["main_primes"][:num_main] + j["auxiliary_primes"][:num_main + num_ter]


def encapsulation(params: str, mode: str) -> None:
    j = json.loads((_HERE / "params" / params).read_text())
    n, h = 1 << j["log_degree"], j["sparse_hamming_weight"]
    primes = short_base(j)
    inst = {"n": n, "log_q": _bits(primes), "q": str(math.prod(primes)), "h": h, "primes": primes}
    instances = [{"what": f"bootstrapping key encapsulation: dense-to-sparse key, sparse secret h = {h} ({mode})",
                  **inst, "mode": mode, "extra": "mitm" if mode == "targeted" else "", "timeout_s": 2400}]
    if mode == "targeted":
        instances.append({"what": f"bootstrapping key encapsulation: dense-to-sparse key, sparse secret h = {h} (rough)",
                          **inst, "mode": "rough", "timeout_s": 1200})
    results = estimate.remote(instances)
    lam = {r["what"]: min((a["rop_log2"] for a in (r["attacks"] or {}).values() if "rop_log2" in a), default=None)
           for r in results}
    report = {"params": params, "key": "encapsulation (dense-to-sparse switching key)", "n": n,
              "short_base_primes": primes, "log_q_short_base": _bits(primes),
              "sparse_hamming_weight": h, "dense_hamming_weight": j["dense_hamming_weight"], "error_sigma": 3.2,
              "source": "Cheddar ddca3f3c UserInterface::PrepareEvk(kDenseToSparseKeyIndex, GetNPForEvk(-1), "
                        "sparse_secret_, main_secret_)",
              "results": results, "lambda_log2_min_over_attacks": lam}
    path = _RESULTS / f"security_estimate_{params.removesuffix('.json')}_encapsulation_{mode}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(lam, indent=2))
    print(f"wrote {path}")


@app.local_entrypoint()
def main(params: str = "bootparam_40_l18_stc_first_h192.json", mode: str = "rough", weights: str = "",
         key: str = "main") -> None:
    if key == "encapsulation":
        encapsulation(params, mode)
        return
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
