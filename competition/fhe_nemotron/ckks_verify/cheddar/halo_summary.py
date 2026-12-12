"""Write results/ckks/halo_native_ckks_summary.json (and log35_probe_summary.json when its receipts exist) from the
Halo-native (261af3bc) CKKS receipts: the 8x H100 single-token 42-layer P3 run, Demo v2 on 8x H100, its plaintext
stand-in, the log Delta 35 chain's security estimates and, when its receipts exist, the 1x H100 log Delta 35 vs 40 A/B.

    python3 competition/fhe_nemotron/ckks_verify/cheddar/halo_summary.py

Stdlib only; reads receipt_<tag>.json or receipt_<tag>.json.gz. A single-token run is summarized as turbo_summary.py
does (s/token cold and warm, with the SSM state refresh amortized over its tokens, next token), plus the per-layer error
distribution and the mean bootstrap device time.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys

from turbo_summary import RESULTS, b1_run

MODEL = {"id": "mbdalpha/nemotron-3-nano-4b-fhe", "branch": "halo-native",
         "revision": "261af3bcdc864ccadc7076594977da6d3dc779a9", "weights_commit": "1a9985b660e6967d32358b007b98acd84bad583d",
         "circuit": "circuits/p3.json", "circuit_sha256": "381d9933b833be1f53038738626ca976414b4e758287164e666317ff66ba8c13"}
SINGLE = "cheddar_halo_8xh100_42l_d8"
DEMO = "cheddar_halo_demo2_8xh100_d8"
STANDIN = "plaintext_halo_demo2"
PROBE = {"log_delta_40": "cheddar_halo_log40_1xh100_d8", "log_delta_35": "cheddar_halo_log35_1xh100_d8"}
SECURITY = {"log_delta_35_main_key": "security_estimate_bootparam_35_l18_stc_first_h192_d8_targeted.json",
            "log_delta_35_encapsulation_key":
                "security_estimate_bootparam_35_l18_stc_first_h192_d8_encapsulation_targeted.json",
            "log_delta_40_main_key": "security_estimate_bootparam_40_l18_stc_first_h192_d8_targeted.json",
            "log_delta_40_encapsulation_key":
                "security_estimate_bootparam_40_l18_stc_first_h192_d8_encapsulation_targeted.json"}
# `modal billing report --for today --show-resources`, app ws5-halo-ckks, one container at a time (dollars).
MODAL_SPEND = {"step1_export_calibrate_cpu16": 0.896, "step1_standin_decode_cpu32": 2.205,
               "step2_security_main_key_cpu8": 0.129, "step2_security_encapsulation_key_cpu8": 0.101,
               "step3_8x_h100": 10.444}
# The 028bf61e receipts the Halo-native ones replace.
PREVIOUS = {"single_token_8x": "receipt_cheddar_overnight_8xh100_42l_d8.json",
            "demo2_8x": "receipt_cheddar_demo2_8xh100_d8.json.gz"}


def load(name: str) -> dict | None:
    for path in (RESULTS / name, RESULTS / f"{name}.gz"):
        if path.exists():
            return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text())
    return None


def receipt(tag: str) -> dict | None:
    return load(f"receipt_{tag}.json")


def single_token(r: dict) -> dict:
    """b1_run plus the cold pass, the per-layer errors and the mean bootstrap."""
    out = b1_run(r)
    st = r["stack"]
    rel = [layer["errors_vs_pytorch_student"]["relative_l2_error"] for layer in st["layers"]]
    boot_ms = sum(layer["gpu"]["online"]["ops"]["bootstrap_ms"] for layer in st["layers"])
    repeats = st["online_repeats_total_s"]
    nt = st.get("next_token", {})
    return {
        "gpus": out["gpus"], "cold_s_per_token": repeats[0], "warm_s_per_token": repeats[-1],
        "online_repeats_s": repeats, "warm_tok_per_s": 1 / repeats[-1],
        "state_refresh_s": st["state_refresh"]["total_s"], "state_refresh_bootstraps": st["state_refresh"]["bootstraps"],
        "warm_s_per_token_with_refresh": out["s_per_token_with_refresh"],
        "warm_tok_per_s_with_refresh": out["tok_per_s_with_refresh"],
        "bootstraps": st["bootstraps"], "bootstrap_ms_mean": boot_ms / max(1, st["bootstraps"]),
        "bootstrap_device_s": boot_ms / 1000,
        "gpu0_wall_s": out["gpu0_wall_s"],
        "layers_passed": st["layers_passed"], "layers": len(rel),
        "per_layer_rel_l2": {"min": min(rel), "median": statistics.median(rel), "max": max(rel),
                             "argmax_layer": rel.index(max(rel)), "layer41": rel[-1],
                             "over_1e-4": sum(x > 1e-4 for x in rel)},
        "final_layer_errors": out["final_layer_errors"],
        "next_token": {"top1": nt.get("top1"), "top5": nt.get("top5"),
                       "kl_pytorch_to_decrypted": nt.get("kl_pytorch_to_decrypted"),
                       "top1_logit_margin_pytorch": nt.get("top1_logit_margin_pytorch"),
                       "decrypted_top1_agrees_with": nt.get("decrypted_top1_agrees_with")},
        "chain": {k: r["backend"]["details"].get(k) for k in ("params", "log_pq", "dnum", "bootstrap_variant")}
                 | {"log_scale": r["backend"].get("log_scale")},
        "verifier_flags": r["command"][r["command"].index("--verifier-args") + 1] if "--verifier-args" in r["command"]
        else None,
        "timing_s": r.get("timing_s"), "runner": r["host"].get("runner"),
    }


def demo(r: dict) -> dict:
    s = r["summary"]
    steps = [e for e in r["steps"] if "kl_div" in e]
    refreshes = s["state_refresh_after_steps"]
    return {
        "prompt": s["prompt"], "chat_tokens": r["prompt"]["tokens"], "public_prefix": r["prompt"]["public_prefix"],
        "steps": s["steps"], "prefill_match": s["prefill_top1_agree"], "gen_match": s["exact_token_match"],
        "total_match": f"{sum(e['top1_agree'] for e in steps)}/{s['steps']}",
        "top5_same_order": f"{sum(e['top5_same_order'] for e in steps)}/{s['steps']}",
        "prefill_top5_same_order": s["prefill_top5_same_order"], "gen_top5_same_order": s["top5_same_order"],
        "decrypted_text": s["decrypted_text"], "pytorch_p3_chain_text": s["pytorch_p3_chain_text"],
        "circuit_student_text": s["circuit_student_text"], "stock_text": s["stock_text"],
        "decrypted_equals_chain": s["decrypted_text"] == s["pytorch_p3_chain_text"],
        "state_refresh_after_steps": refreshes, "refreshes": len(refreshes),
        "max_kl": s["max_kl"], "median_kl": statistics.median(e["kl_div"] for e in steps),
        "max_layer41_rel_l2": s["max_layer41_rel_l2"],
        "median_layer41_rel_l2": statistics.median(e["layer41_rel_l2"] for e in steps),
        "argmax_kl_step": max(steps, key=lambda e: e["kl_div"])["step"],
        "argmax_layer41_step": max(steps, key=lambda e: e["layer41_rel_l2"])["step"],
        "min_pytorch_top1_margin": min(e["pytorch_top1_margin"] for e in steps),
        "mean_s_per_token": s["mean_s_per_token"], "mean_tok_per_s": s["mean_tok_per_s"],
        "generation_wall_s": s["generation_wall_s"],
        "mean_eval_s": statistics.mean(e["eval_s"] for e in r["steps"]),
        "mean_state_refresh_s": (statistics.mean(e["state_refresh_s"] for e in r["steps"] if e["state_refreshed"])
                                 if refreshes else None),
        "refresh_ranges": (r["execution"]["refresh_ranges"] if isinstance(r["execution"]["refresh_ranges"], str)
                           else {k: v for k, v in r["execution"]["refresh_ranges"].items()
                                 if k != "trajectory_over_calibration_by_layer"}),
        "verifier_command_flags": r["verifier_command"][r["verifier_command"].index("--decode-steps"):],
        "runner": r["host"].get("runner"),
    }


def security(name: str) -> dict | None:
    s = load(name)
    if not s:
        return None
    own = s["results"][0]  # this parameter set's instance (later ones are references or a rough pass)
    return {"file": name, "bits": s["lambda_log2_min_over_attacks"][own["what"]],
            "log_pq": s.get("log_pq") or s.get("log_q_short_base"),
            "attacks": {k: v.get("rop_log2") for k, v in own["attacks"].items()}}


def main() -> int:
    out: dict = {"model": MODEL, "chain": "bootparam_40_l18_stc_first_h192_d8.json (129.7 bits, dnum 8)",
                 "modal_spend_usd": MODAL_SPEND | {"total": round(sum(MODAL_SPEND.values()), 3)}}
    r = receipt(SINGLE)
    if r:
        out["single_token_8x_h100"] = {"receipt": f"receipt_{SINGLE}.json.gz", **single_token(r)}
    r = receipt(DEMO)
    if r:
        out["demo2_8x_h100"] = {"receipt": f"receipt_{DEMO}.json.gz", **demo(r)}
    r = receipt(STANDIN)
    if r:
        out["demo2_plaintext_standin"] = {"receipt": f"receipt_{STANDIN}.json.gz", **demo(r)}
    prev = {k: load(v) for k, v in PREVIOUS.items()}
    out["previous_028bf61e"] = {
        **({"single_token_8x_h100": {k: single_token(prev["single_token_8x"])[k] for k in
                                      ("cold_s_per_token", "warm_s_per_token", "gpu0_wall_s", "bootstrap_ms_mean",
                                       "layers_passed", "per_layer_rel_l2", "next_token")}} if prev["single_token_8x"] else {}),
        **({"demo2_8x_h100": {k: demo(prev["demo2_8x"])[k] for k in
                              ("total_match", "max_kl", "max_layer41_rel_l2", "mean_s_per_token")}}
           if prev["demo2_8x"] else {})}
    sec = {k: security(v) for k, v in SECURITY.items()}
    if sec["log_delta_35_main_key"]:
        gate: dict = {"security_ge_128": all(sec[k] and sec[k]["bits"] >= 128 for k in
                                             ("log_delta_35_main_key", "log_delta_35_encapsulation_key"))}
        probe_out: dict = {
            "model": MODEL, "params": "bootparam_35_l18_stc_first_h192_d8.json",
            "generated_by": "Cheddar tools/generate_parameters.py --log-scale 35 --normal-level 18 --method continuous "
                            "--log-message-ratio 10 --max-rounding-int 15 --dense-hamming-weight 192 --dnum 8, plus "
                            "stc_first (the same command at --log-scale 40 reproduces bootparam_40_l18_stc_first_h192_d8 "
                            "exactly)",
            "security": sec,
            "adoption_rule": "adopt log Delta 35 for the headline only if both keys estimate at >= 128 bits AND it keeps "
                             "KL < 1e-6 and the exact top-5 order through all 42 layers",
        }
        probe = {k: receipt(v) for k, v in PROBE.items()}
        if all(probe.values()):
            runs = {k: {"receipt": f"receipt_{PROBE[k]}.json.gz", **single_token(v)} for k, v in probe.items()}
            a, b = runs["log_delta_40"], runs["log_delta_35"]
            rel = {k: [layer["errors_vs_pytorch_student"]["relative_l2_error"] for layer in v["stack"]["layers"]]
                   for k, v in probe.items()}
            nt = b["next_token"]
            gate |= {"kl_lt_1e-6": (nt["kl_pytorch_to_decrypted"] or 1) < 1e-6,
                     "top1": bool((nt["top1"] or {}).get("agree")),
                     "top5_same_order": bool((nt["top5"] or {}).get("same_order"))}
            probe_out |= {"same_container": True, "runs": runs, "log35_vs_log40": {
                "warm_s_per_token_ratio": b["warm_s_per_token"] / a["warm_s_per_token"],
                "bootstrap_ms_ratio": b["bootstrap_ms_mean"] / a["bootstrap_ms_mean"],
                "median_layer_rel_l2_ratio": statistics.median(
                    y / x for x, y in zip(rel["log_delta_40"], rel["log_delta_35"], strict=True)),
                "layers_worse": sum(y > x for x, y in zip(rel["log_delta_40"], rel["log_delta_35"], strict=True)),
                "layers": len(rel["log_delta_40"])}}
        else:
            probe_out["gpu_ab"] = {"status": "not run: no receipts " + ", ".join(f"receipt_{v}.json" for v in PROBE.values()),
                                   "plan": "results/ckks/halo_native_plans/probe_1xh100.json"}
            gate["precision_measured"] = False
        probe_out |= {"gate": gate, "adopt_log35": all(gate.values())}
        (RESULTS / "log35_probe_summary.json").write_text(json.dumps(probe_out, indent=1) + "\n")
        out["log35_probe"] = {"file": "log35_probe_summary.json", "adopt_log35": probe_out["adopt_log35"],
                              "gate": gate, **probe_out.get("log35_vs_log40", {})}
    path = RESULTS / "halo_native_ckks_summary.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "model"}, indent=1)[:6000])
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
