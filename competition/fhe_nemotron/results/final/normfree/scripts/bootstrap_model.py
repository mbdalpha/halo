"""Bootstraps and 8x H100 latency a static norm family removes, modeled from a measured 42-layer P3 receipt.

    python bootstrap_model.py results/ckks/receipt_cheddar_overnight_8xh100_42l_d8.json > normfree_bootstrap_model.json

A soft norm (degree-15 series + 1 Newton step) needs more levels than the residual stream arrives with, so the receipt
refreshes every block input after layer 0 (sites ``mamba:input``, ``mlp:input``, ``attention:token0:input``) and the
gated product before each Mamba group norm (``mamba:gated``, a corrected refresh: two bootstraps). A static norm is a
plaintext scale folded into the next projection: no level, so those sites and the norm's own ciphertext work go.
Saved time per site is the site's measured refresh time plus the norm's measured work in its phase (phase time less
its bootstraps, matvecs and transfers, which stay). The model assumes the rest of the token is unchanged; it is not a
measurement. Mamba's SSM state refresh serves ``gated levels_left + 1`` tokens (10 here); without the gated refresh
the WS5 audit (2026-12-11) puts it at 6, which the ``with_refresh`` figures include.
"""

from __future__ import annotations

import json
import re
import statistics
import sys

PRE_NORM_SITES = {"mamba": "mamba:input", "mlp": "mlp:input", "attention": "attention:token0:input"}
GROUP_SITE = "mamba:gated"
# the phase holding each block type's pre-norm ciphertext work
NORM_PHASE = {"mamba": "norm_in_proj", "mlp": "norm", "attention": "project"}
GATED_TOKENS_PER_STATE_REFRESH = 6  # WS5 bootstrap audit, 2026-12-11 (inferred, not measured)


def _site(refresh: dict) -> str:
    return re.sub(r"^(auto:)?stack_layer\d+_", r"\1", refresh["site"])


def _work_ms(phases: dict, phase: str) -> float:
    """A phase's time less its bootstraps, matvecs and transfers; for attention's project phase (input refresh, norm,
    q|k|v matvec, q|k|v refresh) the q|k|v refresh is a bootstrap too, so all of the remainder is the norm's."""
    ops = phases[f"{phase}_ops"]
    return max(0.0, phases[f"{phase}_ms"] - ops["bootstrap_ms"] - ops["matvec_ms"] - ops["transfer_ms"])


SCENARIOS = {  # name -> (families made static, layers that keep their norms soft)
    "attention": (("attention",), ()), "mlp": (("mlp",), ()), "mamba": (("mamba",), ()),
    "pre_norms": (("attention", "mlp", "mamba"), ()), "group": (("group",), ()),
    "group_keep_soft_0": (("group",), (0,)),
    "pre_norms+group": (("attention", "mlp", "mamba", "group"), ()),
}


def model(receipt: dict) -> dict:
    stack = receipt["stack"]
    layers = stack["layers"]
    online_s = stack["online_total_s"]
    refresh = stack["state_refresh"]
    tokens_per_refresh = None
    sites = []  # one per refresh a static norm removes
    for idx, layer in enumerate(layers):
        online = layer["gpu"]["online"]
        block = layer.get("block_type") or layer.get("kind")
        phases = online["phases"]
        for r in online["refreshes"]:
            site = _site(r)
            if site == PRE_NORM_SITES.get(block):
                family, work = block, _work_ms(phases, NORM_PHASE[block])
            elif site == GROUP_SITE:
                family, work = "group", _work_ms(phases, "out")
                tokens_per_refresh = r["levels_left_before"] + 1
            else:
                continue
            sites.append({"family": family, "layer": idx, "bootstraps": 2 if r.get("corrected") else 1,
                          "refresh_ms": r["ms"], "norm_work_ms": work})
    removed: dict[str, dict] = {}
    for site in sites:
        rec = removed.setdefault(site["family"], {"layers": [], "bootstraps": 0, "refresh_ms": 0.0, "norm_work_ms": 0.0})
        rec["layers"].append(site["layer"])
        for key in ("bootstraps", "refresh_ms", "norm_work_ms"):
            rec[key] += site[key]
    for rec in removed.values():
        rec["saved_s"] = round((rec["refresh_ms"] + rec["norm_work_ms"]) / 1000, 4)
        rec["refresh_ms"] = round(rec["refresh_ms"], 1)
        rec["norm_work_ms"] = round(rec["norm_work_ms"], 1)
    all_boot = stack["bootstraps"]
    # each Mamba layer's state refresh costs an equal share and serves its own number of tokens
    share = refresh["total_s"] / refresh["layers"]
    mamba_layers = removed["group"]["layers"]
    scenarios = {}
    for name, (families, keep) in SCENARIOS.items():
        hit = [s for s in sites if s["family"] in families and s["layer"] not in keep]
        saved = sum(s["refresh_ms"] + s["norm_work_ms"] for s in hit) / 1000
        static_group = {s["layer"] for s in hit if s["family"] == "group"}
        refresh_s = sum(share / (GATED_TOKENS_PER_STATE_REFRESH if layer in static_group else tokens_per_refresh)
                        for layer in mamba_layers)
        scenarios[name] = {
            "bootstraps_removed": sum(s["bootstraps"] for s in hit),
            "bootstraps": all_boot - sum(s["bootstraps"] for s in hit),
            "online_s_per_token": round(online_s - saved, 3),
            "with_refresh_s_per_token": round(online_s - saved + refresh_s, 3),
        }
    bootstrap_ms = [r["ms"] for layer in layers for r in layer["gpu"]["online"]["refreshes"] if not r.get("corrected")]
    return {
        "receipt": {"bootstraps": all_boot, "online_s_per_token": round(online_s, 3),
                    "with_refresh_s_per_token": round(online_s + refresh["total_s"] / tokens_per_refresh, 3),
                    "state_refresh_s": round(refresh["total_s"], 3), "state_refresh_tokens": tokens_per_refresh,
                    "median_refresh_ms": round(statistics.median(bootstrap_ms), 2)},
        "removed_by_family": removed,
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        print(json.dumps(model(json.load(f)), indent=1))
