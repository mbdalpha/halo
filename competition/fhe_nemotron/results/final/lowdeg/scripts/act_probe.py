"""Where degree 15/31 activations lose accuracy, per ReLU^2 and SiLU site, on the inputs each one sees in judged mode
(the circuit calibrated downstream of itself, alpha 1, encrypted positions of the corpus calib rows).

Per site: the largest |x|, its rms and tail quantiles, how many tokens and channels exceed |x| = 8/16/25, and the
least-squares fit's relative output error rms(p(x) - f(x)) / rms(f(x)) at degree 15/31/63/127 for domain margins
0.25/1/3, on held-out samples. ReLU^2 is also fitted after per-neuron power-of-two equalization (up_proj row j times
2^-k_j, down_proj column j times 2^2k_j: bit-exact in bf16 and free under CKKS), which leaves only each neuron's own
spread for the polynomial.

    python act_probe.py --model <ckpt or repo> [--revision <rev>] --spec <CalibrationSpec> --corpus <repo@rev> --out <json>
"""

import argparse
import json
import math

import torch

from competition.fhe_nemotron.poly_ops import PolyReLU2, _PolyElementwiseAct
from competition.fhe_nemotron.schema import _np_relu2, _np_silu
from competition.fhe_nemotron.seq_calibrate import (
    CalibrationSpec,
    calibrate_circuit,
    calibration_rows,
    eval_cheb,
    lsq_chebyshev,
)

DEGREES = (15, 31, 63, 127)
MARGINS = (0.25, 1.0, 3.0)
FIT_SAMPLES = 1 << 18
THRESHOLDS = (8.0, 16.0, 25.0)


def fit_error(fn, x_fit: torch.Tensor, x_test: torch.Tensor, amax: float, deg: int, margin: float,
              out_scale: torch.Tensor | None = None, ref_rms: float | None = None) -> float:
    """Relative rms output error on ``x_test`` of the least-squares fit on ``x_fit`` (domain ``amax (1 + margin)``);
    ``out_scale`` multiplies both outputs (per-neuron equalization), ``ref_rms`` is the rms of the exact output."""
    bound = amax * (1.0 + margin)
    coeffs = lsq_chebyshev(fn, x_fit, bound, deg)
    exact = torch.as_tensor(fn(x_test.double().cpu().numpy()), device=x_test.device)
    err = eval_cheb(x_test, bound, coeffs) - exact
    if out_scale is not None:
        err = err * out_scale
        exact = exact * out_scale
    ref = ref_rms if ref_rms is not None else float(exact.square().mean().sqrt())
    return float(err.square().mean().sqrt()) / max(ref, 1e-30)


def site_stats(x: torch.Tensor, relu2: bool, gen: torch.Generator) -> dict:
    """``x``: [N tokens, C channels] encrypted-position inputs of one activation."""
    fn = _np_relu2 if relu2 else _np_silu
    x = x.float()
    n, c = x.shape
    a = x.abs()
    amax = float(a.max())
    rms = float(x.square().mean().sqrt())
    flat = a.reshape(-1)
    idx = torch.randint(0, flat.numel(), (1 << 22,), device=x.device, generator=gen)
    q = [float(v) for v in flat[idx].quantile(torch.tensor([0.99, 0.999, 0.9999], device=x.device))]
    tok_max = a.amax(1)
    ch_max = a.amax(0)
    rec = {"tokens": n, "channels": c, "abs_max": amax, "rms": rms, "crest": amax / max(rms, 1e-30),
           "abs_q99_q999_q9999": q,
           "tokens_over": {str(t): float((tok_max > t).float().mean()) for t in THRESHOLDS},
           "channels_over": {str(t): int((ch_max > t).sum()) for t in THRESHOLDS},
           "channel_max_q50_q90_q99": [float(v) for v in ch_max.quantile(torch.tensor([0.5, 0.9, 0.99], device=x.device))]}
    pick = torch.randint(0, x.numel(), (2 * FIT_SAMPLES,), device=x.device, generator=gen)
    vals = x.reshape(-1)[pick]
    fit, test = vals[:FIT_SAMPLES], vals[FIT_SAMPLES:]
    rec["rel_err"] = {f"d{d}_m{m:g}": fit_error(fn, fit, test, amax, d, m) for d in DEGREES for m in MARGINS}
    if relu2:
        # Per-neuron power-of-two scale s_j >= max_t |x_tj|: the polynomial sees t = x / s_j, the output is s_j^2 p(t).
        s = torch.exp2(torch.ceil(torch.log2(ch_max.clamp_min(1e-12))))
        ch = pick % c
        t = vals / s[ch]
        ref = float(torch.as_tensor(fn(test.double().cpu().numpy())).square().mean().sqrt())
        t_amax = float((a / s).max())
        rec["equalized"] = {"t_rms": float(t.square().mean().sqrt()), "t_abs_max": t_amax,
                            "crest": t_amax / max(float(t.square().mean().sqrt()), 1e-30)}
        rec["equalized"]["rel_err"] = {
            f"d{d}_m{m:g}": fit_error(fn, t[:FIT_SAMPLES], t[FIT_SAMPLES:], t_amax, d, m,
                                      out_scale=s[ch[FIT_SAMPLES:]].double().square(), ref_rms=ref)
            for d in DEGREES for m in MARGINS}
    return rec


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default="")
    p.add_argument("--spec", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--calib-rows", type=int, default=128)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision or None)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision or None, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    ids, mask = calibration_rows(tok, corpus=args.corpus, corpus_rows=args.calib_rows)
    ctrl, _ = calibrate_circuit(model, CalibrationSpec.parse(args.spec), ids, mask)
    ctrl.set_alpha(1.0, exact_ops=ctrl.config.exact_ops)
    names = {id(m): n for n, m in model.named_modules()}
    gen = torch.Generator(device="cuda").manual_seed(0)
    valid = mask.bool()
    out: dict[str, dict] = {}

    def hook(mod, args_, kwargs):
        x = args_[0] if args_ else kwargs["x"]
        plain = None if mod.prefix is None else mod.prefix.mask
        keep = valid if plain is None or plain.shape != valid.shape else valid & ~plain
        name = names[id(mod)]
        out[f"{name.split('.')[2]}.{name.rsplit('.', 1)[-1]}"] = site_stats(x[keep], isinstance(mod, PolyReLU2), gen)

    handles = [m.register_forward_pre_hook(hook, with_kwargs=True)
               for m in model.modules() if isinstance(m, _PolyElementwiseAct)]
    with torch.no_grad():
        model.base_model(input_ids=ids, attention_mask=mask, use_cache=False)
    for h in handles:
        h.remove()
    report = {"model": args.model, "revision": args.revision, "spec": args.spec, "corpus": args.corpus,
              "tokens": int(mask.sum()), "degrees": DEGREES, "margins": MARGINS, "sites": out}
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for name, rec in out.items():
        e = rec["rel_err"]
        line = {"site": name, "abs_max": round(rec["abs_max"], 2), "crest": round(rec["crest"], 1),
                "q9999": round(rec["abs_q99_q999_q9999"][2], 2), "d31_m0.25": e["d31_m0.25"], "d31_m1": e["d31_m1"],
                "d127_m3": e["d127_m3"]}
        if "equalized" in rec:
            line |= {"eq_crest": round(rec["equalized"]["crest"], 1), "eq_d31_m0.25": rec["equalized"]["rel_err"]["d31_m0.25"]}
        print(json.dumps({k: (float(f"{v:.3g}") if isinstance(v, float) and not math.isnan(v) else v)
                          for k, v in line.items()}), flush=True)


if __name__ == "__main__":
    main()
