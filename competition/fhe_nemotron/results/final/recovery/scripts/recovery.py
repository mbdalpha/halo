"""IFEval recovery by weight arithmetic: linear soups of the trained model with the base model, other checkpoints, and
combinations ``trained + s * (x - trained) + t * (base - trained)`` with a second checkpoint ``x``.

    python recovery.py screen --trained <ckpt dir> --out <dir> --p1 <spec> [light:]soup:0.2 [light:]ckpt:<dir> \\
        [light:]combo:<x dir>:<s>:<t> ...
    python recovery.py soup --trained <ckpt dir> [--x <dir> --s 2] [--t 0.2] --out <dir>

``screen`` loads the trained checkpoint once on eval_fhe's load path, keeps its weights and the base model's on the
CPU, and for each candidate writes the candidate's weights into the loaded model, then scores
- stock ops: IFEval on the union of eval_fhe seeds 0-2's slices (246 items, every item once), ARC-Challenge and
  WikiText-103 at seed 0;
- the P1 circuit calibrated downstream of the candidate (``--p1``, ``--calib-rows`` rows of the corpus calib split, as
  ``results/full/scripts/recal.sh``), judged as eval_fhe judges it: ARC-Challenge and WikiText-103 at seed 0, and IFEval
  at seed 0 when the stock IFEval union scores at least ``--p1-ifeval-min``.
With ``--heldout`` the same generate also scores every other gradable IFEval item (``ifeval_heldout``: items no
check #4 seed draws and no earlier screen scored). A ``light:`` candidate skips both IFEval runs; a ``ref:`` candidate
(a reference such as base, ``ref:soup:1``) runs only stock IFEval. One JSON and one responses file per candidate land
in ``--out`` as each finishes. ``soup:t`` is ``(1 - t) * trained + t * base`` and ``combo:x:s:t`` the combination
above, per tensor in fp32, rounded once to bf16 (``s`` > 1 extrapolates the update from ``trained`` to ``x``).

``soup`` writes such a combination as a checkpoint directory with ``save_pretrained`` (as training saved its checkpoints), plus
the trained checkpoint's tokenizer and chat template (its circuit file is not copied; calibrate the soup on itself), and
fails unless the directory reloads as exactly the combination's tensors.

Weights are handled as module state dicts (``model.*`` names); the safetensors files name them ``backbone.*``, and
transformers maps between the two on load and save.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

from competition.fhe_nemotron import eval_fhe as E
from competition.fhe_nemotron.patch_student import install_fhe_circuit
from competition.fhe_nemotron.schema import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    FHECircuitConfig,
    compute_ckks_budget,
)
from competition.fhe_nemotron.seq_calibrate import CalibrationSpec, calibrate_circuit, calibration_rows

IFEVAL_SEEDS = (0, 1, 2)


def load_cpu(model_id: str, revision: str | None) -> torch.nn.Module:
    return AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16)


def cpu_weights(model_id: str, revision: str | None) -> dict[str, torch.Tensor]:
    return dict(load_cpu(model_id, revision).state_dict())


def combine(trained: torch.Tensor, base: torch.Tensor, t: float, x: torch.Tensor | None, s: float,
            device: torch.device | str) -> torch.Tensor:
    """``trained + s * (x - trained) + t * (base - trained)`` in fp32, rounded once to the trained dtype."""
    if x is not None and s == 1 and not t:
        return x.to(device)
    if (x is None or not s) and t == 1:
        return base.to(device)
    if (x is None or not s) and not t or not trained.is_floating_point():
        return trained.to(device)
    w = trained.to(device, torch.float32)
    out = w.clone()
    if x is not None and s:
        out.add_(x.to(device, torch.float32) - w, alpha=s)
    if t:
        out.add_(base.to(device, torch.float32) - w, alpha=t)
    return out.to(trained.dtype)


@torch.no_grad()
def write_weights(model: torch.nn.Module, trained: dict[str, torch.Tensor], base: dict[str, torch.Tensor], t: float,
                  x: dict[str, torch.Tensor] | None = None, s: float = 0.0):
    """Write ``combine`` of the state dicts into the model, tensor by tensor under the same names. A storage shared by
    several names (tied embeddings) is written once, so ``trained`` may be the model's own tensors."""
    sd = model.state_dict()
    for other in (trained, base, x or trained):
        if set(other) != set(sd):
            raise KeyError(f"state dicts do not match the model: {sorted(set(other) ^ set(sd))[:4]}")
    written = set()
    for k, dst in sd.items():
        if dst.data_ptr() not in written:
            written.add(dst.data_ptr())
            dst.copy_(combine(trained[k], base[k], t, None if x is None else x[k], s, dst.device))


def ifeval_union() -> E.Task:
    items, seen = [], set()
    for seed in IFEVAL_SEEDS:
        for it in E.load_hub_task("ifeval", E.IFEVAL, seed, None).items:
            if it.id not in seen:
                seen.add(it.id)
                items.append(it)
    return E.Task("ifeval", items, {"seeds": list(IFEVAL_SEEDS), "n": len(items)})


def ifeval_with_heldout(union: E.Task) -> E.Task:
    """The union followed by every other IFEval item eval_fhe can grade (the held-out items no seed 0-2 slice draws),
    named and parsed as ``eval_fhe.load_hub_task`` names and parses them."""
    spec = E.IFEVAL
    ds = load_dataset(spec.repo, spec.config, split=spec.split, revision=spec.revision)
    eligible = [i for i in range(len(ds)) if not E.IFEVAL_UNGRADABLE & set(ds[i]["instruction_id_list"])]
    seen = {it.id for it in union.items}
    heldout = [E.parse_row(ds[i], f"ifeval:{i}", "ifeval") for i in eligible if f"ifeval:{i}" not in seen]
    return E.Task("ifeval", union.items + heldout, {"union": len(union.items), "heldout": len(heldout),
                                                     "eligible": len(eligible), "rows": len(ds)})


def ifeval_split(summary: dict, records: list[dict], union_ids: set[str]) -> None:
    """Replace ``summary["ifeval"]`` (over union + held-out) with the union's numbers and add ``ifeval_heldout``."""
    for key, keep in (("ifeval", True), ("ifeval_heldout", False)):
        recs = [r for r in records if r["task"] == "ifeval" and (r["id"] in union_ids) == keep]
        followed = [f for r in recs for f in r["instructions_followed"]]
        summary[key] = {"n": len(recs), "acc": E._pct(sum(r["passed"] for r in recs), len(recs)),
                        "instruction_level_acc": E._pct(sum(followed), len(followed)),
                        "nonfinite_items": sum(r["nonfinite_logits"] for r in recs)}


def score(model, tok, tasks, settings, controller=None) -> tuple[dict, list[dict]]:
    summaries, records = {}, []
    for task in tasks:
        start = time.perf_counter()
        summary, task_records, _ = E.score_task(model, tok, task, settings, controller)
        summaries[task.name] = {**summary, "wall_time_s": round(time.perf_counter() - start, 1)}
        records += task_records
        print(json.dumps({task.name: {k: v for k, v in summaries[task.name].items() if k != "by_group"}}), flush=True)
    return summaries, records


def score_judged(model, tok, tasks, settings, circuit: Path) -> tuple[dict, list[dict]]:
    """eval_fhe.score_under_circuit's install (alpha 1, eval mode, no clamp) around ``score``."""
    cfg = FHECircuitConfig.load(circuit)
    device = E._device(model)
    ctrl = install_fhe_circuit(model, cfg)
    try:
        ctrl.set_alpha(1.0)
        model.to(device).eval()
        return score(model, tok, tasks, settings, ctrl)
    finally:
        ctrl.unwrap_fhe_circuit()


def passes(records: list[dict], task: str) -> dict[str, bool]:
    return {r["id"]: bool(r["passed"]) for r in records if r["task"] == task}


def screen(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = E.ScoreSettings(batch_size=args.batch_size)
    model, tok = E.load_model(args.trained, None)
    trained = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    base = cpu_weights(DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION)
    union, arc = ifeval_union(), E.load_hub_task("arc_challenge", E.ARC_CHALLENGE, 0, None)
    union_ids = {it.id for it in union.items}
    ifeval = ifeval_with_heldout(union) if args.heldout else union
    ifeval0 = E.load_hub_task("ifeval", E.IFEVAL, 0, None)
    wiki = E.load_wikitext_task(tok, 0, settings.ppl_window, None)
    calib_ids, calib_mask = calibration_rows(tok, corpus=args.corpus, corpus_rows=args.calib_rows)
    spec = CalibrationSpec.parse(args.p1)
    print(json.dumps({"ifeval": ifeval.provenance, "calib_rows": int(calib_ids.shape[0]),
                      "calib_tokens": int(calib_mask.sum())}), flush=True)

    others: dict[str, dict[str, torch.Tensor]] = {}
    for cand in args.candidates:
        prefix, _, rest = cand.partition(":")
        light, ref = prefix == "light", prefix == "ref"
        kind, _, arg = (rest if light or ref else cand).partition(":")
        start = time.perf_counter()
        if kind == "soup":
            name = f"soup{arg}"
            write_weights(model, trained, base, float(arg))
        elif kind in ("ckpt", "combo"):
            path, s, t = (arg, "1", "0") if kind == "ckpt" else arg.rsplit(":", 2)
            name = f"ckpt-{Path(path).name}" if kind == "ckpt" else f"combo-{Path(path).parent.name}-s{s}-t{t}"
            if path not in others:
                others[path] = cpu_weights(path, None)
            write_weights(model, trained, base, float(t), others[path], float(s))
        else:
            raise ValueError(f"unknown candidate {cand!r}")
        name = f"ref-{name}" if ref else name
        model.eval()
        print(json.dumps({"candidate": name, "light": light, "ref": ref}), flush=True)
        tasks = [arc, wiki] if light else [ifeval] if ref else [ifeval, arc, wiki]
        stock, stock_records = score(model, tok, tasks, settings)
        if args.heldout and not light:
            ifeval_split(stock, stock_records, union_ids)
        if ref:
            report = {"candidate": cand, "name": name, "batch_size": settings.batch_size, "stock": stock,
                      "ifeval_union_pass": passes([r for r in stock_records if r["id"] in union_ids], "ifeval"),
                      "ifeval_heldout_pass": passes([r for r in stock_records if r["id"] not in union_ids], "ifeval"),
                      "wall_s": round(time.perf_counter() - start, 1)}
            (out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
            with gzip.open(out / f"{name}.responses.jsonl.gz", "wt") as f:
                f.writelines(json.dumps({"mode": "plaintext", **r}, default=str) + "\n" for r in stock_records)
            print(json.dumps({"done": name, **{k: v["acc"] for k, v in stock.items()}}), flush=True)
            continue

        calib_start = time.perf_counter()
        ctrl, _ = calibrate_circuit(model, spec, calib_ids, calib_mask)
        circuit = out / f"{name}_p1.json"
        ctrl.config.save(circuit)
        ctrl.unwrap_fhe_circuit()
        calib_s = round(time.perf_counter() - calib_start, 1)
        budget = compute_ckks_budget(FHECircuitConfig.load(circuit))
        run_ifeval = not light and stock["ifeval"]["acc"] >= args.p1_ifeval_min
        p1, p1_records = score_judged(model, tok, [arc, wiki, ifeval0] if run_ifeval else [arc, wiki], settings, circuit)

        report = {
            "candidate": cand, "name": name, "batch_size": settings.batch_size,
            "stock": stock, "p1": p1, "p1_spec": args.p1, "calib_rows": int(calib_ids.shape[0]), "calib_s": calib_s,
            "p1_total_ckks_levels": budget["total_ckks_levels"],
            "ifeval_union_pass": passes([r for r in stock_records if r["id"] in union_ids], "ifeval"),
            "ifeval_heldout_pass": passes([r for r in stock_records if r["id"] not in union_ids], "ifeval"),
            "p1_ifeval_s0_pass": passes(p1_records, "ifeval"),
            "wall_s": round(time.perf_counter() - start, 1),
        }
        (out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
        with gzip.open(out / f"{name}.responses.jsonl.gz", "wt") as f:
            for mode, recs in (("plaintext", stock_records), ("fhe", p1_records)):
                f.writelines(json.dumps({"mode": mode, **r}, default=str) + "\n" for r in recs)
        print(json.dumps({"done": name, "stock_ifeval_union": stock.get("ifeval", {}).get("acc"),
                          "stock_ifeval_heldout": stock.get("ifeval_heldout", {}).get("acc"),
                          "stock_arc": stock["arc_challenge"]["acc"], "stock_ppl": stock["wikitext103"]["ppl"],
                          "p1_arc": p1["arc_challenge"]["acc"], "p1_ppl": p1["wikitext103"]["ppl"],
                          "p1_nonfinite_windows": p1["wikitext103"]["ppl_nonfinite_windows"],
                          "p1_ifeval_s0": p1.get("ifeval", {}).get("acc"), "wall_s": report["wall_s"]}), flush=True)


def soup(args: argparse.Namespace) -> None:
    src, out = Path(args.trained), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_cpu(str(src), None)
    x = cpu_weights(args.x, None) if args.x else None
    write_weights(model, dict(model.state_dict()), cpu_weights(DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION), args.t,
                  x, args.s)
    model.save_pretrained(out)
    saved, combined = load_cpu(str(out), None).state_dict(), model.state_dict()
    if set(saved) != set(combined) or any(not torch.equal(saved[k], v) for k, v in combined.items()):
        raise SystemExit(f"{out} does not reload as the combination")
    for f in src.iterdir():
        if f.is_file() and f.name != "fhe_circuit_config.json" and not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
    recipe = {"trained": str(src), "x": args.x, "s": args.s, "base": DEFAULT_BASE_MODEL,
              "base_revision": DEFAULT_BASE_REVISION, "t": args.t,
              "formula": "bf16(fp32(trained + s * (x - trained) + t * (base - trained)))"}
    (out / "soup.json").write_text(json.dumps(recipe) + "\n")
    print(json.dumps({**recipe, "out": str(out), "files": sorted(p.name for p in out.iterdir())}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--trained", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--p1", required=True, help="CalibrationSpec of the P1 circuit")
    s.add_argument("--corpus", required=True)
    s.add_argument("--calib-rows", type=int, default=128)
    s.add_argument("--batch-size", type=int, default=128)
    s.add_argument("--p1-ifeval-min", type=float, default=82.0)
    s.add_argument("--heldout", action="store_true",
                   help="also score stock IFEval on every gradable item outside the seed 0-2 union (one generate)")
    s.add_argument("candidates", nargs="+")
    p = sub.add_parser("soup")
    p.add_argument("--trained", required=True)
    p.add_argument("--t", type=float, default=0.0)
    p.add_argument("--x", help="a second checkpoint to move toward (or past) by --s")
    p.add_argument("--s", type=float, default=0.0)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    {"screen": screen, "soup": soup}[args.cmd](args)


if __name__ == "__main__":
    main()
