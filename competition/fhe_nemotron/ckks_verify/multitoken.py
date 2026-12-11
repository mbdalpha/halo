"""Multi-token encrypted generation: the prompt probe, the fixtures and PyTorch trajectory, and the client.

    python ckks_verify/multitoken.py probe --prompt "..." [--prompt "..."]
    python ckks_verify/multitoken.py export --prompt "..." --steps 24 --out-dir /fix/mt/<tag>
    python ckks_verify/multitoken.py drive --binary <ws5_gpu_verify> --fixtures-dir /fix/mt/<tag> --out-dir <dir> \
        --tag <tag> [--gpus 8] [--verifier-args "..."]

``probe`` prints the stock model's and the P3 circuit student's greedy answers to chat prompts (HF generate).

``export`` writes the 42-layer P3 stack fixtures of the prompt's last token (as export_ckks_blocks --stack
--attn-decode --student-context --compact-weights writes them), and the PyTorch chain's own greedy trajectory from
there: step t runs every layer as the fixtures compute it (_export_mamba, _export_attention, _export_mlp: Mamba's
polynomial single-token step, attention's decode row), on the earlier positions' inputs (the circuit student's own
hidden states for the prompt, the chain's for the tokens it generated), so each layer's carried state is the one the
encrypted run carries. Each refresh site's bound is the largest over the trajectory's steps (step 0's alone sets the
ranges of a single-token receipt). Beside the fixtures: ``trajectory.json`` (tokens, top-10s, generated texts),
``chain_hidden.npy`` (each step's layer-41 output), ``chain_logits.npy``, ``embedding.bf16`` (the embedding table, the
client's lookup) and ``tokenizer/``. ``--force-tokens`` runs the chain on given tokens instead (a reference along an
encrypted run that left the chain's trajectory) and writes only the trajectory files.

``drive`` is the client of ws5_gpu_verify --decode-steps: per step it reads the decrypted layer-41 output, applies
the circuit's polynomial final norm and lm_head in float64, takes the top-1 token and sends its embedding (the next
step's layer-0 input) back, until <|im_end|> or the step limit. Then it writes receipt_<tag>.json: every step's
decrypted and PyTorch tokens, top-5, KL and layer-41 rel L2 against the chain at the same step, and times.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

MODEL = "mbdalpha/nemotron-3-nano-4b-fhe"
REVISION = "028bf61efe95ac2543b7d01eaa7e7c9d4381da48"
EOS = "<|im_end|>"


def _chat_ids(tok: Any, user: str) -> list[int]:
    """The chat prompt as eval_fhe builds it (no thinking)."""
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def _greedy(model: Any, ids: list[int], steps: int, eos: int) -> tuple[list[int], Any]:
    """Greedy tokens (HF generate) and the first step's logits."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        out = model.generate(torch.tensor([ids]), max_new_tokens=steps, do_sample=False, eos_token_id=[eos],
                             pad_token_id=eos, output_scores=True, return_dict_in_generate=True)
    return out.sequences[0, len(ids):].tolist(), out.scores[0][0].float()


def _load(fhe_config: Path) -> tuple[Any, Any, Any, Any]:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from competition.fhe_nemotron.export_ckks_blocks import load_stock_model  # noqa: PLC0415
    from competition.fhe_nemotron.schema import FHECircuitConfig  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = load_stock_model(MODEL, REVISION, tiny=False)
    cfg = FHECircuitConfig.load(fhe_config)
    if cfg.poly_alpha != 1.0 or cfg.exact_ops:
        raise SystemExit("the encrypted circuit is the alpha=1 all-polynomial student (P3: no exact op)")
    return tok, model, cfg, tok.convert_tokens_to_ids(EOS)


def _student(model: Any, cfg: Any) -> Any:
    from competition.fhe_nemotron.patch_student import install_fhe_circuit  # noqa: PLC0415

    student = copy.deepcopy(model)
    install_fhe_circuit(student, cfg)
    return student.eval()


def probe(a: argparse.Namespace) -> None:
    tok, model, cfg, eos = _load(a.fhe_config)
    student = _student(model, cfg)
    for user in a.prompt:
        ids = _chat_ids(tok, user)
        stock, _ = _greedy(model, ids, a.steps, eos)
        p3, _ = _greedy(student, ids, a.steps, eos)
        print(json.dumps({"prompt": user, "prompt_tokens": len(ids), "stock_tokens": len(stock),
                          "stock": tok.decode(stock), "p3_tokens": len(p3), "p3": tok.decode(p3),
                          "same": stock == p3, "p3_ends": bool(p3) and p3[-1] == eos}), flush=True)


def _merge(a: Any, b: Any) -> Any:
    """The larger bound, element by element for per-group lists."""
    if a is None:
        return b
    if isinstance(a, list):
        return [_merge(x, y) for x, y in zip(a, b, strict=True)]
    if isinstance(a, dict):
        return {k: _merge(a.get(k), b[k]) for k in b}
    return max(float(a), float(b))


def _chain(model: Any, cfg: Any, hidden: dict[int, Any], prompt_len: int, steps: int, eos: int,
           forced: list[int] | None) -> dict[str, Any]:
    """The PyTorch chain's trajectory (module docstring): per step the layer-41 output, logits and token, every
    layer's refresh bounds merged over the steps, and step 0's fixture exports."""
    import torch  # noqa: PLC0415

    from competition.fhe_nemotron.export_ckks_blocks import (  # noqa: PLC0415
        _export_attention,
        _export_mamba,
        _export_mlp,
        _mark_prefix,
    )
    from competition.fhe_nemotron.patch_student import get_nemotron_backbone  # noqa: PLC0415

    backbone, norm_attr = get_nemotron_backbone(model)
    final_norm, lm_head = getattr(backbone, norm_attr), model.get_output_embeddings()
    embed = model.get_input_embeddings().weight
    layers = list(range(len(backbone.layers)))
    kinds = {i: cfg.layers[str(i)].block_type for i in layers}
    generated: dict[int, list[Any]] = {i: [] for i in layers}
    bounds: dict[int, Any] = dict.fromkeys(layers)
    first: dict[int, tuple[Any, Any, Any]] = {}
    tokens, hiddens, logits_all, tops = [], [], [], []
    x = hidden[0][:, -1:]
    t0 = time.time()
    for t in range(steps):
        last = x
        for i in layers:
            layer = backbone.layers[i]
            seq = torch.cat([hidden[i][:, :-1], *generated[i], last], dim=1)
            generated[i].append(last)
            if kinds[i] == "mamba":
                meta, tensors, prov, following = _export_mamba(layer, seq, i)
            elif kinds[i] == "mlp":
                meta, tensors, prov, following = _export_mlp(layer, seq)
            else:
                meta, tensors, prov, following = _export_attention(layer, seq, 0, True, 0.1)
            bounds[i] = _merge(bounds[i], meta["refresh_bounds"])
            if t == 0:
                first[i] = (meta, tensors, prov)
            last = following[:, -1:]
        _mark_prefix(final_norm, prompt_len - 1 + t, 1)
        with torch.no_grad():
            logits = lm_head(final_norm(last))[0, 0].float()
        top = logits.topk(10)
        token = forced[t] if forced is not None else int(top.indices[0])
        tokens.append(token)
        hiddens.append(last[0, 0].double().numpy())
        logits_all.append(logits.double().numpy())
        tops.append({"ids": top.indices.tolist(), "logits": top.values.tolist()})
        print(json.dumps({"step": t, "token": token, "top5": top.indices[:5].tolist(), "s": round(time.time() - t0, 1)}),
              flush=True)
        if token == eos or (forced is not None and t + 1 == len(forced)):
            break
        x = embed[token][None, None].float()
    return {"tokens": tokens, "hidden": np.stack(hiddens), "logits": np.stack(logits_all), "tops": tops,
            "bounds": bounds, "first": first}


def export(a: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415

    from competition.fhe_nemotron.export_ckks_blocks import (  # noqa: PLC0415
        WEIGHT_TENSORS,
        _write_head,
        capture_layer_inputs,
        write_fixture,
    )
    from competition.fhe_nemotron.patch_student import install_fhe_circuit  # noqa: PLC0415

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tok, model, cfg, eos = _load(a.fhe_config)
    ids = _chat_ids(tok, a.prompt)
    forced = [int(v) for v in a.force_tokens.split(",")] if a.force_tokens else None
    t0 = time.time()
    student = _student(model, cfg)
    layers = list(range(len(cfg.layers)))
    hidden = capture_layer_inputs(student, torch.tensor([ids]), layers)
    refs: dict[str, Any] = {}
    if forced is None:
        stock_tokens, stock_logits = _greedy(model, ids, a.steps, eos)
        p3_tokens, p3_logits = _greedy(student, ids, a.steps, eos)
        refs = {"stock": stock_logits, "circuit_student": p3_logits}
    del student
    install_fhe_circuit(model, cfg)
    model.eval()
    emb = model.get_input_embeddings().weight
    if not torch.equal(emb[ids[-1]].float(), hidden[0][0, -1]):
        raise SystemExit("layer 0's input is not the embedding row of the last prompt token")
    chain = _chain(model, cfg, hidden, len(ids), len(forced) if forced else a.steps, eos, forced)
    np.save(out / "chain_hidden.npy", chain["hidden"])
    np.save(out / "chain_logits.npy", chain["logits"])
    traj: dict[str, Any] = {
        "model": MODEL, "revision": REVISION, "fhe_config": str(a.fhe_config),
        "fhe_config_sha256": hashlib.sha256(a.fhe_config.read_bytes()).hexdigest(),
        "prompt": a.prompt, "prompt_ids": ids, "prompt_text": tok.decode(ids), "eos": eos,
        "chain": {"tokens": chain["tokens"], "text": tok.decode(chain["tokens"]), "top10": chain["tops"],
                  "token_text": [tok.decode([i]) for i in chain["tokens"]], "forced": forced is not None,
                  "method": "every layer as the fixtures compute it (Mamba's polynomial single-token step from the "
                            "carried state, attention's decode row over every earlier key), fp32, on the circuit "
                            "student's own hidden states for the prompt and the chain's for its generated tokens"},
        "export_s": None,
    }
    if forced is None:
        traj["stock"] = {"tokens": stock_tokens, "text": tok.decode(stock_tokens),
                         "method": "HF generate, greedy, the trained weights with exact ops"}
        traj["circuit_student"] = {"tokens": p3_tokens, "text": tok.decode(p3_tokens),
                                   "method": "HF generate, greedy, the P3 circuit student (prefill scan, cached decode)"}
        fixtures = []
        for i in layers:
            meta, tensors, prov = chain["first"][i]
            step0 = meta["refresh_bounds"]
            meta = {"layer_index": i, "preset": cfg.preset, **meta,
                    "refresh_bounds": chain["bounds"][i], "refresh_bounds_step0": step0,
                    "refresh_bounds_source": f"largest over the PyTorch chain's {len(chain['tokens'])} decode steps"}
            name = f"stack_layer{i:02d}_{cfg.layers[str(i)].block_type}"
            fixtures.append(str(write_fixture(out, name, meta, tensors, WEIGHT_TENSORS)))
        traj["fixtures"] = fixtures
        last0 = torch.tensor(chain["hidden"][0], dtype=torch.float32)[None, None]
        _write_head(out, model, torch.tensor([ids]), last0, refs, True, MODEL, REVISION)
        bits = emb.detach().to(torch.bfloat16).view(torch.int16).numpy().astype("<i2")
        bits.tofile(out / "embedding.bf16")
        traj["embedding"] = {"file": "embedding.bf16", "shape": list(emb.shape), "dtype": "bf16 (upper half of fp32)"}
        tok.save_pretrained(out / "tokenizer")
    traj["export_s"] = time.time() - t0
    (out / "trajectory.json").write_text(json.dumps(traj, indent=1) + "\n")
    print(json.dumps({k: traj[k] for k in ("prompt", "prompt_text")} | {
        "prompt_tokens": len(ids), "chain": traj["chain"]["text"], "chain_tokens": len(chain["tokens"]),
        **({"stock": traj["stock"]["text"], "circuit_student": traj["circuit_student"]["text"]} if forced is None else {}),
        "export_s": traj["export_s"]}, indent=1))


# --------------------------------------------------------------------------------------------------------------------
# The client


class Client:
    """The client's side: the decrypted layer-41 output to logits (the circuit's final norm and lm_head, float64), and
    a token to its embedding (the next step's layer-0 input)."""

    def __init__(self, fixtures: Path) -> None:
        from competition.fhe_nemotron.verify_ckks_blocks import _load_tensor  # noqa: PLC0415

        head = json.loads((fixtures / "head.json").read_text())
        bin_path = fixtures / head["weights_file"]
        self.head = head
        self.w = _load_tensor(head, bin_path, "lm_head").astype(np.float64)
        self.gain = _load_tensor(head, bin_path, "norm_weight")
        traj = json.loads((fixtures / "trajectory.json").read_text())
        rows, d = traj["embedding"]["shape"]
        self.emb = np.memmap(fixtures / traj["embedding"]["file"], dtype="<u2", mode="r", shape=(rows, d))

    def logits(self, h: np.ndarray) -> np.ndarray:
        from competition.fhe_nemotron.verify_ckks_blocks import _head_norm  # noqa: PLC0415

        return self.w @ _head_norm(h, self.head["norm"], self.gain)

    def embedding(self, token: int) -> np.ndarray:
        return (self.emb[token].astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def drive(a: argparse.Namespace) -> int:
    fx = a.fixtures_dir
    traj = json.loads((fx / "trajectory.json").read_text())
    ref_dir = a.reference_dir or fx
    ref = json.loads((ref_dir / "trajectory.json").read_text())
    chain_hidden, chain_logits = np.load(ref_dir / "chain_hidden.npy"), np.load(ref_dir / "chain_logits.npy")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    work = a.out_dir / f"decode_{a.tag}"
    work.mkdir(parents=True, exist_ok=True)
    report_path = work / "verifier_report.json"
    log_path = a.out_dir / f"verifier_{a.tag}.log"
    steps = a.steps
    cmd = [str(a.binary), "--mode", "stack", "--fixtures", ",".join(traj["fixtures"]), "--out", str(report_path),
           "--decrypted-dir", str(work), "--decode-dir", str(work), "--decode-steps", str(steps),
           "--preset", "slim", "--correct-sites", "gated,cubic", "--cache-gb", "0", "--reserve-gb", str(a.reserve_gb),
           *(["--gpus", str(a.gpus)] if a.gpus > 1 else []), *shlex.split(a.verifier_args)]
    t_launch = time.time()
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        client = Client(fx)  # loads lm_head while the verifier sets up
        eos = traj["eos"]
        rows, tokens, t_first = [], [], None
        assert proc.stdout is not None and proc.stdin is not None
        for line in proc.stdout:
            if not line.startswith("[decode] step "):
                log.write(f"[stdout] {line}")
                continue
            t_seen = time.time()
            t_first = t_first or t_seen
            _, _, t, path = line.split()
            t = int(t)
            h = np.fromfile(path, dtype="<f8")
            z = client.logits(h)
            top = [int(i) for i in np.argsort(-z)[:5]]
            token = top[0]
            tokens.append(token)
            done = token == eos or t + 1 >= steps
            if done:
                proc.stdin.write("stop\n")
            else:
                nxt = work / f"step{t + 1:02d}.input.f64"
                client.embedding(token).astype("<f8").tofile(nxt)
                proc.stdin.write(f"next {nxt}\n")
            proc.stdin.flush()
            rows.append({"step": t, "h": h, "logits": z, "top5": top, "client_s": time.time() - t_seen,
                         "announced_at_s": t_seen - t_launch})
            print(f"[client] step {t}: {token} {top} client {time.time() - t_seen:.2f} s", flush=True)
            if done:
                break
        proc.stdin.close()
        code = proc.wait()
    report = json.loads(report_path.read_text()) if report_path.exists() else {"ok": False, "error": "no report"}
    if code != 0 or not report.get("ok"):
        print(log_path.read_text()[-6000:], file=sys.stderr)
        raise SystemExit(f"verifier failed ({code}): {report.get('error')}")
    receipt = _receipt(a, cmd, traj, ref, chain_hidden, chain_logits, client, rows, report)
    (a.out_dir / f"receipt_{a.tag}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    s = receipt["summary"]
    print(json.dumps(s, indent=1))
    return 0


def _receipt(a: argparse.Namespace, cmd: list[str], traj: dict[str, Any], ref: dict[str, Any], chain_hidden: np.ndarray,
             chain_logits: np.ndarray, client: Client, rows: list[dict[str, Any]], report: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(str(a.fixtures_dir / "tokenizer"))
    run = report["runs"][0]
    server = {s["step"]: s for s in run["decode"]}
    ref_tokens = ref["chain"]["tokens"]
    table, prefix_same = [], True
    for r in rows:
        t = r["step"]
        sv = server[t]
        dec_top5 = r["top5"]
        entry: dict[str, Any] = {
            "step": t, "decrypted_token_id": dec_top5[0], "decrypted_token": tok.decode([dec_top5[0]]),
            "decrypted_top5": dec_top5, "decrypted_top5_tokens": [tok.decode([i]) for i in dec_top5],
            "state_refreshed": sv["state_refreshed"], "state_levels_left": sv["state_levels_left"],
            "server_s": sv["server_ms"] / 1000, "eval_s": sv["eval_ms"] / 1000,
            "state_refresh_s": sv["state_refresh_ms"] / 1000, "decrypt_s": sv["decrypt_ms"] / 1000,
            "state_s": sv["state_ms"] / 1000, "next_input_encrypt_s": sv.get("next_input_encrypt_ms", 0) / 1000,
            "client_head_s": r["client_s"], "bootstraps": sv["bootstraps"],
            "state_refresh_bootstraps": sv["state_refresh_bootstraps"],
        }
        entry["step_wall_s"] = (entry["server_s"] - (entry["state_s"] if t == 0 else 0) + entry["client_head_s"]
                                + entry["next_input_encrypt_s"])
        if t < len(ref_tokens) and prefix_same:
            zr = client.logits(chain_hidden[t])
            ref_top5 = [int(i) for i in np.argsort(-zr)[:5]]
            p, q = _softmax(zr), _softmax(r["logits"])
            entry |= {
                "pytorch_p3_token_id": ref_top5[0], "pytorch_p3_token": tok.decode([ref_top5[0]]),
                "pytorch_p3_top5": ref_top5, "top1_agree": dec_top5[0] == ref_top5[0],
                "top5_same_order": dec_top5 == ref_top5,
                "kl_div": float(np.sum(p * (np.log(p + 1e-300) - np.log(q + 1e-300)))),
                "layer41_rel_l2": _rel(r["h"], chain_hidden[t]),
                "logits_rel_l2": _rel(r["logits"], zr),
                "head_vs_torch_logits_max_abs": float(np.max(np.abs(zr - chain_logits[t]))),
                "pytorch_top1_margin": float(np.sort(zr)[-1] - np.sort(zr)[-2]),
            }
            prefix_same = ref_tokens[t] == dec_top5[0]
        else:
            entry["note"] = "the PyTorch chain's trajectory left this run's before this step; rerun the reference on " \
                            "the decrypted tokens (export --force-tokens) to compare it"
        table.append(entry)
    gen = [e["decrypted_token_id"] for e in table]
    cmp = [e for e in table if "kl_div" in e]
    refreshed = [e["step"] for e in table if e["state_refreshed"]]
    first_refresh = refreshed[0] if refreshed else None

    def span(es: list[dict[str, Any]]) -> dict[str, Any]:
        if not es:
            return {}
        return {"steps": [es[0]["step"], es[-1]["step"]], "max_kl": max(e["kl_div"] for e in es),
                "max_layer41_rel_l2": max(e["layer41_rel_l2"] for e in es),
                "mean_layer41_rel_l2": float(np.mean([e["layer41_rel_l2"] for e in es])),
                "top1_agree": sum(e["top1_agree"] for e in es), "top5_same_order": sum(e["top5_same_order"] for e in es)}

    walls = [e["step_wall_s"] for e in table]
    total = rows[-1]["announced_at_s"] + rows[-1]["client_s"] - (rows[0]["announced_at_s"] - table[0]["server_s"]
                                                                  + table[0]["state_s"])
    summary = {
        "prompt": traj["prompt"], "steps": len(table),
        "exact_token_match": f"{sum(e.get('top1_agree', False) for e in table)}/{len(table)}",
        "top5_same_order": f"{sum(e.get('top5_same_order', False) for e in table)}/{len(table)}",
        "decrypted_text": tok.decode(gen), "pytorch_p3_chain_text": ref["chain"]["text"],
        "circuit_student_text": traj.get("circuit_student", {}).get("text"), "stock_text": traj.get("stock", {}).get("text"),
        "state_refresh_after_steps": refreshed,
        "before_refresh": span([e for e in cmp if first_refresh is None or e["step"] <= first_refresh]),
        "after_refresh": span([e for e in cmp if first_refresh is not None and e["step"] > first_refresh]),
        "max_kl": max((e["kl_div"] for e in cmp), default=None),
        "max_layer41_rel_l2": max((e["layer41_rel_l2"] for e in cmp), default=None),
        "generation_wall_s": total, "sum_step_wall_s": float(np.sum(walls)), "mean_s_per_token": float(np.mean(walls)),
        "mean_tok_per_s": float(len(walls) / np.sum(walls)),
        "initial_state_encrypt_s": table[0]["state_s"],
    }
    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "command": ["multitoken.py", *sys.argv[1:]], "verifier_command": cmd,
        "model": {"id": traj["model"], "revision": traj["revision"]},
        "circuit": {"path": traj["fhe_config"], "sha256": traj["fhe_config_sha256"]},
        "prompt": {"user": traj["prompt"], "chat_text": traj["prompt_text"], "token_ids": traj["prompt_ids"],
                   "tokens": len(traj["prompt_ids"])},
        "execution": {
            "encrypted": "every layer's input and output, the Mamba conv inputs and SSM states and the attention "
                         "key/value cache, carried from step to step as ciphertexts: 42 layers per token, never "
                         "decrypted between layers or between steps",
            "client": "the client encrypts the prompt's prefill state (step 0) and each token's embedding row (its "
                      "lookup is client-side, as in FHE LLM serving), decrypts only layer 41's output, applies the "
                      "circuit's polynomial final norm and lm_head in float64 and feeds back the top-1 token",
            "state_refresh": "a step whose Mamba gated product reached its bootstrap with 0 levels left refreshes every "
                             "Mamba layer's SSM state ciphertexts (bootstraps on the GPUs holding them) before the next "
                             "step; that time is inside the step's server_s",
            "reference": ref["chain"]["method"],
            "refresh_ranges": "each refresh site's range covers the PyTorch chain's largest value over its decode steps "
                              "(fixture refresh_bounds; refresh_bounds_step0 keeps step 0's)",
            "step_wall_s": "server_s (eval + state refresh + decrypt; step 0 less the initial state encryption) + the "
                           "client's head and embedding + the next input's encryption",
        },
        "backend": report.get("backend"), "self_check": report.get("self_check"),
        "multi_gpu": {k: v for k, v in report.get("multi_gpu", {}).items() if k not in ("peers",)},
        "jit_check": report.get("jit_check"),
        "host": {"platform": platform.platform(), "runner": None},
        "setup": {k: run.get(k) for k in ("prime", "input_encrypt_ms", "weights", "constants", "memory_after_decode")}
                 | {"keygen_ms": report.get("keygen_ms")},
        "summary": summary,
        "steps": table,
        "decode_server": run["decode"],
        "references": {"chain": ref["chain"], "stock": traj.get("stock"), "circuit_student": traj.get("circuit_student")},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--prompt", action="append", required=True)
    pr.add_argument("--steps", type=int, default=32)
    ex = sub.add_parser("export")
    ex.add_argument("--prompt", required=True)
    ex.add_argument("--steps", type=int, default=24)
    ex.add_argument("--out-dir", type=Path, required=True)
    ex.add_argument("--force-tokens", default="", help="comma-separated tokens: the chain on them, trajectory only")
    for q in (pr, ex):
        q.add_argument("--fhe-config", type=Path, default=Path("/cfg/final-p3-fhe-circuit-config.json"))
    dr = sub.add_parser("drive")
    dr.add_argument("--binary", type=Path, required=True)
    dr.add_argument("--fixtures-dir", type=Path, required=True)
    dr.add_argument("--reference-dir", type=Path, default=None, help="a --force-tokens trajectory to compare against")
    dr.add_argument("--out-dir", type=Path, required=True)
    dr.add_argument("--tag", required=True)
    dr.add_argument("--steps", type=int, default=24)
    dr.add_argument("--gpus", type=int, default=1)
    dr.add_argument("--reserve-gb", type=float, default=12.0)
    dr.add_argument("--verifier-args", default="")
    a = p.parse_args()
    return {"probe": probe, "export": export, "drive": drive}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
