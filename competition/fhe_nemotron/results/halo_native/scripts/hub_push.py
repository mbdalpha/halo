"""Commit the Halo-native run to the private branch ``halo-native`` of the private model repo, never to ``main``.

    python hub_push.py prepare
    python hub_push.py checkpoint <checkpoint_dir> --step N --out receipt.json
    python hub_push.py circuits --weights <commit> --out receipt.json p1=<json> p2=<json> p3=<json>

``prepare`` refuses a public repo and creates the branch from ``main`` when it is missing. ``checkpoint`` commits a
checkpoint's stock weights, tokenizer, ``fhe_circuit_config.json`` (also kept as ``circuits/train-final.json``) and a
card. It also deletes every other file on the branch, so the branch never carries ``main``'s circuits next to new
weights. ``circuits`` adds calibrated circuits on top of the commit that holds the weights. The first circuit is also
``fhe_circuit_config.json``, as on ``main``. Each command checks that the repo is still private and that ``main`` did
not move, and prints a JSON receipt.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO = "mbdalpha/nemotron-3-nano-4b-fhe"
BRANCH = "halo-native"
# Trainer state stays out of the model repo; the run's bucket keeps it.
SKIP = {"README.md", "scheduler.pt", "training_args.bin", "trainer_state.json", "optimizer.pt", "rng_state.pth"}
CARD = """---
library_name: transformers
license: other
license_name: nvidia-nemotron-open-model-license
license_link: >-
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
pipeline_tag: text-generation
base_model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
tags:
- nemotron-h
- fhe
- ckks
---

# Nemotron-3-Nano-4B, FHE-adapted: Halo-native retrain (branch `halo-native`, under review)

The P1 recipe of `main`'s weights (028bf61e), retrained from `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de` in
Halo 1.3.1 (`competition/fhe_nemotron/halo_fhe_distill.py`, `configs/halo_fhe_nemotron4b.yaml`): {state}.
The weights are a standard `NemotronHForCausalLM` checkpoint.

{circuits}
Use of this model is governed by the
[NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).
"""


def _guard(api: HfApi) -> str:
    if not api.repo_info(REPO, repo_type="model").private:
        raise SystemExit(f"{REPO} is not private; refusing to touch it")
    return api.repo_info(REPO, repo_type="model", revision="main").sha


def _branch_files(api: HfApi) -> set[str]:
    return set(api.list_repo_files(REPO, repo_type="model", revision=BRANCH))


def _commit(api: HfApi, ops: list, message: str, parent: str | None, main_before: str) -> dict:
    commit = api.create_commit(REPO, ops, commit_message=message, repo_type="model", revision=BRANCH,
                               parent_commit=parent)
    main_after = _guard(api)
    if main_after != main_before:
        raise SystemExit(f"main moved from {main_before} to {main_after} during the commit")
    return {"repo": REPO, "branch": BRANCH, "commit": commit.oid, "main": main_after,
            "private": api.repo_info(REPO, repo_type="model").private,
            "files": sorted(op.path_in_repo for op in ops if isinstance(op, CommitOperationAdd)),
            "deleted": sorted(op.path_in_repo for op in ops if isinstance(op, CommitOperationDelete))}


def prepare(api: HfApi, _args: argparse.Namespace) -> dict:
    main = _guard(api)
    branches = {b.name: b.target_commit for b in api.list_repo_refs(REPO, repo_type="model").branches}
    if BRANCH not in branches:
        api.create_branch(REPO, branch=BRANCH, revision=main, repo_type="model")
        branches[BRANCH] = main
    return {"repo": REPO, "main": main, "branch": BRANCH, "branch_head": branches[BRANCH], "private": True}


def checkpoint(api: HfApi, args: argparse.Namespace) -> dict:
    main = _guard(api)
    ckpt = Path(args.checkpoint)
    files = [p for p in sorted(ckpt.iterdir()) if p.is_file() and p.name not in SKIP]
    names = {p.name for p in files}
    if not {"model.safetensors", "config.json", "tokenizer.json", "fhe_circuit_config.json"} <= names:
        raise SystemExit(f"{ckpt} is incomplete: {sorted(names)}")
    state = (f"step {args.step} of 2,000, an intermediate backup" if args.step < 2000
             else "the final checkpoint, step 2,000")
    ops = [CommitOperationAdd(p.name, str(p)) for p in files]
    ops.append(CommitOperationAdd("circuits/train-final.json", str(ckpt / "fhe_circuit_config.json")))
    ops.append(CommitOperationAdd("README.md", CARD.format(state=state, circuits="").encode()))
    added = {op.path_in_repo for op in ops}
    ops += [CommitOperationDelete(p) for p in sorted(_branch_files(api) - added - {".gitattributes"})]
    return {"step": args.step, **_commit(api, ops, f"Halo-native retrain: {state}", None, main)}


def circuits(api: HfApi, args: argparse.Namespace) -> dict:
    main = _guard(api)
    named = [item.split("=", 1) for item in args.circuits]
    rows = "\n".join(f"| `circuits/{name}.json` | {budget} |" for name, budget in
                     ((n, json.loads(Path(p).read_text()).get("summary", {})) for n, p in named))
    table = ("Circuits calibrated downstream of themselves on these weights (recipes of `main`'s P1, P2 and P3):\n\n"
             "| File | Summary |\n| :-- | :-- |\n" + rows + "\n")
    ops = [CommitOperationAdd("fhe_circuit_config.json", named[0][1])]
    ops += [CommitOperationAdd(f"circuits/{name}.json", path) for name, path in named]
    ops.append(CommitOperationAdd("README.md", CARD.format(state="the final checkpoint, step 2,000",
                                                           circuits=table).encode()))
    return {"weights_commit": args.weights,
            **_commit(api, ops, "Halo-native retrain: calibrated P1, P2 and P3 circuits", args.weights, main)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").set_defaults(fn=prepare)
    c = sub.add_parser("checkpoint")
    c.add_argument("checkpoint")
    c.add_argument("--step", type=int, required=True)
    c.set_defaults(fn=checkpoint)
    k = sub.add_parser("circuits")
    k.add_argument("--weights", required=True, help="branch commit holding the weights (the commit's parent)")
    k.add_argument("circuits", nargs="+", help="name=path; the first is also fhe_circuit_config.json")
    k.set_defaults(fn=circuits)
    for s in (c, k):
        s.add_argument("--out", type=Path)
    args = p.parse_args()
    receipt = args.fn(HfApi(), args)
    if getattr(args, "out", None):
        args.out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
