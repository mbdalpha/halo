"""Upload a trained checkpoint, its calibrated circuits and a model card to a private Hub model repo in one commit, and
print the commit SHA. Refuses a repo that exists and is not private.

    python upload_hf.py <repo> <checkpoint_dir> <card.md> <name>=<circuit.json> [...]

The checkpoint's files go to the repo root. The first circuit replaces its ``fhe_circuit_config.json`` (the circuit
eval_fhe.py loads by default); every circuit is also kept as ``circuits/<name>.json``, and the circuit the checkpoint
was saved with, if it has one, as ``circuits/train-final.json``. The commit deletes every other file of the repo's
previous revision (``.gitattributes`` aside), so the revision holds this upload and nothing older.
"""

import json
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi


def main() -> None:
    repo, ckpt, card, *circuits = sys.argv[1:]
    named = [item.split("=", 1) for item in circuits]
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="model").private:
        raise SystemExit(f"{repo} exists and is not private; refusing to upload")
    own = {"fhe_circuit_config.json", "README.md"}
    ops = [CommitOperationAdd(p.name, str(p)) for p in sorted(Path(ckpt).iterdir()) if p.is_file() and p.name not in own]
    if (Path(ckpt) / "fhe_circuit_config.json").exists():
        ops.append(CommitOperationAdd("circuits/train-final.json", str(Path(ckpt) / "fhe_circuit_config.json")))
    ops.append(CommitOperationAdd("fhe_circuit_config.json", named[0][1]))
    ops += [CommitOperationAdd(f"circuits/{name}.json", path) for name, path in named]
    ops.append(CommitOperationAdd("README.md", card))
    added = {op.path_in_repo for op in ops}
    stale = sorted(set(api.list_repo_files(repo, repo_type="model")) - added - {".gitattributes"})
    ops += [CommitOperationDelete(path) for path in stale]
    commit = api.create_commit(repo, ops, commit_message="FHE-adapted Nemotron-3-Nano-4B: weights and circuits",
                               repo_type="model")
    private = api.repo_info(repo, repo_type="model").private
    print(json.dumps({"repo": repo, "private": private, "commit": commit.oid, "files": sorted(added),
                      "deleted": stale}))


if __name__ == "__main__":
    main()
