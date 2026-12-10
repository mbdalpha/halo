"""The dashboard renders from the measured receipts and nothing else."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from competition.fhe_nemotron.writeup import build_dashboard

TEMPLATE = (build_dashboard.PACKAGE_DIR / "writeup" / "template.html").read_text(encoding="utf-8")


def _copy_receipts(tmp_path: Path) -> Path:
    for rel in [*build_dashboard.RECEIPTS.values(), build_dashboard.MODAL_LEDGER]:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(build_dashboard.PACKAGE_DIR / rel, dest)
    return tmp_path


def _build(package_dir: Path) -> tuple[str, dict]:
    data, sources = build_dashboard.load_receipts(package_dir)
    pins = build_dashboard.resolve_source_pins(build_dashboard.REPO_DIR)
    return build_dashboard.build_page(TEMPLATE, data, pins, sources)


def test_an_updated_eval_summary_changes_the_page(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)
    summary_path = package_dir / build_dashboard.RECEIPTS["summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["arms"]["trained_p2"]["mean"]["composite_fhe_accuracy"] = 12.34
    summary["arms"]["trained_p2"]["std"]["composite_fhe_accuracy"] = 0.56
    summary["halo_check_4"]["ifeval_strict_acc"].update(mean_delta=-1.5, std_delta=0.5, passes_3pt=True)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    page, bundle = _build(package_dir)

    assert "12.3 ± 0.6" in page
    graded = sum(v.get("passes_3pt") is not None for v in summary["halo_check_4"].values())
    assert f"{graded} of {graded} benchmarks" in page
    assert not any(c.startswith("Halo check #4 fails") for c in bundle["caveats"])


def test_latency_rows_follow_the_gpu_summaries() -> None:
    page, bundle = _build(build_dashboard.PACKAGE_DIR)
    rows = {r["key"]: r for r in bundle["latency"]}
    heongpu = json.loads((build_dashboard.PACKAGE_DIR / build_dashboard.RECEIPTS["heongpu"]).read_text())
    first = heongpu["progression"][0]
    assert rows[first["label"]]["speedup"] == 1.0
    run = json.loads((build_dashboard.PACKAGE_DIR / build_dashboard.RECEIPTS["run42"]).read_text())["stack"]
    assert rows["measured_42_layer"]["online_s"] == run["online_total_s"]
    assert rows["measured_42_layer"]["s"] > run["online_total_s"]
    assert len(bundle["layers"]) == len(run["layers"])
    assert "{{" not in page and "http://" not in page and "https://" not in page


def test_a_missing_receipt_fails_the_build(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)
    (package_dir / build_dashboard.RECEIPTS["run42"]).unlink()
    with pytest.raises(FileNotFoundError, match="receipt_final-p2-42layer-gpu.json"):
        build_dashboard.load_receipts(package_dir)
