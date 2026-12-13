"""The dashboard renders from the measured receipts and nothing else."""

from __future__ import annotations

import gzip
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from competition.fhe_nemotron.writeup import build_dashboard

TEMPLATE = (build_dashboard.PACKAGE_DIR / "writeup" / "template.html").read_text(encoding="utf-8")


def _copy_receipts(tmp_path: Path) -> Path:
    for rel in build_dashboard.RECEIPTS.values():
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(build_dashboard.PACKAGE_DIR / rel, dest)
    return tmp_path


def _rewrite(package_dir: Path, key: str, mutate: Callable[[dict[str, Any]], None]) -> None:
    path = package_dir / build_dashboard.RECEIPTS[key]
    gz = path.suffix == ".gz"
    data = json.loads(gzip.decompress(path.read_bytes()) if gz else path.read_bytes())
    mutate(data)
    raw = json.dumps(data).encode()
    path.write_bytes(gzip.compress(raw) if gz else raw)


def _build(package_dir: Path) -> tuple[str, dict]:
    data, sources = build_dashboard.load_receipts(package_dir)
    pins = build_dashboard.resolve_source_pins(build_dashboard.REPO_DIR)
    return build_dashboard.build_page(TEMPLATE, data, pins, sources)


def test_an_updated_eval_changes_the_page(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)

    def mutate(evaluation: dict[str, Any]) -> None:
        evaluation["arms"]["halo_p3"]["mean"]["composite_fhe_accuracy"] = 12.34
        evaluation["arms"]["halo_p3"]["std"]["composite_fhe_accuracy"] = 0.56
        evaluation["halo_check_4"]["ifeval_strict_acc"].update(mean_delta=-1.5, std_delta=0.5, passes_3pt=True)

    _rewrite(package_dir, "eval", mutate)
    page, bundle = _build(package_dir)

    assert "12.3 ± 0.6" in page
    assert "4 of 4 tasks" in page
    assert '<td class="pass">no</td>' not in page


def test_the_base_p3_abstract_and_disclosure_follow_its_seeds_and_circuit(tmp_path: Path) -> None:
    page, bundle = _build(_copy_receipts(tmp_path))
    assert "to 38.9 ± 1.1 (seeds 0,1,2) under the all-polynomial circuit" in page
    assert "base P3 ran the Halo-native calibration." in " ".join(bundle["disclosures"])

    package_dir = _copy_receipts(tmp_path / "seed0")

    def mutate(evaluation: dict[str, Any]) -> None:
        evaluation["arms"]["base_p3"].update(seeds=[0], std={k: None for k in evaluation["arms"]["base_p3"]["std"]})
        evaluation["arms"]["base_p3"]["circuit_sha256"] = evaluation["arms"]["028bf61e_p3"]["circuit_sha256"]

    _rewrite(package_dir, "eval", mutate)
    page, bundle = _build(package_dir)
    assert "(seed 0 only)" in page
    disclosure = " ".join(bundle["disclosures"])
    assert "Base P1, P2 and P3 ran 028bf61e's circuit files of the same recipe." in disclosure
    assert "Base under P3 ran seed 0, P1 and P2 seeds 0,1,2." in disclosure


def test_latency_rows_follow_the_receipts(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)
    _rewrite(
        package_dir,
        "ckks",
        lambda d: d["single_token_8x_h100"].update(warm_s_per_token=4.321, warm_s_per_token_with_refresh=4.5),
    )
    page, bundle = _build(package_dir)
    rows = {r["key"]: r for r in bundle["latency"]}

    assert rows["day1"]["speedup"] == 1.0
    assert rows["halo_8x"]["online_s"] == 4.321
    assert rows["halo_8x"]["speedup"] == pytest.approx(rows["day1"]["s"] / 4.5)
    assert "4.32 s/token" in page


def test_a_receipt_read_through_its_stack_amortizes_the_refresh_at_the_measured_cadence() -> None:
    page, bundle = _build(build_dashboard.PACKAGE_DIR)
    data, _ = build_dashboard.load_receipts(build_dashboard.PACKAGE_DIR)
    stack = data["l3_1x"]["stack"]
    cadence = data["demo"]["summary"]["state_refresh_after_steps"]
    row = next(r for r in bundle["latency"] if r["key"] == "l3_1x")

    assert row["s"] == pytest.approx(
        stack["online_total_s"] + stack["state_refresh"]["total_s"] / (cadence[1] - cadence[0])
    )


def test_the_demo_shows_each_decrypted_token_and_flags_a_mismatch(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)
    page, _ = _build(package_dir)
    assert '<span class="bad">' not in page

    def mutate(demo: dict[str, Any]) -> None:
        demo["steps"][-1]["top1_agree"] = False

    _rewrite(package_dir, "demo", mutate)
    page, _ = _build(package_dir)
    assert page.count('<span class="bad">') == 1


def test_disclosures_carry_the_security_estimate_from_the_estimator_receipts() -> None:
    _, bundle = _build(build_dashboard.PACKAGE_DIR)
    assert bundle["disclosures"][0] == (
        "Security: estimated ≤129.7 bits (lattice-estimator, MATZOV; MITM hybrids not run on main key; h=32 encapsulation "
        "key estimated 166.0 bits; Cheddar test-only randomness; secret key in-process for verification)."
    )


def test_the_page_is_self_contained() -> None:
    page, _ = _build(build_dashboard.PACKAGE_DIR)
    assert "{{" not in page and "http://" not in page and "https://" not in page


def test_the_blog_fragment_is_the_paper_with_its_own_style_and_script() -> None:
    page, _ = _build(build_dashboard.PACKAGE_DIR)
    fragment = build_dashboard.extract_article(page)

    assert fragment.startswith('<article class="journal-paper"') and fragment.rstrip().endswith("</article>")
    assert "<style>" in fragment and "<script>" in fragment and "<head>" not in fragment
    assert "67.5 ± 0.8" in fragment


def test_a_perplexity_mean_over_fewer_seeds_names_them(tmp_path: Path) -> None:
    page, _ = _build(_copy_receipts(tmp_path))
    assert "14.33 ± 0.26 (seeds 0,1)" in page
    assert "the finite seeds give 14.14 and 14.51" in page


def test_every_prose_number_is_in_the_receipt_it_cites() -> None:
    build_dashboard.check_cited_numbers(TEMPLATE, build_dashboard.PACKAGE_DIR)


@pytest.mark.parametrize(
    ("prose", "error"),
    [
        ('<p data-src="results/ckks/P1C_H100.md">A Mamba step went from 3,116 rotations to 612.</p>', r"\['612'\] not found"),
        ("<p>Training took 9,999 s.</p>", r"\['9,999'\] cite no receipt"),
    ],
)
def test_a_prose_number_without_its_receipt_fails_the_build(prose: str, error: str) -> None:
    template = TEMPLATE.replace("</section>", prose + "</section>", 1)
    with pytest.raises(ValueError, match=error):
        build_dashboard.check_cited_numbers(template, build_dashboard.PACKAGE_DIR)


def test_a_missing_receipt_fails_the_build(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)
    (package_dir / build_dashboard.RECEIPTS["run42"]).unlink()
    with pytest.raises(FileNotFoundError, match="receipt_cheddar_halo_8xh100_42l_d8.json.gz"):
        build_dashboard.load_receipts(package_dir)
