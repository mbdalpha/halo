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
    assert "−1.5 ± 0.5 across the three 100-item evaluation subsamples" in page


def test_stock_ops_against_base_is_one_sentence_under_the_accuracy_table() -> None:
    page, _ = _build(build_dashboard.PACKAGE_DIR)
    sentence = page[page.index('id="tab-accuracy"') :]
    sentence = " ".join(sentence[sentence.index("</figure>") :].split())

    assert sentence.index("Under standard PyTorch") < 200
    assert (
        "stays within 1.5 points of base on GSM8K, ARC-Challenge and fresh_eval_v1, while IFEval differs by −2.5 "
        "across all 510 gradable items"
    ) in sentence
    assert 'id="check4"' not in page and 'id="tab-check4"' not in page and "Passes</th>" not in page


def test_the_base_p3_abstract_and_disclosure_follow_its_seeds_and_circuit(tmp_path: Path) -> None:
    page, bundle = _build(_copy_receipts(tmp_path))
    assert "to 38.9 ± 1.1 (seeds 0,1,2) under the all-polynomial circuit" in page
    assert "base under the full polynomial circuit ran the post-trained model's calibration." in " ".join(bundle["disclosures"])

    package_dir = _copy_receipts(tmp_path / "seed0")

    def mutate(evaluation: dict[str, Any]) -> None:
        evaluation["arms"]["base_p3"].update(seeds=[0], std=dict.fromkeys(evaluation["arms"]["base_p3"]["std"]))
        evaluation["arms"]["base_p3"]["circuit_sha256"] = evaluation["arms"]["028bf61e_p3"]["circuit_sha256"]

    _rewrite(package_dir, "eval", mutate)
    page, bundle = _build(package_dir)
    assert "(seed 0 only)" in page
    disclosure = " ".join(bundle["disclosures"])
    assert (
        "Base under the norms-and-decays partial-polynomial, activations partial-polynomial and full polynomial "
        "circuits ran the v1 prototype's circuit files of the same recipe."
    ) in disclosure
    assert "Base under the full polynomial circuit ran seed 0, under the partial-polynomial circuits seeds 0,1,2." in disclosure


def test_latency_rows_follow_the_receipts(tmp_path: Path) -> None:
    package_dir = _copy_receipts(tmp_path)
    _rewrite(
        package_dir,
        "ckks",
        lambda d: d["single_token_8x_h100"].update(warm_s_per_token=4.321, warm_s_per_token_with_refresh=4.5),
    )
    page, bundle = _build(package_dir)
    rows = {r["key"]: r for r in bundle["latency"]}

    assert rows["halo_8x"]["online_s"] == 4.321
    assert rows["halo_8x"]["s"] == 4.5
    assert "4.32 s on 8× H100 (4.50 s with the state refresh amortized)" in page


def test_the_latency_table_is_four_endpoints_with_per_user_and_aggregate_throughput() -> None:
    page, bundle = _build(build_dashboard.PACKAGE_DIR)
    data, _ = build_dashboard.load_receipts(build_dashboard.PACKAGE_DIR)
    batched = data["speed"]["batched"]["overnight_8x_h100_b8_d8"]
    rows = {r["key"]: r for r in bundle["latency"]}
    table = page[page.index('id="tab-latency"') :]
    table = table[: table.index("</table>")]

    assert list(rows) == ["day1", "l3_1x", "halo_8x", "b8_8x"]
    assert table.count("<tr") == 5 and "HEonGPU</td>" not in table
    for header in ("Per-user latency (s)", "Per-user tok/s", "Aggregate tok/s"):
        assert header in table
    batch = rows["b8_8x"]
    assert batch["online_s"] == batched["online_s_per_batch"]
    assert batch["agg_tok_s_online"] == pytest.approx(batched["tok_per_s_aggregate"])
    assert batch["agg_tok_s"] == pytest.approx(batched["tok_per_s_aggregate_with_refresh"])
    assert batch["amortized_online_s"] == pytest.approx(batched["s_per_token_amortized"])
    for cells in ("129.32", "12.94 / 14.10", "6.32 / 6.49", "0.158 / 0.154", "15.25 / 16.43", "0.066 / 0.061", "0.525 / 0.487"):
        assert cells in table


def test_the_headline_accuracy_table_is_base_against_post_trained() -> None:
    page, _ = _build(build_dashboard.PACKAGE_DIR)
    table = page[page.index('id="tab-accuracy"') :]
    table = table[: table.index("</table>")]

    assert table.count("<td>Base</td>") == 2 and table.count("<td>Post-trained</td>") == 2
    assert "prototype" not in table and "028bf61e" not in table and "P1" not in table and "P2" not in table
    for value in ("38.9 ± 1.1", "67.5 ± 0.8", "+28.6 ± 1.6", "72.7 ± 1.3", "70.6 ± 1.9"):
        assert value in table


def test_a_candidate_model_fact_missing_from_its_doc_fails_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = build_dashboard.Candidate("Mistral Small 4 119B", "mistral4.md", "MLA attention", "SwiGLU", True, 96, 4)
    monkeypatch.setattr(build_dashboard, "CANDIDATES", [*build_dashboard.CANDIDATES, wrong])
    with pytest.raises(ValueError, match=r"Mistral Small 4 119B: \['96'\] not in agent-docs/models/mistral4.md"):
        _build(build_dashboard.PACKAGE_DIR)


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
    assert fragment.count("<article") == 1
    assert "<style>" in fragment and "<script>" in fragment
    assert "<body" not in fragment and "</head>" not in fragment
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


def test_the_teaser_strip_follows_the_receipts_and_links_the_transcript(tmp_path: Path) -> None:
    page, _ = _build(_copy_receipts(tmp_path))
    teaser = page[page.index('<div class="jp-teaser"') : page.index('<div class="jp-abstract">')]
    assert "38.9 → 67.5 <span>(+28.6 pts)</span>" in teaser
    assert "6.32 s / tok <span>(6.49 s w/ refresh)</span>" in teaser
    assert "≤129.7-bit" in teaser and ">92/92<" in teaser
    assert "“The train travels 180 km in the first 3 hours." in teaser and "im_end" not in teaser
    assert 'href="#fig-transcript"' in teaser and 'id="fig-transcript"' in page
    abstract = page[page.index("<h2>Abstract</h2>") :]
    assert abstract.startswith("<h2>Abstract</h2>\n    <p>I post-train ")
