"""CPU tests for eval_fhe on a tiny random NemotronH, an offline byte-level tokenizer and in-memory datasets."""

from __future__ import annotations

import json
import math
import string
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import NemotronHConfig, NemotronHForCausalLM, PreTrainedTokenizerFast

from competition.fhe_nemotron import build_default_fhe_config, eval_fhe, install_fhe_circuit, pareto_sweep
from competition.fhe_nemotron.eval_fhe import ScoreSettings, Task, parse_row
from competition.fhe_nemotron.writeup import build_dashboard

CHAT_TEMPLATE = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and not enable_thinking %}<think></think>{%- endif %}{%- endif %}"
)
SETTINGS = ScoreSettings(
    max_new_tokens={"numeric": 4, "short_answer": 4, "ifeval": 4, "fresh_eval_v1": 4}, batch_size=4, ppl_window=32
)
EVAL_FILE_ROWS = [
    {"id": "gsm", "question": "Ann has 3 apples and buys 4. How many?", "answer": "3+4=7\n#### 7"},
    {"id": "num", "prompt": "What is 6 times 7?", "final_answer": 42},
    {"id": "mmlu", "question": "2+2?", "choices": ["3", "4", "5"], "answer": 1},
    {
        "id": "arc",
        "question": "Closest planet?",
        "choices": {"label": ["1", "2"], "text": ["Mercury", "Mars"]},
        "answerKey": "1",
    },
    {"id": "opts", "question": "Color of the sky?", "options": {"A": "green", "B": "blue"}, "answer": "blue"},
    {"id": "short", "messages": [{"role": "user", "content": "Capital of France?"}], "answers": ["Paris"]},
    {"id": "if", "prompt": "Write a title.", "instruction_id_list": ["detectable_format:title"], "kwargs": [{}]},
    {"id": "ppl", "text": "Plain prose for perplexity only."},
]


def _tokenizer() -> PreTrainedTokenizerFast:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<unk>": 0, **{ch: i + 1 for i, ch in enumerate(alphabet)}}
    merges = [("Ġ", letter) for letter in string.ascii_uppercase]
    vocab.update({a + b: len(vocab) + i for i, (a, b) in enumerate(merges)})
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<unk>", bos_token="<s>"
    )
    wrapped.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<think>", "</think>"]})
    wrapped.chat_template = CHAT_TEMPLATE
    return wrapped


def _model(seed: int = 0) -> NemotronHForCausalLM:
    torch.manual_seed(seed)
    config = NemotronHConfig(
        vocab_size=320,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        hybrid_override_pattern="M-*M",
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        chunk_size=8,
        eos_token_id=_tokenizer().eos_token_id,
    )
    return NemotronHForCausalLM(config).eval()


def _fake_load_dataset(repo: str, *_args, **_kwargs) -> Dataset:
    rows = {
        "openai/gsm8k": [{"question": f"What is {i} plus {i}?", "answer": f"#### {2 * i}"} for i in range(6)],
        "allenai/ai2_arc": [
            {
                "question": f"Pick {i}?",
                "choices": {"label": ["A", "B", "C"], "text": ["x", "y", "z"]},
                "answerKey": "ABC"[i % 3],
            }
            for i in range(6)
        ],
        "google/IFEval": [
            {
                "key": i,
                "prompt": "Answer in Spanish." if i == 0 else f"Say {i} without commas.",
                "instruction_id_list": ["language:response_language"] if i == 0 else ["punctuation:no_comma"],
                "kwargs": [{"language": "es"}] if i == 0 else [{"language": None}],
            }
            for i in range(4)
        ],
        "Salesforce/wikitext": [{"text": "The tower is 324 metres tall, about as high as an 81-storey building. "}]
        * 8,
    }[repo]
    return Dataset.from_list(rows)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_fhe, "load_dataset", _fake_load_dataset)
    monkeypatch.setattr(eval_fhe, "load_model", lambda *_args: (_model(), _tokenizer()))


def test_parse_row_detects_every_kind() -> None:
    items = {row["id"]: parse_row(row, row["id"]) for row in EVAL_FILE_ROWS}
    assert {k: it.kind for k, it in items.items()} == {
        "gsm": "numeric",
        "num": "numeric",
        "mmlu": "choice",
        "arc": "choice",
        "opts": "choice",
        "short": "short_answer",
        "if": "ifeval",
        "ppl": "perplexity",
    }
    assert items["gsm"].target == {"expected": "7"} and items["num"].target == {"expected": "42"}
    assert [items[k].target["answer"] for k in ("mmlu", "arc", "opts")] == [1, 0, 1]
    assert "A. Mercury\nB. Mars" in items["arc"].messages[-1]["content"]
    prereg = json.loads(eval_fhe.PREREG_PATH.read_text().splitlines()[0])
    assert parse_row(prereg, "p").kind == "fresh_eval_v1"
    assert parse_row({**prereg, "type": "short_answer", "answer": "x"}, "forced").kind == "short_answer"


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"prompt": "no answer"}, "cannot tell how to grade"),
        ({"answer": "4"}, "no prompt"),
        ({"prompt": "q", "choices": ["a", "b"], "answer": "C"}, "names none of the options"),
        ({"prompt": "q", "instruction_id_list": ["language:response_language"], "kwargs": [{}]}, "no checker"),
        ({"prompt": "q", "answer": "x", "type": "essay"}, "unknown type"),
        ({"prompt": "q", "answer": "x", "match": "fuzzy"}, "'match' must be"),
    ],
)
def test_parse_row_refuses_rows_it_cannot_grade(row: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_row(row, "bad")


def test_generative_graders() -> None:
    numeric = parse_row({"question": "q", "answer": "#### 1,234"}, "n")
    assert eval_fhe.GENERATIVE_GRADERS["numeric"](numeric.target, "so \\boxed{1234}")["passed"]
    assert not eval_fhe.GENERATIVE_GRADERS["numeric"](numeric.target, "so \\boxed{1233}")["passed"]
    short = parse_row({"question": "q", "answer": ["The Eiffel Tower", "Eiffel"]}, "s").target
    assert eval_fhe.grade_short_answer(short, "It is \\boxed{\\text{the Eiffel tower}}.")["passed"]
    assert eval_fhe.grade_short_answer(short, "Thinking...\nFinal answer: eiffel")["passed"]
    assert not eval_fhe.grade_short_answer(short, "Answer: Louvre")["passed"]
    exact = parse_row({"question": "q", "answer": "Eiffel", "match": "exact"}, "e").target
    assert not eval_fhe.grade_short_answer(exact, "\\boxed{eiffel}")["passed"]
    ifeval = parse_row(
        {
            "prompt": "p",
            "instruction_id_list": ["detectable_format:title", "punctuation:no_comma"],
            "kwargs": [{"x": None}, {}],
        },
        "i",
    ).target
    assert eval_fhe.grade_ifeval(ifeval, "<<Plan>> go now")["passed"]
    assert eval_fhe.grade_ifeval(ifeval, "<<Plan>> go, now")["instructions_followed"] == [True, False]


def test_choice_takes_the_best_letter_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = _tokenizer()
    item = parse_row({"question": "q", "choices": ["a", "b", "c"], "answer": "B"}, "c")
    logits = torch.zeros(320)
    logits[tokenizer.encode("A", add_special_tokens=False)[0]] = 2.0
    logits[tokenizer.encode(" B", add_special_tokens=False)[0]] = 3.0
    monkeypatch.setattr(eval_fhe, "last_token_logits", lambda *_args: [logits])
    summary, records, _ = eval_fhe.score_task(None, tokenizer, Task("t", [item], {}), SETTINGS, None)
    assert records[0]["predicted"] == "B" and summary["acc"] == 100.0
    logits[0] = math.nan
    _, records, _ = eval_fhe.score_task(None, tokenizer, Task("t", [item], {}), SETTINGS, None)
    assert records[0]["predicted"] == "B"
    logits[tokenizer.encode("C", add_special_tokens=False)[0]] = math.nan
    _, records, _ = eval_fhe.score_task(None, tokenizer, Task("t", [item], {}), SETTINGS, None)
    assert records[0]["predicted"] is None and not records[0]["passed"]


def test_both_modes_write_one_report_and_restore_the_stock_model(tmp_path: Path, offline: None) -> None:
    eval_file = tmp_path / "fresh.jsonl"
    eval_file.write_text("".join(json.dumps(r) + "\n" for r in EVAL_FILE_ROWS))
    circuit = build_default_fhe_config(_model(), preset="medium")
    circuit_path = circuit.save(tmp_path / "circuit.json")

    report = eval_fhe.run_eval(
        "tiny",
        tmp_path / "out.json",
        seed=3,
        mode="both",
        fhe_config=circuit_path,
        eval_file=eval_file,
        limit=2,
        settings=SETTINGS,
    )
    plain_only = eval_fhe.run_eval(
        "tiny", tmp_path / "plain.json", seed=3, mode="plaintext", eval_file=eval_file, limit=2, settings=SETTINGS
    )

    assert json.loads((tmp_path / "out.json").read_text()) == report
    assert {
        "model",
        "seed",
        "mode",
        "preset",
        "fhe_config_sha256",
        "metrics",
        "ckks_telemetry",
        "plaintext_check",
    } <= set(report)
    assert "wc_privacy_safe_rate" not in report["metrics"] | report["plaintext_check"]
    # The plaintext pass is the same whether or not the circuit ran after it on the same loaded model.
    assert plain_only["plaintext_check"] == report["plaintext_check"]
    assert plain_only["metrics"] is None and plain_only["circuit"] is None

    tasks = report["tasks"]["plaintext"]
    assert [tasks[t]["n"] for t in ("gsm8k", "arc_challenge", "ifeval", "eval_file")] == [2, 2, 2, 7]
    assert tasks["fresh_eval_v1"]["n"] == 3 * 2 and tasks["fresh_eval_v1"]["ppl_tokens"] > 0
    assert tasks["wikitext103"]["ppl_tokens"] == 2 * 31
    assert report["suite"]["ifeval"]["eligible"] == 3  # the language:response_language row is never drawn
    assert report["suite"]["eval_file"]["kinds"] == {
        "numeric": 2,
        "choice": 3,
        "short_answer": 1,
        "ifeval": 1,
        "perplexity": 1,
    }
    for metrics in (report["metrics"], report["plaintext_check"]):
        assert metrics["composite_fhe_accuracy"] == pytest.approx(
            sum(metrics[k] for k in ("gsm8k_acc", "arc_challenge_acc", "ifeval_strict_acc", "fresh_prereg_acc")) / 4
        )
        assert 0.0 <= metrics["eval_file_acc"] <= 100.0
    assert math.isfinite(report["plaintext_check"]["wikitext103_ppl"])

    budget = eval_fhe.compute_ckks_budget(circuit)
    assert report["preset"] == "medium" and report["fhe_config_sha256"] == report["circuit"]["file_sha256"]
    assert report["ckks_telemetry"]["total_ckks_levels"] == budget["total_ckks_levels"]
    assert report["ckks_telemetry"]["estimated_refreshes_per_token"] == budget["estimated_refreshes_per_token"]
    # An uncalibrated circuit runs past its fitted ranges at alpha 1 with no clamp: reported, not a crash.
    assert report["ckks_telemetry"]["out_of_range_norm_frac"] > 0.0

    records = [json.loads(line) for line in (tmp_path / "out.responses.jsonl").read_text().splitlines()]
    per_mode = {m: sum(r["mode"] == m for r in records) for m in ("plaintext", "fhe")}
    assert per_mode == {"plaintext": 2 + 2 + 2 + 6 + 7, "fhe": 2 + 2 + 2 + 6 + 7}


def test_seed_selects_the_hub_items_and_windows(offline: None) -> None:
    tokenizer = _tokenizer()

    def draw(seed: int) -> list:
        tasks = eval_fhe.build_suite(tokenizer, seed, limit=2, ppl_window=32)
        return [t.provenance.get("indices", t.provenance.get("window_indices")) for t in tasks]

    assert draw(0) == draw(0)
    assert len({json.dumps(draw(s)) for s in (0, 1, 2)}) == 3


def test_circuit_at_alpha_zero_reproduces_stock_perplexity(offline: None) -> None:
    tokenizer = _tokenizer()
    task = eval_fhe.load_wikitext_task(tokenizer, 0, 32, 2)
    stock, _, _ = eval_fhe.score_task(_model(), tokenizer, task, SETTINGS, None)
    model = _model()
    controller = install_fhe_circuit(model, build_default_fhe_config(model, preset="medium", poly_alpha=0.0))
    model.eval()
    patched, _, telemetry = eval_fhe.score_task(model, tokenizer, task, SETTINGS, controller)
    assert len(telemetry) == 2
    assert patched["ppl"] == pytest.approx(stock["ppl"], rel=1e-3)


@pytest.mark.parametrize("with_circuit", [False, True], ids=["stock", "fhe"])
def test_batched_generation_matches_one_at_a_time(with_circuit: bool) -> None:
    model, tokenizer = _model(seed=3), _tokenizer()
    if with_circuit:
        install_fhe_circuit(model, build_default_fhe_config(model, preset="relaxed"))
        model.eval()
    prompts = [
        eval_fhe._prompt_ids(tokenizer, [{"role": "user", "content": t}])
        for t in ("hi", "a much longer prompt here", "mid one")
    ]
    single = eval_fhe.generate(model, tokenizer, prompts, 8, ScoreSettings(batch_size=1))
    batched = eval_fhe.generate(model, tokenizer, prompts, 8, ScoreSettings(batch_size=3))
    assert batched == single and any(single[0])


def test_generation_ends_a_row_whose_logits_are_not_finite() -> None:
    model, tokenizer = _model(seed=3), _tokenizer()
    prompts = [eval_fhe._prompt_ids(tokenizer, [{"role": "user", "content": t}]) for t in ("hi", "row two", "mid")]
    clean, clean_flags = eval_fhe.generate(model, tokenizer, prompts, 8, ScoreSettings(batch_size=3))
    poisoned_row = 1
    # The hook sees batch rows, which _batches orders longest prompt first.
    order = eval_fhe._batches([len(p) for p in prompts], ScoreSettings(batch_size=3))[0]

    def poison(_module, _inputs, logits):
        logits[order.index(poisoned_row)] = math.nan
        return logits

    handle = model.lm_head.register_forward_hook(poison)
    try:
        texts, flags = eval_fhe.generate(model, tokenizer, prompts, 8, ScoreSettings(batch_size=3))
    finally:
        handle.remove()
    assert clean_flags == [False, False, False] and flags == [False, True, False]
    assert texts[poisoned_row] == "" and [texts[0], texts[2]] == [clean[0], clean[2]]


def test_a_row_is_not_flagged_for_logits_after_it_finished() -> None:
    """generate keeps feeding a finished row padding, which no circuit polynomial was fitted to: non-finite logits
    there come after the row's answer and do not flag it."""
    model, tokenizer = _model(seed=3), _tokenizer()
    prompts = [eval_fhe._prompt_ids(tokenizer, [{"role": "user", "content": t}]) for t in ("hi", "row two", "mid")]
    clean, _ = eval_fhe.generate(model, tokenizer, prompts, 8, ScoreSettings(batch_size=3))
    row = eval_fhe._batches([len(p) for p in prompts], ScoreSettings(batch_size=3))[0].index(1)
    stop = eval_fhe._stop_ids(model, tokenizer)[0]
    calls = []

    def finish_then_poison(_module, _inputs, logits):
        calls.append(None)
        if len(calls) == 1:
            logits[row, -1] = -1e4
            logits[row, -1, stop] = 1e4
        else:
            logits[row] = math.nan
        return logits

    handle = model.lm_head.register_forward_hook(finish_then_poison)
    try:
        texts, flags = eval_fhe.generate(model, tokenizer, prompts, 8, ScoreSettings(batch_size=3))
    finally:
        handle.remove()
    assert flags == [False, False, False]
    assert texts[1] == "" and [texts[0], texts[2]] == [clean[0], clean[2]]


def test_right_padded_logits_match_unpadded() -> None:
    model = _model(seed=5)
    prompts = [[5, 9, 11, 40, 2, 7, 8], [3, 4], [100, 101, 102]]
    batched = eval_fhe.last_token_logits(model, prompts, ScoreSettings(batch_size=3))
    for prompt, logits in zip(prompts, batched, strict=True):
        alone = model(input_ids=torch.tensor([prompt])).logits[0, -1].float()
        torch.testing.assert_close(logits, alone, rtol=1e-4, atol=1e-5)


def test_sequence_nll_matches_mean_loss() -> None:
    model = _model(seed=7)
    ids = list(range(10, 50))
    nll, count = eval_fhe.sequence_nll(model, ids)
    with torch.no_grad():
        mean_loss = float(model(input_ids=torch.tensor([ids]), labels=torch.tensor([ids])).loss)
    assert count == len(ids) - 1
    assert nll / count == pytest.approx(mean_loss, rel=1e-5)


def test_resolve_circuit(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    build_default_fhe_config(_model(), preset="medium").save(ckpt / "fhe_circuit_config.json")
    build_default_fhe_config(_model(), preset="strict").save(ckpt / "fhe_circuit_config_strict.json")
    assert eval_fhe.resolve_circuit(str(ckpt), None, "medium", None).name == "fhe_circuit_config.json"
    assert eval_fhe.resolve_circuit(str(ckpt), None, "strict", None).name == "fhe_circuit_config_strict.json"
    with pytest.raises(ValueError, match="'medium' circuit, but --preset is 'relaxed'"):
        eval_fhe.resolve_circuit(str(ckpt), None, "relaxed", None)
    with pytest.raises(FileNotFoundError, match="No medium circuit"):
        eval_fhe.resolve_circuit(str(tmp_path), None, "medium", None)


def test_fhe_config_is_a_local_file_or_a_file_of_the_model_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    in_repo = build_default_fhe_config(_model(), preset="medium").save(ckpt / "circuits" / "p3.json")
    build_default_fhe_config(_model(), preset="medium").save(tmp_path / "mine.json")
    monkeypatch.chdir(tmp_path)
    assert eval_fhe.resolve_circuit(str(ckpt), None, "medium", Path("circuits/p3.json")) == in_repo
    assert eval_fhe.resolve_circuit(str(ckpt), None, "medium", Path("mine.json")) == Path("mine.json")
    with pytest.raises(FileNotFoundError, match="circuits/p9.json is neither a local file nor a file of"):
        eval_fhe.resolve_circuit(str(ckpt), None, "medium", Path("circuits/p9.json"))


def test_tampered_prereg_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tampered = tmp_path / "fresh_eval_v1.jsonl"
    tampered.write_bytes(eval_fhe.PREREG_PATH.read_bytes() + b"\n")
    monkeypatch.setattr(eval_fhe, "PREREG_PATH", tampered)
    with pytest.raises(RuntimeError, match="pre-registered"):
        eval_fhe.load_prereg_task()


def test_help_documents_the_eval_file_fields(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        eval_fhe.main(["--help"])
    text = capsys.readouterr().out
    for field in ("instruction_id_list", "answerKey", "#### 42", "short_answer", "perplexity", "messages"):
        assert field in text


def test_scoring_under_a_circuit_restores_the_stock_model(tmp_path: Path, offline: None) -> None:
    model, tokenizer = _model(), _tokenizer()
    task = eval_fhe.load_wikitext_task(tokenizer, 0, 32, 2)
    before, _, _ = eval_fhe.score_task(model, tokenizer, task, SETTINGS, None)
    circuit = build_default_fhe_config(model, preset="strict").save(tmp_path / "c.json")
    suite = eval_fhe.build_suite(tokenizer, 0, limit=1, ppl_window=32)
    eval_fhe.score_under_circuit(model, tokenizer, suite, SETTINGS, circuit)
    after, _, _ = eval_fhe.score_task(model, tokenizer, task, SETTINGS, None)
    assert after["ppl"] == before["ppl"]


def test_pareto_sweep_joins_cells_into_the_dashboard_frontier(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    presets, seeds = ["strict", "medium"], [0, 1]
    models = {"base": "tiny-base", "ours": "tiny-ours"}
    circuit_dir = tmp_path / "circuits"
    configs = {p: build_default_fhe_config(_model(), preset=p) for p in presets}
    for preset, cfg in configs.items():
        cfg.save(circuit_dir / f"fhe_circuit_config_{preset}.json")
    monkeypatch.setattr(pareto_sweep, "load_model", lambda model_id, _rev: (_model(len(model_id)), _tokenizer()))
    reports = tmp_path / "reports"
    for role, model_id in models.items():
        circuits = pareto_sweep.resolve_circuits(model_id, presets, circuit_dir)
        pareto_sweep.run_cells(role, model_id, circuits, seeds, reports, SETTINGS, limit=2)

    frontier = pareto_sweep.build_frontier(reports, models, seeds, presets)

    assert [(p["series"], p["preset"]) for p in frontier["points"]] == [
        ("base_fhe", "strict"),
        ("base_fhe", "medium"),
        ("ours_fhe", "strict"),
        ("ours_fhe", "medium"),
    ]
    for point in frontier["points"]:
        budget = eval_fhe.compute_ckks_budget(configs[point["preset"]])
        assert point["total_ckks_levels"] == budget["total_ckks_levels"]
        assert point["refreshes_per_token"] == budget["estimated_refreshes_per_token"]
        assert point["n_seeds"] == 2 and isinstance(point["pareto_optimal"], bool)
    cells = [json.loads((reports / f"ours_seed{s}_plaintext.json").read_text())["plaintext_check"] for s in seeds]
    composite = [c["composite_fhe_accuracy"] for c in cells]
    assert frontier["plaintext_ours"]["composite_fhe_accuracy"] == pytest.approx(sum(composite) / 2)
    assert frontier["plaintext_ours_stds"]["composite_fhe_accuracy"] == pytest.approx(
        abs(composite[0] - composite[1]) / math.sqrt(2)
    )
    assert len(frontier["reports"]) == 2 * 2 * 3

    # A finished sweep resumes without loading any model.
    monkeypatch.setattr(pareto_sweep, "load_model", lambda *_args: pytest.fail("every cell already exists"))
    pareto_sweep.run_cells("ours", models["ours"], circuits, seeds, reports, SETTINGS, limit=2)

    svg = build_dashboard.render_pareto_svg(frontier)
    assert "ref/tok" in svg
    table = build_dashboard.render_pareto_table(frontier)
    assert f'<td class="num">{frontier["points"][0]["total_ckks_levels"]}</td>' in table


def test_pareto_marks_dominated_points_and_keeps_divergence_visible() -> None:
    points = [
        {"refreshes_per_token": 48, "metrics": {"composite_fhe_accuracy": 10.0}},
        {"refreshes_per_token": 57, "metrics": {"composite_fhe_accuracy": 40.0}},
        {"refreshes_per_token": 67, "metrics": {"composite_fhe_accuracy": 30.0}},
        {"refreshes_per_token": 40, "metrics": {"composite_fhe_accuracy": None}},
    ]
    pareto_sweep._mark_pareto_optimal(points)
    assert [p["pareto_optimal"] for p in points] == [True, True, False, False]
    assert pareto_sweep._mean_std([12.0, None]) == (None, None)
    assert pareto_sweep._mean_std([2.0]) == (2.0, None)
