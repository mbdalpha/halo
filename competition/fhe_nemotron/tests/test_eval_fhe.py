"""CPU tests for eval_fhe: a tiny random native NemotronH and an offline byte-level tokenizer, no download."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import NemotronHConfig, NemotronHForCausalLM, PreTrainedTokenizerFast

from competition.fhe_nemotron import build_default_fhe_config, eval_fhe, install_fhe_circuit
from competition.fhe_nemotron.eval_fhe import ScoreSettings, TaskRows

pytestmark = pytest.mark.cpu

CHAT_TEMPLATE = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and not enable_thinking %}<think></think>{%- endif %}{%- endif %}"
)
SETTINGS = ScoreSettings(
    fresh_max_new_tokens=6, gsm8k_max_new_tokens=6, ifeval_max_new_tokens=6, batch_size=4, ppl_window=64
)


def _tokenizer() -> PreTrainedTokenizerFast:
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {"<unk>": 0, **{ch: i + 1 for i, ch in enumerate(sorted(alphabet))}}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<unk>"
    )
    wrapped.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<think>", "</think>"]})
    wrapped.chat_template = CHAT_TEMPLATE
    return wrapped


def _model(seed: int = 0) -> NemotronHForCausalLM:
    torch.manual_seed(seed)
    config = NemotronHConfig(
        vocab_size=300,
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


def _suite() -> dict[str, TaskRows]:
    gsm8k = [
        {"question": "Ann has 3 apples and buys 4 more. How many apples?", "answer": "3+4=7\n#### 7"},
        {"question": "A box holds 12 pens. How many pens in 2 boxes?", "answer": "#### 24"},
    ]
    arc = [
        {
            "question": "Which is a gas at room temperature?",
            "choices": {"label": ["A", "B", "C", "D"], "text": ["iron", "oxygen", "salt", "ice"]},
            "answerKey": "B",
        },
        {
            "question": "Which planet is closest to the Sun?",
            "choices": {"label": ["1", "2"], "text": ["Mercury", "Mars"]},
            "answerKey": "1",
        },
    ]
    ifeval = [
        {
            "key": 1,
            "prompt": "Write a title in double angular brackets.",
            "instruction_id_list": ["detectable_format:title", "punctuation:no_comma"],
            "kwargs": [{"num_words": None}, {}],
        },
        {
            "key": 2,
            "prompt": "Answer in at least 3 words.",
            "instruction_id_list": ["length_constraints:number_words"],
            "kwargs": [{"num_words": 3, "relation": "at least"}],
        },
    ]
    wikitext = "The tower is 324 metres tall, about the same height as an 81-storey building. " * 6
    return {
        "fresh_eval_v1": eval_fhe.load_fresh_eval(limit=1),
        "gsm8k": TaskRows(gsm8k, {"indices": [0, 1]}),
        "arc_challenge": TaskRows(arc, {"indices": [0, 1]}),
        "ifeval": TaskRows(ifeval, {"indices": [0, 1]}),
        "wikitext103": TaskRows([{"text": wikitext}], {"size": 300}),
    }


def test_run_eval_scores_stock_and_fhe_and_writes_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_fhe, "load_model", lambda *_args: (_model(), _tokenizer()))
    monkeypatch.setattr(eval_fhe, "load_suite", lambda *_args: _suite())
    fhe_config = tmp_path / "fhe_circuit_config.json"
    circuit = build_default_fhe_config(_model(), preset="medium")
    circuit.save(fhe_config)

    stock = eval_fhe.run_eval("tiny", tmp_path / "stock.json", settings=SETTINGS)
    fhe = eval_fhe.run_eval("tiny", tmp_path / "fhe.json", fhe_config=fhe_config, settings=SETTINGS)

    assert json.loads((tmp_path / "stock.json").read_text()) == stock
    records = [json.loads(line) for line in (tmp_path / "fhe.responses.jsonl").read_text().splitlines()]
    assert sorted({r["task"] for r in records}) == ["arc_challenge", "fresh_eval_v1", "gsm8k", "ifeval"]
    assert len(records) == 3 + 2 + 2 + 2

    for report in (stock, fhe):
        tasks, metrics = report["tasks"], report["metrics"]
        assert tasks["fresh_eval_v1"]["n"] == 3 and tasks["fresh_eval_v1"]["calibration_n"] == 1
        assert [tasks[t]["n"] for t in ("gsm8k", "arc_challenge", "ifeval")] == [2, 2, 2]
        assert tasks["wikitext103"]["tokens"] == 300 and tasks["wikitext103"]["windows"] == 5
        for key in eval_fhe.ACCURACY_METRICS:
            assert 0.0 <= metrics[key] <= 100.0
        assert metrics["composite_fhe_accuracy"] == pytest.approx(
            sum(metrics[k] for k in eval_fhe.ACCURACY_METRICS) / 4
        )

    assert math.isfinite(stock["metrics"]["wikitext103_ppl"]) and stock["metrics"]["wikitext103_ppl"] > 1.0
    assert stock["mode"] == "plaintext" and stock["circuit"] is None and stock["ckks_telemetry"] is None
    budget = eval_fhe.compute_ckks_budget(circuit)
    assert fhe["mode"] == "fhe" and fhe["preset"] == "medium"
    assert fhe["circuit"]["total_ckks_levels"] == budget["total_ckks_levels"]
    assert fhe["circuit"]["estimated_refreshes_per_token"] == budget["estimated_refreshes_per_token"]
    assert set(fhe["ckks_telemetry"]) >= {"out_of_range_norm_frac", "out_of_range_act_frac", "median_var_ratio"}
    # An uncalibrated circuit on random weights runs past its fitted ranges: reported as null, not a crash.
    assert fhe["ckks_telemetry"]["out_of_range_norm_frac"] > 0.0
    assert fhe["metrics"]["wikitext103_ppl"] is None and fhe["tasks"]["wikitext103"]["ppl"] is None


def test_circuit_at_alpha_zero_reproduces_stock_perplexity() -> None:
    suite, tokenizer = _suite(), _tokenizer()
    stock, _ = eval_fhe.score_wikitext(_model(), tokenizer, suite["wikitext103"], SETTINGS, None)
    model = _model()
    controller = install_fhe_circuit(model, build_default_fhe_config(model, preset="medium", poly_alpha=0.0))
    model.eval()
    patched, telemetry = eval_fhe.score_wikitext(model, tokenizer, suite["wikitext103"], SETTINGS, controller)
    assert telemetry is not None
    assert patched["ppl"] == pytest.approx(stock["ppl"], rel=1e-3)


@pytest.mark.parametrize("with_circuit", [False, True], ids=["stock", "fhe"])
def test_batched_generation_matches_one_at_a_time(with_circuit: bool) -> None:
    model, tokenizer = _model(seed=3), _tokenizer()
    if with_circuit:
        install_fhe_circuit(model, build_default_fhe_config(model, preset="relaxed"))
    conversations = [[{"role": "user", "content": text}] for text in ("hi", "a much longer prompt here", "mid one")]
    settings = ScoreSettings(batch_size=1)
    single = eval_fhe.generate_responses(model, tokenizer, conversations, 8, settings)
    batched = eval_fhe.generate_responses(model, tokenizer, conversations, 8, ScoreSettings(batch_size=3))
    assert batched == single
    assert len({len(r) for r in single}) >= 1 and all(r for r in single)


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
    input_ids = torch.tensor([ids])
    mean_loss = float(model(input_ids=input_ids, labels=input_ids).loss)
    assert count == len(ids) - 1
    assert nll / count == pytest.approx(mean_loss, rel=1e-5)


def test_graders() -> None:
    assert eval_fhe.grade_gsm8k({"answer": "#### 1,234"}, "so \\boxed{1234}")["passed"]
    assert not eval_fhe.grade_gsm8k({"answer": "#### 1234"}, "so \\boxed{1233}")["passed"]
    row = {"instruction_id_list": ["detectable_format:title", "punctuation:no_comma"], "kwargs": [{"x": None}, {}]}
    assert eval_fhe.grade_ifeval(row, "<<Plan>> go now")["passed"]
    assert eval_fhe.grade_ifeval(row, "<<Plan>> go, now")["instructions_followed"] == [True, False]
    words = {
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 3, "relation": "less than"}],
    }
    assert eval_fhe.grade_ifeval(words, "two words")["passed"]
    assert not eval_fhe.grade_ifeval(words, "now three words")["passed"]


def test_tampered_prereg_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tampered = tmp_path / "fresh_eval_v1.jsonl"
    tampered.write_bytes(eval_fhe.PREREG_PATH.read_bytes() + b"\n")
    monkeypatch.setattr(eval_fhe, "PREREG_PATH", tampered)
    with pytest.raises(RuntimeError, match="pre-registered"):
        eval_fhe.load_fresh_eval()
