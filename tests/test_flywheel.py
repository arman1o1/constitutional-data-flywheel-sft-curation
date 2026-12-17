"""Unit and CLI smoke tests for the Constitutional Data Flywheel."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from constitutional_flywheel.cli import main as cli_main
from constitutional_flywheel.evaluator import ConstitutionalEvaluator
from constitutional_flywheel.flywheel import CurationFlywheel
from constitutional_flywheel.generator import LLMClient, MultiViewGenerator
from constitutional_flywheel.utils import (
    FALLBACK_PROBLEMS,
    extract_numerical_answer,
    load_dataset,
    parse_ground_truth,
    save_json,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Solving step by step. #### 15.5", 15.5),
        ("Cost is #### $1,234.50", 1234.5),
        (r"The result is \boxed{21}", 21.0),
        (r"Final value: \boxed{$42}", 42.0),
        ("Therefore the final answer is 42", 42.0),
        ("The number here is 100", 100.0),
        ("See step-2 for details", 2.0),
        ("", None),
        (None, None),
    ],
)
def test_extract_numerical_answer(text: str | None, expected: float | None) -> None:
    result = extract_numerical_answer(text)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_parse_ground_truth_rejects_booleans_and_unparseable_strings() -> None:
    assert parse_ground_truth(15) == 15.0
    assert parse_ground_truth("Calculation... #### 1,024") == 1024.0
    assert parse_ground_truth("not a number") is None
    assert parse_ground_truth(True) is None
    assert parse_ground_truth(float("nan")) is None
    assert parse_ground_truth(float("inf")) is None


def test_save_json_handles_bare_filename_and_nested_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    bare_path = save_json({"ok": True}, "bare_results.json")
    assert bare_path.exists()
    assert json.loads(bare_path.read_text(encoding="utf-8")) == {"ok": True}

    nested_path = save_json([1, 2, 3], tmp_path / "nested" / "sub" / "data.json")
    assert nested_path.exists()


def test_load_dataset_reads_local_jsonl_and_falls_back_cleanly(tmp_path: Path) -> None:
    local_jsonl = tmp_path / "custom.jsonl"
    local_jsonl.write_text(
        '{"question": "2+2?", "ground_truth_answer": 4}\n',
        encoding="utf-8",
    )
    loaded = load_dataset(local_jsonl, allow_hf_fallback=False)
    assert len(loaded) == 1
    assert loaded[0]["ground_truth_answer"] == 4

    fallback = load_dataset(None, allow_hf_fallback=False)
    assert len(fallback) == len(FALLBACK_PROBLEMS)


def test_evaluator_principles_and_weight_isolation() -> None:
    evaluator = ConstitutionalEvaluator(LLMClient(backend="mock"))

    assert evaluator.check_accuracy("Answer: #### 10", 10.0) == 1.0
    assert evaluator.check_accuracy("Answer: #### 10", 10.005) == 1.0
    assert evaluator.check_accuracy("Answer: #### 10", 11.0) == 0.0
    assert evaluator.check_accuracy("Answer: #### 0", None) == 0.0

    high_completeness_sol = (
        "Step 1: First, calculate the cost. The cost is 3 * 20 = 60.\n"
        "Step 2: Second, calculate the sales revenue: 3 * 28 = 84.\n"
        "Step 3: Finally, we need to subtract the cost from sales: 84 - 60 = 24.\n"
        "Therefore, we get 24."
    )
    assert evaluator.check_completeness(high_completeness_sol) >= 0.7

    verif_sol = (
        "Step 1: Solve equation.\nVerification Step:\n"
        "Let's check the result by working backwards. The answer matches."
    )
    assert evaluator._heuristic_verification(verif_sol) >= 0.5

    cot = "Step 1: Solve equation by multiplying 5 * 10 = 50."
    alt = (
        "Alternative Method:\nWe can solve this differently using division. "
        "Let's work backwards from total: 50 / 10 = 5."
    )
    assert evaluator._heuristic_novelty(cot, alt) > 0.3

    assert evaluator._parse_llm_score("Score: 0.85") == pytest.approx(0.85)
    assert evaluator._parse_llm_score("1.7") == pytest.approx(1.0)
    assert evaluator._parse_llm_score("no number") == pytest.approx(0.5)

    # Custom weights in one call must not mutate subsequent default evaluations
    sols = {"cot": {"prompt": "p", "response": "#### 10"}}
    custom = evaluator.evaluate_problem(
        "p", 10.0, sols, weights={"cot": {"accuracy": 1.0, "completeness": 0.0}}
    )
    default = evaluator.evaluate_problem("p", 10.0, sols)
    assert custom["solutions"][0]["composite_score"] == pytest.approx(1.0)
    assert default["solutions"][0]["composite_score"] == pytest.approx(0.6)


def test_curation_flywheel_pipeline_and_edge_cases(tmp_path: Path) -> None:
    client = LLMClient(backend="mock")
    generator = MultiViewGenerator(client)
    evaluator = ConstitutionalEvaluator(client)
    flywheel = CurationFlywheel(generator, evaluator, output_dir=tmp_path)

    problems = FALLBACK_PROBLEMS[:2]
    progress_calls: list[tuple[int, int]] = []
    sft_data = flywheel.run_pipeline(
        problems,
        top_n_percent=1.0,
        save_intermediates=True,
        progress_callback=lambda cur, tot, _q: progress_calls.append((cur, tot)),
    )

    assert progress_calls == [(1, 2), (2, 2)]
    assert (tmp_path / "generated_solutions.json").exists()
    assert (tmp_path / "evaluation_results.json").exists()
    assert (tmp_path / "curated_sft.jsonl").exists()
    assert len(sft_data) == 2

    for item in sft_data:
        assert len(item["messages"]) == 2
        assert item["messages"][0]["role"] == "user"
        assert item["messages"][1]["role"] == "assistant"
        assert "composite_score" in item["metadata"]

    # top_n_percent=0.0 keeps 0 items; out-of-range raises ValueError
    assert flywheel.run_pipeline(problems, top_n_percent=0.0, save_intermediates=False) == []
    with pytest.raises(ValueError, match="top_n_percent"):
        flywheel.run_pipeline(problems, top_n_percent=1.5, save_intermediates=False)

    # Unparseable ground truth should not falsely match a 0 prediction
    bad_gt = [{"question": "Some unknown problem", "ground_truth_answer": "unparseable"}]
    assert flywheel.run_pipeline(bad_gt, save_intermediates=False) == []


def test_cli_headless_curation_smoke(tmp_path: Path) -> None:
    cli_main(
        [
            "--backend",
            "mock",
            "--no-hf-fallback",
            "--limit",
            "3",
            "--top-n-percent",
            "1.0",
            "--output-dir",
            str(tmp_path),
        ]
    )
    sft_file = tmp_path / "curated_sft.jsonl"
    assert sft_file.exists()
    lines = [line for line in sft_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3


def test_http_backends_default_models_and_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, object]]] = []

    class _FakeResponse:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return self._body

    def _fake_urlopen(request: urllib.request.Request, timeout: float = 30.0) -> _FakeResponse:
        del timeout
        assert request.data is not None
        payload = json.loads(request.data.decode("utf-8"))
        captured.append((request.full_url, payload))
        if "openai.com" in request.full_url:
            return _FakeResponse(
                json.dumps({"choices": [{"message": {"content": "#### 42"}}]}).encode("utf-8")
            )
        return _FakeResponse(json.dumps({"message": {"content": "#### 42"}}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    openai_client = LLMClient(backend="openai", api_key="test-key")
    assert openai_client.generate("2+2?", max_tokens=128) == "#### 42"
    assert captured[0][0] == "https://api.openai.com/v1/chat/completions"
    assert captured[0][1]["model"] == "gpt-6.2-sol"
    assert captured[0][1]["max_completion_tokens"] == 128
    assert "max_tokens" not in captured[0][1]

    ollama_client = LLMClient(backend="ollama")
    assert ollama_client.generate("2+2?", max_tokens=64) == "#### 42"
    assert captured[1][0] == "http://localhost:11434/api/chat"
    assert captured[1][1]["model"] == "qwen4:35b-a3b"
