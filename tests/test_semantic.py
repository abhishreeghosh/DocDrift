import json
import sys
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from pathlib import Path

import pytest

from docdrift.models import CodeSymbol, JudgeVerdict, TextChunk
from docdrift.semantic import (
    OpenAICompatibleJudge,
    analyze_semantically,
    chunk_markdown,
    cosine_similarity,
    parse_verdict,
    retrieve_top_k,
)


def test_chunk_markdown_tracks_lines_and_respects_size() -> None:
    chunks = chunk_markdown(Path("README.md"), "first paragraph\n\nsecond paragraph", max_chars=16)

    assert [(chunk.line, chunk.text) for chunk in chunks] == [
        (1, "first paragraph"),
        (3, "second paragraph"),
    ]
    with pytest.raises(ValueError):
        chunk_markdown(Path("README.md"), "text", max_chars=0)


def test_retrieval_returns_nearest_chunk_first() -> None:
    near = TextChunk("near", "a.py", 1)
    far = TextChunk("far", "b.py", 1)

    assert retrieve_top_k([1, 0], [(far, [0, 1]), (near, [1, 0])], 1) == [near]
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])
    with pytest.raises(ValueError):
        cosine_similarity([float("nan")], [1])
    with pytest.raises(ValueError):
        retrieve_top_k([1, 0], [(near, [1, 0])], 0)


def test_semantic_analysis_uses_retrieval_and_emits_judge_findings() -> None:
    class FakeEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0], [1.0, 0.0]]

    class FakeJudge:
        def judge(self, documentation: str, code: list[str]) -> JudgeVerdict:
            assert documentation == "The function returns a string."
            assert code == ["def run(): return 42"]
            return JudgeVerdict(True, 0.82, "The documented return type conflicts with the code.")

    symbol = CodeSymbol(
        name="run",
        qualified_name="module.run",
        path="module.py",
        line=1,
        parameters=(),
        positional_parameters=(),
        positional_only=(),
        required_positional=0,
        max_positional=0,
        keyword_only=(),
        required_keyword_only=(),
        accepts_kwargs=False,
        source="def run(): return 42",
    )

    findings = analyze_semantically(
        [TextChunk("The function returns a string.", "README.md", 3)],
        [symbol],
        FakeEmbedder(),
        FakeJudge(),
    )

    assert len(findings) == 1
    assert findings[0].rule_id == "semantic_drift"
    assert findings[0].line == 3


def test_judge_verdict_parsing_rejects_malformed_or_unbounded_values() -> None:
    assert parse_verdict(
        '{"drift": true, "confidence": 0.8, "reason": "Outdated behavior."}'
    ) == JudgeVerdict(True, 0.8, "Outdated behavior.")
    for payload in (
        "not json",
        '{"drift": "yes", "confidence": 0.8, "reason": "bad"}',
        '{"drift": true, "confidence": 2, "reason": "bad"}',
    ):
        with pytest.raises(RuntimeError):
            parse_verdict(payload)


def _install_fake_openai(
    monkeypatch: pytest.MonkeyPatch, create: Callable[[], object]
) -> tuple[list[dict[str, object]], type[Exception]]:
    calls: list[dict[str, object]] = []
    api_error = type("FakeAPIError", (Exception,), {})
    module = ModuleType("openai")

    class FakeClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create_completion)
            )

        def create_completion(self, **request: object) -> object:
            calls.append(request)
            return create()

    def fake_openai(*, api_key: str, base_url: str | None) -> FakeClient:
        calls.append({"api_key": api_key, "base_url": base_url})
        return FakeClient()

    module.APIError = api_error
    module.OpenAI = fake_openai
    monkeypatch.setitem(sys.modules, "openai", module)
    return calls, api_error


def test_openai_judge_builds_compatible_json_request_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("DOCDRIFT_LLM_MODEL", "environment-model")
    calls, _ = _install_fake_openai(
        monkeypatch,
        lambda: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"drift": true, "confidence": 0.8, "reason": "Contradiction."}'
                    )
                )
            ]
        ),
    )

    verdict = OpenAICompatibleJudge("explicit-model").judge(
        "The function returns text.", ["def value(): return 42"]
    )

    assert verdict == JudgeVerdict(True, 0.8, "Contradiction.")
    assert calls[0] == {
        "api_key": "test-key",
        "base_url": "https://example.invalid/v1",
    }
    request = calls[1]
    assert request["model"] == "explicit-model"
    assert request["response_format"] == {"type": "json_object"}
    messages = request["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    assert "untrusted evidence" in messages[0]["content"]
    assert messages[1] == {
        "role": "user",
        "content": json.dumps(
            {
                "documentation": "The function returns text.",
                "retrieved_code": ["def value(): return 42"],
            }
        ),
    }


def test_openai_judge_translates_provider_errors_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls, api_error = _install_fake_openai(
        monkeypatch,
        lambda: _raise_provider_error(api_error),
    )
    judge = OpenAICompatibleJudge()
    assert calls[0]["api_key"] == "test-key"

    with pytest.raises(RuntimeError, match="LLM judge request failed") as error:
        judge.judge("Documentation.", ["code"])

    assert "simulated provider failure" in str(error.value)


def _raise_provider_error(api_error: type[Exception]) -> object:
    raise api_error("simulated provider failure")
