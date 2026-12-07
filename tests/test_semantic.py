from pathlib import Path

import pytest

from docdrift.models import CodeSymbol, JudgeVerdict, TextChunk
from docdrift.semantic import (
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
