import json
from pathlib import Path

from docdrift.evaluation import FindingLabel, evaluate_findings
from docdrift.models import Finding
from docdrift.project import check_project


ROOT = Path(__file__).parent.parent


def _finding(path: str, line: int, rule_id: str) -> Finding:
    return Finding(rule_id, "warning", "test", path, line, 1.0)


def test_offline_corpus_finds_planted_drift_without_false_alarms() -> None:
    corpus = ROOT / "benchmarks" / "corpus"
    expected_data = json.loads(
        (ROOT / "benchmarks" / "expected.json").read_text(encoding="utf-8")
    )
    expected = [FindingLabel(**item) for item in expected_data]

    observed = check_project(corpus, ["README.md", "drift.md"])
    result = evaluate_findings(observed, expected)

    assert (result.true_positives, result.false_positives, result.false_negatives) == (
        3,
        0,
        0,
    )
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert len(observed) == 3


def test_evaluation_uses_exact_labels_and_does_not_double_count_duplicates() -> None:
    expected = [FindingLabel("guide.md", 4, "stale_reference")]
    result = evaluate_findings(
        [
            _finding("guide.md", 4, "stale_reference"),
            _finding("guide.md", 4, "stale_reference"),
            _finding("guide.md", 5, "stale_reference"),
        ],
        expected,
    )

    assert result.to_dict() == {
        "true_positives": 1,
        "false_positives": 2,
        "false_negatives": 0,
        "precision": 1 / 3,
        "recall": 1.0,
    }


def test_evaluation_marks_metrics_undefined_when_denominators_are_zero() -> None:
    empty = evaluate_findings([], [])
    only_false_positive = evaluate_findings(
        [_finding("guide.md", 4, "stale_reference")], []
    )
    only_false_negative = evaluate_findings(
        [], [FindingLabel("guide.md", 4, "stale_reference")]
    )

    assert empty.precision is empty.recall is None
    assert only_false_positive.precision == 0.0
    assert only_false_positive.recall is None
    assert only_false_negative.precision is None
    assert only_false_negative.recall == 0.0
