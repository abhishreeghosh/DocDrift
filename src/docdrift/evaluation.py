from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

from docdrift.models import Finding


@dataclass(frozen=True)
class FindingLabel:
    path: str
    line: int
    rule_id: str


@dataclass(frozen=True)
class EvaluationResult:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def evaluate_findings(
    predicted: Iterable[Finding], expected: Iterable[FindingLabel]
) -> EvaluationResult:
    predicted_keys = [
        (finding.path, finding.line, finding.rule_id) for finding in predicted
    ]
    expected_keys = [(label.path, label.line, label.rule_id) for label in expected]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("Expected finding labels must be unique.")

    remaining_expected = set(expected_keys)
    matched = 0
    for key in predicted_keys:
        if key in remaining_expected:
            matched += 1
            remaining_expected.remove(key)
    false_positives = len(predicted_keys) - matched
    false_negatives = len(remaining_expected)
    precision_denominator = matched + false_positives
    recall_denominator = matched + false_negatives
    return EvaluationResult(
        true_positives=matched,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=(
            matched / precision_denominator if precision_denominator else None
        ),
        recall=matched / recall_denominator if recall_denominator else None,
    )
