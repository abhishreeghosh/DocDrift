from __future__ import annotations

import argparse
import json
from pathlib import Path

from docdrift.evaluation import FindingLabel, evaluate_findings
from docdrift.project import check_project


BENCHMARK_ROOT = Path(__file__).parent / "corpus"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate DocDrift against its offline known-drift corpus."
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable metrics."
    )
    arguments = parser.parse_args()

    expected_data = json.loads(
        (Path(__file__).parent / "expected.json").read_text(encoding="utf-8")
    )
    expected = [FindingLabel(**item) for item in expected_data]
    findings = check_project(BENCHMARK_ROOT, ["README.md", "drift.md"])
    result = evaluate_findings(findings, expected)
    report = {
        "corpus": "DocDrift offline known-drift corpus",
        "expected_findings": len(expected),
        "observed_findings": len(findings),
        **result.to_dict(),
    }

    if arguments.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["corpus"])
        print(f"Expected findings: {report['expected_findings']}")
        print(f"Observed findings: {report['observed_findings']}")
        print(
            "TP: {true_positives}  FP: {false_positives}  FN: {false_negatives}".format(
                **report
            )
        )
        for metric in ("precision", "recall"):
            value = report[metric]
            formatted = (
                "undefined (zero denominator)"
                if value is None
                else f"{value:.3f}"
            )
            print(f"{metric.title()}: {formatted}")
    return 0 if result.false_positives == result.false_negatives == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
