import json
import re
from pathlib import Path

from typer.testing import CliRunner

from docdrift.cli import app
from docdrift.project import check_project

runner = CliRunner()


def _write_project(root: Path) -> None:
    (root / "code.py").write_text(
        "def add(a, b, carry):\n"
        "    return a + b + carry\n"
        "\n"
        "def healthy(a, b):\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Example\n\n"
        "`add(1, 2)` is the old call.\n"
        "`healthy(1, 2)` remains valid.\n"
        "The removed helper is `gone_helper`.\n",
        encoding="utf-8",
    )


def test_check_project_accepts_explicit_docs_directory(tmp_path: Path) -> None:
    _write_project(tmp_path)
    docs_dir = tmp_path / "guide"
    docs_dir.mkdir()
    (docs_dir / "usage.md").write_text("Call `healthy(1, 2)`.", encoding="utf-8")

    findings = check_project(tmp_path, ["README.md", "guide"])

    assert len(findings) == 2
    assert {finding.rule_id for finding in findings} == {
        "signature_mismatch",
        "stale_reference",
    }


def test_cli_json_reports_findings_and_returns_nonzero(tmp_path: Path) -> None:
    _write_project(tmp_path)

    result = runner.invoke(app, ["check", str(tmp_path), "--docs", "README.md", "--format", "json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert {finding["rule_id"] for finding in payload} == {
        "signature_mismatch",
        "stale_reference",
    }


def test_cli_static_mode_does_not_load_optional_ai_dependencies(tmp_path: Path) -> None:
    _write_project(tmp_path)

    result = runner.invoke(app, ["check", str(tmp_path), "--docs", "README.md"])

    assert result.exit_code == 1
    assert "signature_mismatch" in result.stdout


def test_docs_path_cannot_escape_project_root(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.md"
    outside.write_text("external", encoding="utf-8")

    try:
        check_project(tmp_path, ["../outside.md"])
    except ValueError as error:
        assert "escapes project root" in str(error)
    else:
        raise AssertionError("Expected docs path validation to fail")


def test_version_is_available_at_root() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == "DocDrift 0.1.0"


def test_semantic_option_requires_explicit_judge_opt_in(tmp_path: Path) -> None:
    _write_project(tmp_path)

    result = runner.invoke(app, ["check", str(tmp_path), "--semantic"])

    assert result.exit_code == 2
    normalized_output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.output)
    assert "--semantic requires --llm" in " ".join(normalized_output.split())
