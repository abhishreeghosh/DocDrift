from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from docdrift.cli import app as cli_app
from docdrift.web import app as web_app

client = TestClient(web_app, base_url="http://127.0.0.1")
runner = CliRunner()


def _write_project(root: Path) -> None:
    (root / "api.py").write_text(
        "def add(left, right, carry):\n"
        "    return left + right + carry\n"
        "\n"
        "def current(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "`add(1, 2)` is the old call.\n"
        "`current('ready')` is valid.\n"
        "The old helper was `removed_helper`.\n",
        encoding="utf-8",
    )


def test_ui_and_assets_are_served_from_local_app() -> None:
    page = client.get("/")
    script = client.get("/assets/app.js")
    styles = client.get("/assets/styles.css")

    assert page.status_code == 200
    assert "Choose what to check" in page.text
    assert script.status_code == 200
    assert "textContent" in script.text
    assert "innerHTML" not in script.text
    assert styles.status_code == 200


def test_api_health_and_scan_return_actionable_findings(tmp_path: Path) -> None:
    _write_project(tmp_path)

    assert client.get("/api/health").json() == {"status": "ok"}
    response = client.post(
        "/api/check",
        json={"project_path": str(tmp_path), "docs": ["README.md"]},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert [(item["rule_id"], item["line"]) for item in payload["findings"]] == [
        ("signature_mismatch", 1),
        ("stale_reference", 3),
    ]
    assert payload["findings"][0]["path"] == "README.md"
    assert "message" in payload["findings"][0]
    assert "confidence" in payload["findings"][0]


def test_api_reports_invalid_paths_and_docs_as_client_errors(tmp_path: Path) -> None:
    missing = client.post(
        "/api/check",
        json={"project_path": str(tmp_path / "does-not-exist")},
    )
    outside_docs = client.post(
        "/api/check",
        json={"project_path": str(tmp_path), "docs": ["../outside.md"]},
    )

    assert missing.status_code == 400
    assert "not a directory" in missing.json()["detail"]
    assert outside_docs.status_code == 400
    assert "escapes project root" in outside_docs.json()["detail"]


def test_api_rejects_cross_origin_and_untrusted_host_requests() -> None:
    cross_origin = client.post(
        "/api/check",
        headers={"Origin": "http://attacker.example"},
        json={"project_path": ".", "docs": ["README.md"]},
    )
    untrusted_host = TestClient(web_app, base_url="http://attacker.example").get("/")

    assert cross_origin.status_code == 403
    assert "Cross-origin" in cross_origin.json()["detail"]
    assert untrusted_host.status_code == 400


def test_serve_command_binds_only_to_loopback(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(app, *, host: str, port: int, log_level: str) -> None:
        captured.update(host=host, port=port, log_level=log_level)

    monkeypatch.setattr("uvicorn.run", fake_run)

    result = runner.invoke(cli_app, ["serve", "--port", "8123"])

    assert result.exit_code == 0
    assert captured == {"host": "127.0.0.1", "port": 8123, "log_level": "info"}


def test_check_request_requires_nonempty_project_and_docs() -> None:
    empty_project = client.post(
        "/api/check",
        json={"project_path": "", "docs": ["README.md"]},
    )
    empty_docs = client.post(
        "/api/check",
        json={"project_path": ".", "docs": []},
    )
    blank_docs_path = client.post(
        "/api/check",
        json={"project_path": ".", "docs": [""]},
    )
    blank_project = client.post(
        "/api/check",
        json={"project_path": "   ", "docs": ["README.md"]},
    )

    assert empty_project.status_code == 422
    assert empty_docs.status_code == 422
    assert blank_docs_path.status_code == 422
    assert blank_project.status_code == 422


def test_api_rejects_invalid_json() -> None:
    response = client.post(
        "/api/check",
        headers={"Content-Type": "application/json"},
        content="not-json",
    )

    assert response.status_code == 422
