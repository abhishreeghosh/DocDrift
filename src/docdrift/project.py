from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence

from docdrift.analysis import analyze_markdown, collect_symbols
from docdrift.models import Finding
from docdrift.semantic import (
    EmbeddingModel,
    Judge,
    analyze_semantically,
    chunk_markdown,
)


def discover_markdown_files(root: Path, targets: Sequence[str]) -> list[Path]:
    files: set[Path] = set()
    for target in targets:
        path = (root / target).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError as error:
            raise ValueError(f"Documentation path escapes project root: {target}") from error
        if path.is_file() and path.suffix.lower() == ".md":
            files.add(path)
        elif path.is_dir():
            files.update(path.rglob("*.md"))
        elif not path.exists():
            raise FileNotFoundError(f"Documentation path does not exist: {target}")
        else:
            raise ValueError(f"Documentation path must be a Markdown file or directory: {target}")
    return sorted(files)


def check_project(
    root: Path,
    docs: Sequence[str] = ("README.md",),
    *,
    embedder: EmbeddingModel | None = None,
    judge: Judge | None = None,
    top_k: int = 3,
) -> list[Finding]:
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Project path is not a directory: {root}")
    doc_files = discover_markdown_files(root, docs)
    if not doc_files:
        raise FileNotFoundError("No Markdown documentation files were found.")

    symbols, findings = collect_symbols(root)
    semantic_docs = []
    for path in doc_files:
        relative = path.relative_to(root)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            findings.append(
                Finding(
                    rule_id="documentation_read_error",
                    severity="warning",
                    message=f"Could not read documentation: {error}",
                    path=relative.as_posix(),
                    line=1,
                    confidence=1.0,
                )
            )
            continue
        findings.extend(analyze_markdown(relative, text, symbols))
        if embedder is not None and judge is not None:
            semantic_docs.extend(chunk_markdown(relative, text))

    if embedder is not None and judge is not None:
        findings.extend(analyze_semantically(semantic_docs, symbols, embedder, judge, top_k))
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.rule_id))
