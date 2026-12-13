from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from docdrift import __version__
from docdrift.project import check_project
from docdrift.semantic import (
    OpenAICompatibleJudge,
    OptionalDependencyError,
    SentenceTransformerEmbedder,
)

app = typer.Typer(
    name="docdrift",
    help="Find documentation drift between Python code and Markdown.",
    no_args_is_help=True,
)
console = Console()
error_console = Console(stderr=True)


def version_callback(value: bool) -> None:
    if value:
        console.print(f"DocDrift {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=version_callback, is_eager=True),
    ] = None,
) -> None:
    """Inspect project code and documentation for drift."""


@app.command()
def check(
    path: Annotated[Path, typer.Argument(help="Project directory to inspect.")] = Path("."),
    docs: Annotated[
        list[str] | None,
        typer.Option("--docs", help="Markdown file or directory (repeat to add more)."),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
    semantic: Annotated[
        bool,
        typer.Option("--semantic", help="Enable local semantic retrieval (requires --llm)."),
    ] = False,
    llm: Annotated[
        bool,
        typer.Option("--llm", help="Judge retrieved documentation/code with an LLM."),
    ] = False,
    embedding_model: Annotated[
        str,
        typer.Option("--embedding-model", help="Sentence Transformers model name."),
    ] = "sentence-transformers/all-MiniLM-L6-v2",
    llm_model: Annotated[
        str | None,
        typer.Option("--llm-model", help="LLM model; defaults to DOCDRIFT_LLM_MODEL."),
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20)] = 3,
) -> None:
    if output_format not in {"text", "json"}:
        raise typer.BadParameter("must be 'text' or 'json'", param_hint="--format")
    if semantic and not llm:
        raise typer.BadParameter("--semantic requires --llm", param_hint="--semantic")
    if llm and not semantic:
        semantic = True
    embedder = judge = None
    try:
        if semantic:
            judge = OpenAICompatibleJudge(llm_model)
            embedder = SentenceTransformerEmbedder(embedding_model)
        findings = check_project(path, docs or ["README.md"], embedder=embedder, judge=judge, top_k=top_k)
    except (OSError, ValueError, OptionalDependencyError, RuntimeError) as error:
        error_console.print(f"[red]docdrift:[/red] {error}")
        raise typer.Exit(code=2) from error

    if output_format == "json":
        console.print_json(json.dumps([finding.to_dict() for finding in findings]))
    elif findings:
        table = Table(title=f"DocDrift findings ({len(findings)})")
        table.add_column("Severity", style="yellow")
        table.add_column("Location")
        table.add_column("Rule")
        table.add_column("Finding")
        for finding in findings:
            table.add_row(
                finding.severity,
                f"{finding.path}:{finding.line}",
                finding.rule_id,
                finding.message,
            )
        console.print(table)
    else:
        console.print("[green]No documentation drift found.[/green]")

    raise typer.Exit(code=1 if findings else 0)


@app.command()
def serve(
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Local web UI port."),
    ] = 8000,
) -> None:
    """Run the local browser interface at http://127.0.0.1."""
    try:
        import uvicorn

        from docdrift.web import app as web_app
    except ImportError as error:
        error_console.print(
            "[red]docdrift:[/red] The web interface needs optional dependencies. "
            "Install them with [bold]python -m pip install 'docdrift[web]'[/bold]."
        )
        raise typer.Exit(code=2) from error

    console.print(f"DocDrift web UI: http://127.0.0.1:{port}")
    console.print("Local only; press Ctrl+C to stop.")
    uvicorn.run(web_app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    app()
