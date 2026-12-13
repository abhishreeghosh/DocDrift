# DocDrift

**Keep documentation aligned with code.**

DocDrift checks Markdown documentation against Python source. It catches stale function references and calls that no longer fit the current signature. Optional semantic retrieval and an LLM judge can also flag descriptive mismatches.

## Features

- **Offline static checks:** Parse Python with the standard-library AST without running project code.
- **Actionable findings:** Report the documentation file and line, a short explanation, confidence, and evidence.
- **Optional AI checks:** Retrieve relevant code chunks with local embeddings, then ask an explicitly enabled LLM judge to compare code and documentation.
- **Pull request checks:** A GitHub Actions workflow runs the test suite and static README check for PRs targeting `main`.

## Quick start

Requires Python 3.10 or later.

```shell
python -m pip install .
docdrift check .
```

By default, DocDrift checks `README.md`. Add other Markdown files or folders by repeating `--docs`:

```shell
docdrift check . --docs README.md --docs docs/
```

For machine-readable output:

```shell
docdrift check . --format json
```

The command exits with status `0` when no findings are reported, `1` when drift is found, and `2` for invalid input or analysis/configuration errors. Finding records include the rule, severity, message, path, line, confidence, and evidence.

## Local browser interface

Install the optional web dependencies from the repository root, then start the local UI:

```shell
python -m pip install ".[web]"
docdrift serve
```

Open the printed `http://127.0.0.1:8000` address in your browser. Enter the full path to a Python project and the Markdown paths to scan (one per line, relative to that project). For example:

```text
Project folder: C:\Users\you\Projects\my-app
Markdown paths:
README.md
docs/
```

Use `docdrift serve --port 8123` to select another local port. Stop the server with Ctrl+C. The UI runs static checks only. The server binds to `127.0.0.1`, restricts accepted hosts, rejects cross-origin requests, and serves the UI and API from one origin. It does not expose a network listener or upload source files. Treat the local service as trusted: it scans the project path you enter with your current Windows user permissions. AI checks remain available only through the opt-in CLI flags.

On Windows, if `docdrift` is not on PATH, invoke it through Python:

```powershell
py -m docdrift.cli serve
```

## Optional semantic and LLM checks

Static checks need no model downloads, credentials, or runtime network access. To enable semantic retrieval and LLM judgments, install the optional dependencies:

```shell
python -m pip install ".[ai]"
```

Then configure credentials and opt in:

```shell
# macOS/Linux
export OPENAI_API_KEY="your-key"

# PowerShell
$env:OPENAI_API_KEY = "your-key"

docdrift check . --semantic --llm
```

The first semantic run may download the embedding model. By default, DocDrift uses `sentence-transformers/all-MiniLM-L6-v2` for local embeddings and `gpt-4o-mini` as the judge model.

| Setting | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Required only when LLM judging is enabled. |
| `OPENAI_BASE_URL` | Optional OpenAI-compatible API endpoint. |
| `DOCDRIFT_LLM_MODEL` | Optional default judge model; `--llm-model` overrides it. |
| `--embedding-model` | Select a different Sentence Transformers embedding model. |
| `--top-k` | Set how many relevant code chunks are retrieved for each documentation chunk. |

`--llm` enables semantic retrieval automatically. `--semantic` alone is rejected because retrieval without a judge cannot produce a drift verdict. Documentation and code are not sent to an LLM unless `--llm` is explicitly supplied; review AI findings before acting on them.

## Scope and limitations

- The initial release analyzes Python source and Markdown documentation.
- Static checks are heuristic. Calls to external functions may be reported as stale, and descriptive behavior mismatches require the optional judge.
- Semantic retrieval uses an in-memory index; persistent or hosted vector databases are not included.
- The GitHub Actions workflow uses static checks only and does not require secrets. Extend its command with additional `--docs` options as the project adds documentation.

## Development

```shell
python -m pip install -e ".[test,web]"
python -m pytest
```

Tests use healthy and deliberately defective fixture projects. Retrieval and judge behavior are tested with fakes, so the suite does not require credentials, model downloads, or network access.

## Offline evaluation

Run the small, deterministic known-drift corpus from the repository root:

```shell
python benchmarks/run.py
python benchmarks/run.py --json
```

The corpus includes valid documentation references and planted stale-name and incompatible-signature defects. The report matches findings by documentation path, line, and rule, then counts true positives (TP), false positives (FP), and false negatives (FN). Precision is `TP / (TP + FP)` and recall is `TP / (TP + FN)`; a metric is reported as `null` in JSON (or `undefined` in text) when its denominator is zero. The benchmark exits nonzero when any false positive or false negative is observed.

This is a regression fixture, not a representative sample of real repositories and not evidence of general detection accuracy. It only measures the labeled static checks in this small corpus; it does not evaluate semantic/LLM judgments or establish live-provider behavior. Expand and independently review the corpus before using its metrics to make broader accuracy claims.
