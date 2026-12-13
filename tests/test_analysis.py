from pathlib import Path

from docdrift.analysis import analyze_markdown, collect_symbols


def test_collect_symbols_preserves_python_signature_details(tmp_path: Path) -> None:
    (tmp_path / "module.py").write_text(
        "async def fetch(item, /, limit=10, *, required, optional=False, **options):\n"
        "    return item\n"
        "\n"
        "class Service:\n"
        "    def save(self, value):\n"
        "        return value\n",
        encoding="utf-8",
    )

    symbols, findings = collect_symbols(tmp_path)

    assert findings == []
    fetch = next(symbol for symbol in symbols if symbol.name == "fetch")
    assert fetch.parameters == (
        "item",
        "limit",
        "required",
        "optional",
        "**options",
    )
    assert fetch.required_positional == 1
    assert fetch.max_positional == 2
    assert fetch.required_keyword_only == ("required",)
    assert any(symbol.qualified_name == "module.Service.save" for symbol in symbols)


def test_static_checks_find_stale_names_and_incompatible_calls(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text(
        "def add(left, right, carry):\n"
        "    return left + right + carry\n"
        "\n"
        "def optional(value, extra=0):\n"
        "    return value + extra\n"
        "\n"
        "def keyword(value, extra=0):\n"
        "    return value + extra\n",
        encoding="utf-8",
    )
    symbols, _ = collect_symbols(tmp_path)

    findings = analyze_markdown(
        Path("README.md"),
        "Use `add(1, 2)` for addition.\n"
        "The old helper is `removed_helper`.\n"
        "`optional(1)` still works.\n"
        "`keyword(value=1)` still works.\n"
        "The builtin `print('done')` is unrelated.\n",
        symbols,
    )

    assert [(finding.rule_id, finding.line) for finding in findings] == [
        ("signature_mismatch", 1),
        ("stale_reference", 2),
    ]


def test_parenthetical_prose_is_not_treated_as_function_calls(
    tmp_path: Path,
) -> None:
    (tmp_path / "module.py").write_text(
        "def run(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    symbols, _ = collect_symbols(tmp_path)
    findings = analyze_markdown(
        Path("README.md"),
        "True positives (TP) and false positives (FP) are counts.\n"
        "JSON (or null) represents an undefined metric.\n"
        "The expression `TP / (TP + FP)` is a precision formula.\n",
        symbols,
    )

    assert findings == []
    assert [
        finding.rule_id
        for finding in analyze_markdown(
            Path("README.md"), "`run (1, 2)` is invalid.\n", symbols
        )
    ] == ["signature_mismatch"]


def test_method_calls_ignore_implicit_receiver_but_respect_positional_only(
    tmp_path: Path,
) -> None:
    (tmp_path / "module.py").write_text(
        "class Service:\n"
        "    def save(self, value):\n"
        "        return value\n"
        "\n"
        "def positional(item, /, required):\n"
        "    return item, required\n",
        encoding="utf-8",
    )
    symbols, _ = collect_symbols(tmp_path)

    findings = analyze_markdown(
        Path("README.md"),
        "`save('value')` is valid.\n"
        "`positional(item=1, required=2)` is not valid.\n",
        symbols,
    )

    assert [(finding.rule_id, finding.line) for finding in findings] == [
        ("signature_mismatch", 2)
    ]


def test_collect_symbols_finds_nested_functions_and_conditional_methods(
    tmp_path: Path,
) -> None:
    (tmp_path / "module.py").write_text(
        "def outer(value):\n"
        "    def inner(required, *, flag):\n"
        "        return required, flag\n"
        "    return inner(value, flag=True)\n"
        "\n"
        "class Service:\n"
        "    if True:\n"
        "        def save(self, value):\n"
        "            return value\n",
        encoding="utf-8",
    )

    symbols, findings = collect_symbols(tmp_path)

    assert findings == []
    inner = next(symbol for symbol in symbols if symbol.name == "inner")
    save = next(symbol for symbol in symbols if symbol.name == "save")
    assert inner.qualified_name == "module.outer.inner"
    assert inner.required_keyword_only == ("flag",)
    assert save.qualified_name == "module.Service.save"
    assert save.parameters == ("value",)


def test_unparseable_python_is_reported(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def unfinished(:\n", encoding="utf-8")

    symbols, findings = collect_symbols(tmp_path)

    assert symbols == []
    assert findings[0].rule_id == "source_parse_error"
    assert findings[0].path == "broken.py"
