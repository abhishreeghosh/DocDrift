from __future__ import annotations

import ast
import builtins
import re
from pathlib import Path

from docdrift.models import CodeSymbol, Finding

_CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*\(([^()\n]*)\)")
_INLINE_CODE_RE = re.compile(r"`+([^`]+)`+")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_]\w*$")
_IGNORED_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}

_BUILTIN_NAMES = set(dir(builtins))


def discover_python_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.py")
        if not any(part in _IGNORED_DIRS for part in path.relative_to(root).parts)
    )


def _function_parameters(arguments: ast.arguments) -> tuple[str, ...]:
    names = [arg.arg for arg in arguments.posonlyargs + arguments.args]
    if arguments.vararg is not None:
        names.append(f"*{arguments.vararg.arg}")
    names.extend(arg.arg for arg in arguments.kwonlyargs)
    if arguments.kwarg is not None:
        names.append(f"**{arguments.kwarg.arg}")
    return tuple(names)


def _visit_functions(
    body: list[ast.stmt], module: str, root: Path, source: str, output: list[CodeSymbol]
) -> None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            positional = args.posonlyargs + args.args
            required_positional = len(positional) - len(args.defaults)
            max_positional = None if args.vararg is not None else len(positional)
            required_keyword_only = tuple(
                arg.arg
                for arg, default in zip(args.kwonlyargs, args.kw_defaults)
                if default is None
            )
            segment = ast.get_source_segment(source, node) or ""
            output.append(
                CodeSymbol(
                    name=node.name,
                    qualified_name=f"{module}.{node.name}",
                    path=root.as_posix(),
                    line=node.lineno,
                    parameters=_function_parameters(args),
                    positional_parameters=tuple(
                        arg.arg for arg in args.posonlyargs + args.args
                    ),
                    positional_only=tuple(arg.arg for arg in args.posonlyargs),
                    required_positional=required_positional,
                    max_positional=max_positional,
                    keyword_only=tuple(arg.arg for arg in args.kwonlyargs),
                    required_keyword_only=required_keyword_only,
                    accepts_kwargs=args.kwarg is not None,
                    source=segment,
                )
            )
        elif isinstance(node, ast.ClassDef):
            _visit_class_methods(node, f"{module}.{node.name}", root, source, output)


def _visit_class_methods(
    node: ast.ClassDef, module: str, root: Path, source: str, output: list[CodeSymbol]
) -> None:
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = child.args
            positional = args.posonlyargs + args.args
            decorator_names = {
                decorator.id
                if isinstance(decorator, ast.Name)
                else decorator.attr
                if isinstance(decorator, ast.Attribute)
                else ""
                for decorator in child.decorator_list
            }
            implicit_receiver = (
                "staticmethod" not in decorator_names
                and bool(positional)
                and positional[0].arg in {"self", "cls"}
            )
            effective_positional = positional[int(implicit_receiver) :]
            parameter_names = [arg.arg for arg in effective_positional]
            if args.vararg is not None:
                parameter_names.append(f"*{args.vararg.arg}")
            parameter_names.extend(arg.arg for arg in args.kwonlyargs)
            if args.kwarg is not None:
                parameter_names.append(f"**{args.kwarg.arg}")
            required_positional = (
                len(positional) - len(args.defaults) - int(implicit_receiver)
            )
            max_positional = None if args.vararg is not None else len(positional)
            if max_positional is not None:
                max_positional -= int(implicit_receiver)
            required_keyword_only = tuple(
                arg.arg
                for arg, default in zip(args.kwonlyargs, args.kw_defaults)
                if default is None
            )
            output.append(
                CodeSymbol(
                    name=child.name,
                    qualified_name=f"{module}.{child.name}",
                    path=root.as_posix(),
                    line=child.lineno,
                    parameters=tuple(parameter_names),
                    positional_parameters=tuple(
                        arg.arg for arg in effective_positional
                    ),
                    positional_only=tuple(
                        arg.arg
                        for arg in args.posonlyargs
                        if not (implicit_receiver and arg is positional[0])
                    ),
                    required_positional=required_positional,
                    max_positional=max_positional,
                    keyword_only=tuple(arg.arg for arg in args.kwonlyargs),
                    required_keyword_only=required_keyword_only,
                    accepts_kwargs=args.kwarg is not None,
                    source=ast.get_source_segment(source, child) or "",
                )
            )


def collect_symbols(root: Path) -> tuple[list[CodeSymbol], list[Finding]]:
    symbols: list[CodeSymbol] = []
    findings: list[Finding] = []
    for file_path in discover_python_files(root):
        relative = file_path.relative_to(root)
        try:
            source = file_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(relative))
        except (OSError, UnicodeError, SyntaxError) as error:
            findings.append(
                Finding(
                    rule_id="source_parse_error",
                    severity="warning",
                    message=f"Could not inspect Python source: {error}",
                    path=relative.as_posix(),
                    line=1,
                    confidence=1.0,
                )
            )
            continue
        module = relative.with_suffix("").as_posix().replace("/", ".")
        _visit_functions(tree.body, module, relative, source, symbols)
    return symbols, findings


def _call_arguments(argument_text: str) -> tuple[int, set[str]] | None:
    try:
        expression = ast.parse(f"_docdrift_call({argument_text})", mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(expression, ast.Call) or any(
        isinstance(argument, ast.Starred) for argument in expression.args
    ):
        return None
    if any(keyword.arg is None for keyword in expression.keywords):
        return None
    return len(expression.args), {keyword.arg for keyword in expression.keywords}


def _call_is_invalid(symbol: CodeSymbol, argument_text: str) -> bool:
    parsed = _call_arguments(argument_text)
    if parsed is None:
        return False
    positional_count, keyword_names = parsed
    if symbol.max_positional is not None and positional_count > symbol.max_positional:
        return True
    accepted_keywords = set(symbol.keyword_only) | (
        set(symbol.positional_parameters) - set(symbol.positional_only)
    )
    if not symbol.accepts_kwargs and not keyword_names.issubset(accepted_keywords):
        return True
    supplied_positionals = set(symbol.positional_parameters[:positional_count])
    if keyword_names & supplied_positionals:
        return True
    supplied_parameters = keyword_names | supplied_positionals
    required_positional = set(
        symbol.positional_parameters[: symbol.required_positional]
    )
    if not required_positional.issubset(supplied_parameters):
        return True
    return not set(symbol.required_keyword_only).issubset(supplied_parameters)


def _references(line: str) -> list[tuple[str, str, bool]]:
    references: list[tuple[str, str, bool]] = []
    inline_spans = [match.span() for match in _INLINE_CODE_RE.finditer(line)]
    for match in _CALL_RE.finditer(line):
        in_code = any(start <= match.start() < end for start, end in inline_spans)
        references.append((match.group(1), match.group(2), in_code))
    for match in _INLINE_CODE_RE.finditer(line):
        token = match.group(1).strip()
        if (
            _IDENTIFIER_RE.fullmatch(token)
            and "_" in token
            and not token.isupper()
        ):
            references.append((token, "", True))
    return references


def analyze_markdown(
    path: Path, text: str, symbols: list[CodeSymbol]
) -> list[Finding]:
    by_name: dict[str, list[CodeSymbol]] = {}
    for symbol in symbols:
        by_name.setdefault(symbol.name, []).append(symbol)

    findings: list[Finding] = []
    seen: set[tuple[str, int, str]] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        for name, argument_text, in_code in _references(line):
            candidates = by_name.get(name, [])
            if not candidates:
                if name in _BUILTIN_NAMES:
                    continue
                key = ("stale_reference", line_number, name)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        Finding(
                            rule_id="stale_reference",
                            severity="warning",
                            message=f"Documented function `{name}` was not found in scanned Python source.",
                            path=path.as_posix(),
                            line=line_number,
                            confidence=0.75 if in_code else 0.6,
                            evidence=line.strip(),
                        )
                    )
                continue

            if not argument_text.strip():
                continue
            invalid_candidates = [
                candidate
                for candidate in candidates
                if _call_is_invalid(candidate, argument_text)
            ]
            if len(invalid_candidates) == len(candidates):
                current = ", ".join(
                    f"{candidate.qualified_name}({', '.join(candidate.parameters)})"
                    for candidate in candidates
                )
                key = ("signature_mismatch", line_number, name)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        Finding(
                            rule_id="signature_mismatch",
                            severity="warning",
                            message=f"Documented call to `{name}` does not match the current signature: {current}.",
                            path=path.as_posix(),
                            line=line_number,
                            confidence=0.9 if in_code else 0.75,
                            evidence=line.strip(),
                        )
                    )
    return findings
