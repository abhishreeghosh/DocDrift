from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    path: str
    line: int
    confidence: float
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CodeSymbol:
    name: str
    qualified_name: str
    path: str
    line: int
    parameters: tuple[str, ...]
    positional_parameters: tuple[str, ...]
    positional_only: tuple[str, ...]
    required_positional: int
    max_positional: int | None
    keyword_only: tuple[str, ...]
    required_keyword_only: tuple[str, ...]
    accepts_kwargs: bool
    source: str


@dataclass(frozen=True)
class TextChunk:
    text: str
    path: str
    line: int


@dataclass(frozen=True)
class JudgeVerdict:
    drift: bool
    confidence: float
    reason: str
