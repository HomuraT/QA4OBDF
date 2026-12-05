"""In-process Text2SPARQL result objects shared by runner and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Text2SparqlResult:
    pred_sparql: str
    raw_output: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    model_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved_examples: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @property
    def model_call_count(self) -> int:
        return len(self.model_calls)
