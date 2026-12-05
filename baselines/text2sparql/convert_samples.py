"""Utilities for reading unified VKG samples for Text2SPARQL runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_unified_samples(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def to_dfsl_item(row: dict[str, Any]) -> dict[str, Any]:
    """Convert one unified sample to DFSL's dictionary item shape."""
    return {
        "question": row["question"],
        "query": row["sparql"],
        "entities": [],
        "relations": [],
    }
