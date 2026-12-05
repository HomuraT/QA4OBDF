from __future__ import annotations

from collections.abc import Callable
from typing import Any

from baselines.text2sql.common.extraction import extract_sql

ModelCall = Callable[[str], Any]


def _as_dict(model_result: Any) -> dict[str, Any]:
    if hasattr(model_result, "as_dict"):
        return model_result.as_dict()
    return model_result


def format_schema_only_prompt(*, schema_sql: str, question: str) -> str:
    return (
        "You are a text-to-SQL system. Return only one SQL query, no explanation.\n\n"
        "Database schema:\n"
        f"{schema_sql.strip()}\n\n"
        f"Question: {question.strip()}\n"
        "SQL:"
    )


def generate_schema_only_sql(
    *,
    schema_sql: str,
    question: str,
    call_model: ModelCall,
) -> dict[str, Any]:
    prompt = format_schema_only_prompt(schema_sql=schema_sql, question=question)
    model_result = _as_dict(call_model(prompt))
    raw_output = model_result.get("content", "")
    return {
        "raw_output": raw_output,
        "pred_sql": extract_sql(raw_output),
        "latency_seconds": model_result.get("latency_seconds"),
        "usage": model_result.get("usage") or {},
        "retrieved_examples": [],
        "retrieved_schema_chunks": [],
        "retrieval": {},
        "tool_calls": [],
    }
