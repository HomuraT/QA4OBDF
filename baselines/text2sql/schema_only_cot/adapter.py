from __future__ import annotations

from collections.abc import Callable
from typing import Any

from baselines.text2sql.common.extraction import extract_sql

ModelCall = Callable[[str], Any]


def _as_dict(model_result: Any) -> dict[str, Any]:
    if hasattr(model_result, "as_dict"):
        return model_result.as_dict()
    return model_result


def format_schema_only_cot_prompt(*, schema_sql: str, question: str) -> str:
    return (
        "You are a text-to-SQL system. Think through the schema and question before writing the SQL.\n"
        "Use fully qualified table names when the schema shows them, for example \"schema\".\"table\".\n"
        "End your response with Final SQL: followed by one executable SQL query.\n\n"
        "Database schema:\n"
        f"{schema_sql.strip()}\n\n"
        f"Question: {question.strip()}\n"
        "Let's think step by step."
    )


def generate_schema_only_cot_sql(
    *,
    schema_sql: str,
    question: str,
    call_model: ModelCall,
) -> dict[str, Any]:
    prompt = format_schema_only_cot_prompt(schema_sql=schema_sql, question=question)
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
