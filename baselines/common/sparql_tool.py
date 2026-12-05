from __future__ import annotations

from typing import Any

from baselines.common.execution import evaluate_query_execution, summarize_query_result
from src.evaluation.sparql_client import run_sparql


def execute_sparql_tool(
    sparql: str,
    *,
    endpoint_url: str,
    max_rows: int = 1001,
    read_timeout_s: float | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    try:
        rows = run_sparql(
            endpoint_url, sparql, read_timeout_s=read_timeout_s, max_retries=max_retries
        )
    except Exception as exc:
        return summarize_query_result(status="error", error=str(exc))
    return summarize_query_result(
        status="ok",
        rows=rows,
        result_truncated=len(rows) >= max_rows,
    )


def evaluate_sparql_execution(
    *,
    gold_sparql: str,
    pred_sparql: str,
    execute_sparql,
    max_compare_rows: int = 1000,
) -> dict[str, Any]:
    return evaluate_query_execution(
        gold_query=gold_sparql,
        pred_query=pred_sparql,
        execute_query=execute_sparql,
        query_label="SPARQL",
        max_compare_rows=max_compare_rows,
    )
