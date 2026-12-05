from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.evaluation.result_comparator import evaluate_result_tables, label_table_diff


def summarize_query_result(
    *,
    status: str,
    rows: list[dict[str, str]] | None = None,
    error: str | None = None,
    max_rows: int = 5,
    result_truncated: bool = False,
) -> dict[str, Any]:
    rows = rows or []
    return {
        "status": status,
        "row_count": len(rows),
        "sample_rows": rows[:max_rows],
        "error": error,
        "rows": rows,
        "result_truncated": result_truncated,
    }


def _without_full_rows(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != "rows"}


def evaluate_query_execution(
    *,
    gold_query: str,
    pred_query: str,
    execute_query: Callable[[str], dict[str, Any]],
    query_label: str = "query",
    max_compare_rows: int = 1000,
) -> dict[str, Any]:
    label = query_label.strip() or "query"
    gold_execution = (
        execute_query(gold_query)
        if gold_query
        else summarize_query_result(status="error", error=f"empty gold {label}")
    )
    pred_execution = (
        execute_query(pred_query)
        if pred_query
        else summarize_query_result(status="error", error=f"empty predicted {label}")
    )

    execution_error = None
    if gold_execution.get("status") != "ok":
        execution_error = f"gold {label} error: {gold_execution.get('error')}"
    if pred_execution.get("status") != "ok":
        pred_error = f"pred {label} error: {pred_execution.get('error')}"
        execution_error = f"{execution_error}; {pred_error}" if execution_error else pred_error
    if gold_execution.get("result_truncated") or pred_execution.get("result_truncated"):
        truncated_error = (
            "result set too large to compare: "
            f"gold_truncated={bool(gold_execution.get('result_truncated'))} "
            f"pred_truncated={bool(pred_execution.get('result_truncated'))} "
            f"max_compare_rows={max_compare_rows}"
        )
        execution_error = f"{execution_error}; {truncated_error}" if execution_error else truncated_error

    diff: dict[str, Any] = {}
    execution_match = False
    table_similarity_score = None
    if (
        gold_execution.get("status") == "ok"
        and pred_execution.get("status") == "ok"
        and execution_error is None
    ):
        gold_rows = gold_execution.get("rows", gold_execution.get("sample_rows", []))
        pred_rows = pred_execution.get("rows", pred_execution.get("sample_rows", []))
        table_evaluation = evaluate_result_tables(
            gold_rows,
            pred_rows,
            max_compare_rows=max_compare_rows,
        )
        execution_match = table_evaluation["match"]
        execution_error = table_evaluation["error"]
        table_similarity_score = table_evaluation["table_similarity_score"]
        diff = label_table_diff(
            table_evaluation["diff"],
            left_label="gold",
            right_label="pred",
        )

    return {
        "execution_match": execution_match,
        "execution_error": execution_error,
        "table_similarity_score": table_similarity_score,
        "gold_execution": _without_full_rows(gold_execution),
        "pred_execution": _without_full_rows(pred_execution),
        "execution_diff": diff if not execution_match else {},
    }
