from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
import queue
import time
from typing import Any

from baselines.common.execution import evaluate_query_execution, summarize_query_result
from src.evaluation.sql_runner import parse_vkg_properties, run_sql


def limit_sql_for_evaluation(sql: str, *, limit: int) -> str:
    clean = sql.strip().rstrip(";")
    return f"SELECT * FROM ({clean}) AS __baseline_eval_query LIMIT {limit}"


summarize_sql_result = summarize_query_result


def _run_limited_sql_worker(
    output_queue: mp.Queue,
    *,
    duckdb_path: str,
    properties_path: str,
    sql: str,
    max_rows: int,
) -> None:
    try:
        limited_sql = limit_sql_for_evaluation(sql, limit=max_rows)
        if duckdb_path:
            import duckdb

            with duckdb.connect(duckdb_path, read_only=True) as conn:
                result = conn.execute(limited_sql)
                columns = [desc[0] for desc in result.description or []]
                rows = [
                    {col: str(val) if val is not None else "" for col, val in zip(columns, row)}
                    for row in result.fetchall()
                ]
        else:
            db_url = parse_vkg_properties(properties_path)
            rows = run_sql(db_url, limited_sql)
        output_queue.put({"status": "ok", "rows": rows})
    except Exception as exc:
        output_queue.put({"status": "error", "error": str(exc)})


def execute_sql_tool(
    sql: str,
    *,
    db_meta: dict[str, Any],
    dataset_ready_root: Path,
    max_rows: int = 1001,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    properties_path = dataset_ready_root / db_meta["root_path"] / "vkg.properties"
    duckdb_path = dataset_ready_root / db_meta["duckdb_path"] if db_meta.get("duckdb_path") else None
    output_queue: mp.Queue = mp.Queue(maxsize=1)
    process = mp.Process(
        target=_run_limited_sql_worker,
        kwargs={
            "output_queue": output_queue,
            "duckdb_path": str(duckdb_path) if duckdb_path and duckdb_path.exists() else "",
            "properties_path": str(properties_path),
            "sql": sql,
            "max_rows": max_rows,
        },
    )
    process.start()
    deadline = time.monotonic() + timeout_seconds
    result: dict[str, Any] | None = None
    while True:
        try:
            result = output_queue.get(timeout=0.05)
            break
        except queue.Empty:
            if not process.is_alive():
                break
            if time.monotonic() >= deadline:
                process.terminate()
                process.join(2)
                if process.is_alive():
                    process.kill()
                process.join()
                return summarize_query_result(
                    status="error",
                    error=f"SQL execution timed out after {timeout_seconds}s",
                )

    process.join(2)
    if result is None:
        try:
            result = output_queue.get_nowait()
        except queue.Empty:
            return summarize_query_result(status="error", error="SQL execution produced no result")

    if result.get("status") == "ok":
        rows = result.get("rows") or []
        return summarize_query_result(
            status="ok",
            rows=rows,
            result_truncated=len(rows) >= max_rows,
        )
    return summarize_query_result(status="error", error=str(result.get("error", "")))


def evaluate_sql_execution(
    *,
    gold_sql: str,
    pred_sql: str,
    execute_sql,
    max_compare_rows: int = 1000,
) -> dict[str, Any]:
    return evaluate_query_execution(
        gold_query=gold_sql,
        pred_query=pred_sql,
        execute_query=execute_sql,
        query_label="SQL",
        max_compare_rows=max_compare_rows,
    )
