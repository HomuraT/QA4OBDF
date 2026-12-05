"""Main evaluation logic: load samples, run SQL & SPARQL, compare, write reports."""

from __future__ import annotations

import json
import shutil
from decimal import Decimal, InvalidOperation
from pathlib import Path

from loguru import logger

from src.evaluation.result_comparator import evaluate_result_tables, label_table_diff
from src.evaluation.sparql_client import create_sparql_client, run_sparql
from src.evaluation.sql_runner import open_mysql_connection, parse_vkg_properties, run_sql_on_conn

# VKG 文件清单：评测完成后一并复制到评估目录，方便集中查阅
_VKG_FILES_TO_COPY = [
    "ir_full.ttl",
    "vkg.ttl",
    "vkg.obda",
    "vkg.properties",
    "samples_with_sparql.jsonl",
    "r2rml.ttl",
]


def _pick_diff_log_sample(
    diff_rows: list[dict[str, str]],
    all_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Return one row for mismatch logging.

    Prefer a true one-sided diff row. If this side has no diff rows but does have
    results, fall back to the first original row so the log remains readable in
    superset/subset mismatches.
    """
    if diff_rows:
        return diff_rows[:1]
    if all_rows:
        return all_rows[:1]
    return []


def _is_empty_like_sql_value(value: str) -> bool:
    return value.strip() == ""


def _is_zero_like_sql_value(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    try:
        return Decimal(text) == 0
    except InvalidOperation:
        return False


def _classify_sql_result(sql_rows: list[dict[str, str]]) -> dict[str, bool]:
    if not sql_rows:
        return {
            "zero_rows": True,
            "all_zero_or_empty_values": False,
            "zero_or_empty_result": True,
        }

    all_zero_or_empty_values = all(
        all(
            _is_empty_like_sql_value(value) or _is_zero_like_sql_value(value)
            for value in row.values()
        )
        for row in sql_rows
    )
    return {
        "zero_rows": False,
        "all_zero_or_empty_values": all_zero_or_empty_values,
        "zero_or_empty_result": all_zero_or_empty_values,
    }


def evaluate(
    db_name: str,
    vkg_dir: str | Path,
    sparql_endpoint_url: str,
    output_dir: str | Path,
    dataset: str = "spider",
) -> Path:
    """Run evaluation for a single db_name.

    Parameters
    ----------
    db_name:
        Database name, e.g. ``spider_aan_1``.
    vkg_dir:
        Directory containing ``samples_with_sparql.jsonl`` and ``vkg.properties``.
    sparql_endpoint_url:
        URL of the running Ontop SPARQL endpoint, e.g. ``http://localhost:8088/sparql``.
    output_dir:
        Root output directory. Results are written to ``{output_dir}/{dataset}/{db_name}/``.
    dataset:
        Dataset subdirectory name, default ``spider``.

    Returns
    -------
    Path
        The directory where results were written.
    """
    vkg_dir = Path(vkg_dir)
    samples_path = vkg_dir / "samples_with_sparql.jsonl"
    properties_path = vkg_dir / "vkg.properties"

    db_url = parse_vkg_properties(properties_path)

    samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    logger.info(f"[{db_name}] 共 {len(samples)} 条样本，开始评测")

    out_dir = Path(output_dir) / dataset / db_name
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"

    total = len(samples)
    n_match = 0
    n_mismatch = 0
    n_error = 0
    n_sql_zero_rows = 0
    n_sql_all_zero_or_empty_values = 0
    n_sql_zero_or_empty = 0
    sql_zero_row_sample_ids: list[str] = []
    sql_all_zero_or_empty_value_sample_ids: list[str] = []
    sql_zero_or_empty_sample_ids: list[str] = []

    with results_path.open("w", encoding="utf-8") as fout, \
            open_mysql_connection(db_url) as conn, \
            create_sparql_client() as sparql_client:
        for i, sample in enumerate(samples, 1):
            sample_id = sample.get("id", f"sample_{i}")
            sql = sample.get("query", "")
            sparql = sample.get("sparql") or ""

            record: dict = {
                "id": sample_id,
                "question": sample.get("question", ""),
                "sql": sql,
                "sparql": sparql,
                "sql_shape": {"rows": 0, "columns": []},
                "sparql_shape": {"rows": 0, "columns": []},
                "sql_result_profile": {
                    "zero_rows": False,
                    "all_zero_or_empty_values": False,
                    "zero_or_empty_result": False,
                },
                "match": False,
                "status": "ok",
                "error": None,
                "diff_summary": None,
            }

            # --- execute SQL ---
            sql_rows: list[dict] = []
            try:
                sql_rows = run_sql_on_conn(conn, sql)
                record["sql_shape"] = {
                    "rows": len(sql_rows),
                    "columns": list(sql_rows[0].keys()) if sql_rows else [],
                }
                sql_result_profile = _classify_sql_result(sql_rows)
                record["sql_result_profile"] = sql_result_profile
                if sql_result_profile["zero_rows"]:
                    n_sql_zero_rows += 1
                    sql_zero_row_sample_ids.append(str(sample_id))
                if sql_result_profile["all_zero_or_empty_values"]:
                    n_sql_all_zero_or_empty_values += 1
                    sql_all_zero_or_empty_value_sample_ids.append(str(sample_id))
                if sql_result_profile["zero_or_empty_result"]:
                    n_sql_zero_or_empty += 1
                    sql_zero_or_empty_sample_ids.append(str(sample_id))
            except Exception as e:
                record["status"] = "sql_error"
                record["error"] = str(e)
                logger.warning(f"[{db_name}] [{sample_id}] SQL 执行失败: {e}")
                n_error += 1
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            # --- execute SPARQL ---
            sparql_rows: list[dict] = []
            try:
                sparql_rows = run_sparql(sparql_endpoint_url, sparql, client=sparql_client)
                record["sparql_shape"] = {
                    "rows": len(sparql_rows),
                    "columns": list(sparql_rows[0].keys()) if sparql_rows else [],
                }
            except Exception as e:
                record["status"] = "sparql_error"
                record["error"] = str(e)
                logger.warning(f"[{db_name}] [{sample_id}] SPARQL 执行失败（计为不一致）: {e}")
                n_mismatch += 1
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            # --- compare ---
            table_evaluation = evaluate_result_tables(sql_rows, sparql_rows, max_compare_rows=None)
            match = table_evaluation["match"]
            diff_summary = label_table_diff(
                table_evaluation["diff"],
                left_label="sql",
                right_label="sparql",
            )
            record["match"] = match
            if not match:
                record["diff_summary"] = diff_summary
            if match:
                n_match += 1
                logger.debug(f"[{db_name}] [{sample_id}] ✓ 一致")
            else:
                n_mismatch += 1
                logger.debug(
                    f"[{db_name}] [{sample_id}] ✗ 不一致 "
                    f"sql={len(sql_rows)}行 sparql={len(sparql_rows)}行"
                )
                sql_side_sample = _pick_diff_log_sample(diff_summary["sql_only_sample"], sql_rows)
                sparql_side_sample = _pick_diff_log_sample(diff_summary["sparql_only_sample"], sparql_rows)
                if sql_side_sample or sparql_side_sample:
                    logger.debug(
                        f"[{db_name}] [{sample_id}] 首个差异样本 "
                        f"sql_side={sql_side_sample} "
                        f"sparql_side={sparql_side_sample}"
                    )

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            if i % 10 == 0 or i == total:
                logger.info(
                    f"[{db_name}] 进度 {i}/{total} | "
                    f"一致: {n_match} | 不一致: {n_mismatch} | 错误: {n_error}"
                )

    match_rate = round(n_match / total, 4) if total else 0.0
    summary = {
        "db_name": db_name,
        "dataset": dataset,
        "total": total,
        "match": n_match,
        "mismatch": n_mismatch,
        "error": n_error,
        "match_rate": match_rate,
        "sql_zero_row_samples": n_sql_zero_rows,
        "sql_all_zero_or_empty_value_samples": n_sql_all_zero_or_empty_values,
        "sql_zero_or_empty_samples": n_sql_zero_or_empty,
        "sql_zero_row_sample_ids": sql_zero_row_sample_ids,
        "sql_all_zero_or_empty_value_sample_ids": sql_all_zero_or_empty_value_sample_ids,
        "sql_zero_or_empty_sample_ids": sql_zero_or_empty_sample_ids,
        "sql_zero_row_ratio": round(n_sql_zero_rows / total, 4) if total else 0.0,
        "sql_zero_or_empty_ratio": round(n_sql_zero_or_empty / total, 4) if total else 0.0,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        f"[{db_name}] 评测完成 | 总数: {total} | 一致率: {match_rate:.1%} | "
        f"一致: {n_match} | 不一致: {n_mismatch} | 错误: {n_error}"
    )

    # 将 VKG 核心文件复制到评估目录，方便集中查阅
    for fname in _VKG_FILES_TO_COPY:
        src = vkg_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    logger.info(f"VKG 文件已同步到评估目录: {out_dir}")

    logger.info(f"结果已写入: {out_dir}")
    return out_dir
