"""Batch evaluation for outputs/vkg_dataset_ready samples."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from src.evaluation.ports import _find_free_port
from src.evaluation.evaluator import evaluate
from src.ontop.endpoint import OntopEndpoint

_REQUIRED_INPUT_FILES = [
    "samples_with_sparql.jsonl",
    "vkg.properties",
    "vkg.ttl",
    "vkg.obda",
]

_DATASET_NAMES = ("bird", "spider")


def _count_rdf_objects(content: str, rdf_type: str) -> int:
    pattern = f"a vkgir:{rdf_type}\\s*[;.]"
    return len(re.findall(pattern, content))


def _get_db_metadata(vkg_dir: Path) -> dict[str, Any]:
    ir_file = vkg_dir / "ir_full.ttl"
    if not ir_file.exists():
        return {
            "table_count": 0,
            "column_count": 0,
            "fk_count": 0,
            "source": "not_found",
        }

    content = ir_file.read_text(encoding="utf-8")
    return {
        "table_count": _count_rdf_objects(content, "Table"),
        "column_count": _count_rdf_objects(content, "Column"),
        "fk_count": _count_rdf_objects(content, "ForeignKey"),
        "source": "ir_full.ttl",
    }


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _format_sample_ids(sample_ids: list[str]) -> str:
    return "; ".join(sample_ids)


def discover_dataset_ready_dirs(
    input_dir: Path,
    dataset: str | None = None,
    db_name: str | None = None,
) -> list[tuple[str, str, Path]]:
    datasets = _DATASET_NAMES if dataset in (None, "", "all") else (dataset,)
    discovered: list[tuple[str, str, Path]] = []

    for dataset_name in datasets:
        dataset_dir = input_dir / dataset_name
        if not dataset_dir.is_dir():
            logger.warning("数据集目录不存在，跳过: {}", dataset_dir)
            continue

        for db_dir in sorted(dataset_dir.iterdir()):
            if not db_dir.is_dir():
                continue
            if db_name and db_dir.name != db_name:
                continue
            discovered.append((dataset_name, db_dir.name, db_dir))

    return discovered


def _build_row(
    *,
    dataset: str,
    db_name: str,
    meta: dict[str, Any],
    total_samples: int,
    status: str,
    result_dir: Path,
    log_path: Path,
    matched_samples: int = 0,
    mismatched_samples: int = 0,
    error_samples: int = 0,
    sql_zero_row_samples: int = 0,
    sql_all_zero_or_empty_value_samples: int = 0,
    sql_zero_or_empty_samples: int = 0,
    sql_zero_row_sample_ids: list[str] | None = None,
    sql_all_zero_or_empty_value_sample_ids: list[str] | None = None,
    sql_zero_or_empty_sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    sql_zero_row_sample_ids = sql_zero_row_sample_ids or []
    sql_all_zero_or_empty_value_sample_ids = sql_all_zero_or_empty_value_sample_ids or []
    sql_zero_or_empty_sample_ids = sql_zero_or_empty_sample_ids or []
    valid_samples = max(total_samples - error_samples, 0)
    match_rate = round((matched_samples / total_samples * 100) if total_samples else 0.0, 2)
    accuracy = round((matched_samples / valid_samples * 100) if valid_samples else 0.0, 2)
    sql_zero_row_ratio = round((sql_zero_row_samples / total_samples * 100) if total_samples else 0.0, 2)
    sql_zero_or_empty_ratio = round((sql_zero_or_empty_samples / total_samples * 100) if total_samples else 0.0, 2)
    return {
        "db_name": db_name,
        "dataset": dataset,
        "table_count": meta["table_count"],
        "column_count": meta["column_count"],
        "fk_count": meta["fk_count"],
        "total_samples": total_samples,
        "matched_samples": matched_samples,
        "mismatched_samples": mismatched_samples,
        "error_samples": error_samples,
        "valid_samples": valid_samples,
        "sql_zero_row_samples": sql_zero_row_samples,
        "sql_all_zero_or_empty_value_samples": sql_all_zero_or_empty_value_samples,
        "sql_zero_or_empty_samples": sql_zero_or_empty_samples,
        "sql_zero_row_sample_ids": sql_zero_row_sample_ids,
        "sql_all_zero_or_empty_value_sample_ids": sql_all_zero_or_empty_value_sample_ids,
        "sql_zero_or_empty_sample_ids": sql_zero_or_empty_sample_ids,
        "sql_zero_row_ratio_%": sql_zero_row_ratio,
        "sql_zero_or_empty_ratio_%": sql_zero_or_empty_ratio,
        "match_rate_%": match_rate,
        "accuracy_%": accuracy,
        "status": status,
        "result_dir": str(result_dir),
        "log_path": str(log_path),
    }


def _evaluate_one_db(
    *,
    dataset: str,
    db_name: str,
    vkg_dir: Path,
    result_dir_root: Path,
    port: int | None,
    force_ontop: bool,
) -> dict[str, Any]:
    meta = _get_db_metadata(vkg_dir)
    samples_path = vkg_dir / "samples_with_sparql.jsonl"
    total_samples = _count_jsonl_rows(samples_path)
    result_dir = result_dir_root / dataset / db_name
    log_path = result_dir / "ontop_endpoint.log"

    missing_files = [name for name in _REQUIRED_INPUT_FILES if not (vkg_dir / name).exists()]
    if missing_files:
        logger.warning("[{}/{}] 缺少评测输入文件: {}", dataset, db_name, missing_files)
        return _build_row(
            dataset=dataset,
            db_name=db_name,
            meta=meta,
            total_samples=total_samples,
            status="missing_input",
            result_dir=result_dir,
            log_path=log_path,
            error_samples=total_samples,
        )

    endpoint_port = port or _find_free_port()
    try:
        with OntopEndpoint(
            vkg_dir=vkg_dir,
            port=endpoint_port,
            log_path=log_path,
            force=force_ontop,
        ) as endpoint:
            try:
                out_dir = evaluate(
                    db_name=db_name,
                    vkg_dir=vkg_dir,
                    sparql_endpoint_url=endpoint.sparql_url,
                    output_dir=result_dir_root,
                    dataset=dataset,
                )
            except Exception:
                logger.exception("[{}/{}] 样本评测失败", dataset, db_name)
                return _build_row(
                    dataset=dataset,
                    db_name=db_name,
                    meta=meta,
                    total_samples=total_samples,
                    status="evaluation_failed",
                    result_dir=result_dir,
                    log_path=log_path,
                    error_samples=total_samples,
                )
    except Exception:
        logger.exception("[{}/{}] Ontop endpoint 启动失败", dataset, db_name)
        return _build_row(
            dataset=dataset,
            db_name=db_name,
            meta=meta,
            total_samples=total_samples,
            status="ontop_start_failed",
            result_dir=result_dir,
            log_path=log_path,
            error_samples=total_samples,
        )

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    status = "ok" if meta["source"] == "ir_full.ttl" else "metadata_missing"

    return _build_row(
        dataset=dataset,
        db_name=db_name,
        meta=meta,
        total_samples=summary.get("total", total_samples),
        matched_samples=summary.get("match", 0),
        mismatched_samples=summary.get("mismatch", 0),
        error_samples=summary.get("error", 0),
        sql_zero_row_samples=summary.get("sql_zero_row_samples", 0),
        sql_all_zero_or_empty_value_samples=summary.get("sql_all_zero_or_empty_value_samples", 0),
        sql_zero_or_empty_samples=summary.get("sql_zero_or_empty_samples", 0),
        sql_zero_row_sample_ids=summary.get("sql_zero_row_sample_ids", []),
        sql_all_zero_or_empty_value_sample_ids=summary.get("sql_all_zero_or_empty_value_sample_ids", []),
        sql_zero_or_empty_sample_ids=summary.get("sql_zero_or_empty_sample_ids", []),
        status=status,
        result_dir=result_dir,
        log_path=log_path,
    )


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_samples = sum(row["total_samples"] for row in rows)
    matched = sum(row["matched_samples"] for row in rows)
    mismatched = sum(row["mismatched_samples"] for row in rows)
    errors = sum(row["error_samples"] for row in rows)
    valid_samples = sum(row["valid_samples"] for row in rows)
    sql_zero_rows = sum(row["sql_zero_row_samples"] for row in rows)
    sql_all_zero_or_empty_values = sum(row["sql_all_zero_or_empty_value_samples"] for row in rows)
    sql_zero_or_empty = sum(row["sql_zero_or_empty_samples"] for row in rows)
    sql_zero_row_sample_ids = {
        row["db_name"]: row["sql_zero_row_sample_ids"]
        for row in rows
        if row["sql_zero_row_sample_ids"]
    }
    sql_all_zero_or_empty_value_sample_ids = {
        row["db_name"]: row["sql_all_zero_or_empty_value_sample_ids"]
        for row in rows
        if row["sql_all_zero_or_empty_value_sample_ids"]
    }
    sql_zero_or_empty_sample_ids = {
        row["db_name"]: row["sql_zero_or_empty_sample_ids"]
        for row in rows
        if row["sql_zero_or_empty_sample_ids"]
    }
    failed_rows = [row for row in rows if row["status"] not in {"ok", "metadata_missing"}]
    return {
        "db_count": len(rows),
        "total_samples": total_samples,
        "matched_samples": matched,
        "mismatched_samples": mismatched,
        "error_samples": errors,
        "valid_samples": valid_samples,
        "sql_zero_row_samples": sql_zero_rows,
        "sql_all_zero_or_empty_value_samples": sql_all_zero_or_empty_values,
        "sql_zero_or_empty_samples": sql_zero_or_empty,
        "sql_zero_row_sample_ids": sql_zero_row_sample_ids,
        "sql_all_zero_or_empty_value_sample_ids": sql_all_zero_or_empty_value_sample_ids,
        "sql_zero_or_empty_sample_ids": sql_zero_or_empty_sample_ids,
        "sql_zero_row_ratio_%": round((sql_zero_rows / total_samples * 100) if total_samples else 0.0, 2),
        "sql_zero_or_empty_ratio_%": round((sql_zero_or_empty / total_samples * 100) if total_samples else 0.0, 2),
        "overall_accuracy": round((matched / valid_samples * 100) if valid_samples else 0.0, 2),
        "avg_table_count": round(sum(row["table_count"] for row in rows) / len(rows), 2) if rows else 0.0,
        "avg_column_count": round(sum(row["column_count"] for row in rows) / len(rows), 2) if rows else 0.0,
        "avg_fk_count": round(sum(row["fk_count"] for row in rows) / len(rows), 2) if rows else 0.0,
        "failed_db_count": len(failed_rows),
        "rows": rows,
        "failed_rows": failed_rows,
    }


def _write_dataset_csv(
    *,
    dataset: str,
    rows: list[dict[str, Any]],
    docs_dir: Path,
    timestamp_file: str,
    create_backup: bool,
) -> None:
    dataset_output_dir = docs_dir / dataset
    dataset_output_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "db_name",
        "dataset",
        "table_count",
        "column_count",
        "fk_count",
        "total_samples",
        "matched_samples",
        "mismatched_samples",
        "error_samples",
        "valid_samples",
        "sql_zero_row_samples",
        "sql_all_zero_or_empty_value_samples",
        "sql_zero_or_empty_samples",
        "sql_zero_row_sample_ids",
        "sql_all_zero_or_empty_value_sample_ids",
        "sql_zero_or_empty_sample_ids",
        "sql_zero_row_ratio_%",
        "sql_zero_or_empty_ratio_%",
        "match_rate_%",
        "accuracy_%",
        "status",
        "result_dir",
        "log_path",
    ]

    stats_file = dataset_output_dir / "stats.csv"
    with stats_file.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "sql_zero_row_sample_ids": _format_sample_ids(row["sql_zero_row_sample_ids"]),
                "sql_all_zero_or_empty_value_sample_ids": _format_sample_ids(
                    row["sql_all_zero_or_empty_value_sample_ids"]
                ),
                "sql_zero_or_empty_sample_ids": _format_sample_ids(row["sql_zero_or_empty_sample_ids"]),
            }
            for row in rows
        )
    logger.info("数据集统计文件已写入: {}", stats_file)

    if create_backup:
        archives_dir = dataset_output_dir / "archives"
        archives_dir.mkdir(parents=True, exist_ok=True)
        backup_file = archives_dir / f"stats_{timestamp_file}.csv"
        with backup_file.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(
                {
                    **row,
                    "sql_zero_row_sample_ids": _format_sample_ids(row["sql_zero_row_sample_ids"]),
                    "sql_all_zero_or_empty_value_sample_ids": _format_sample_ids(
                        row["sql_all_zero_or_empty_value_sample_ids"]
                    ),
                    "sql_zero_or_empty_sample_ids": _format_sample_ids(row["sql_zero_or_empty_sample_ids"]),
                }
                for row in rows
            )
        logger.info("数据集统计备份已写入: {}", backup_file)


def _render_dataset_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 数据库 | 状态 | 表 / 列 / FK | 总样本 | 一致 | 不一致 | 错误 | SQL 0行 | SQL 0/空 | 有效 | 匹配率 | 精确率 |",
        "|------|------|-------------|-------|-----|-------|-----|--------|----------|-----|-------|-------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['db_name']} | {row['status']} | "
            f"{row['table_count']} / {row['column_count']} / {row['fk_count']} | "
            f"{row['total_samples']} | {row['matched_samples']} | "
            f"{row['mismatched_samples']} | {row['error_samples']} | "
            f"{row['sql_zero_row_samples']} ({row['sql_zero_row_ratio_%']:.2f}%) | "
            f"{row['sql_zero_or_empty_samples']} ({row['sql_zero_or_empty_ratio_%']:.2f}%) | "
            f"{row['valid_samples']} | {row['match_rate_%']:.2f}% | "
            f"{row['accuracy_%']:.2f}% |"
        )
    return "\n".join(lines)


def _render_failure_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "无\n"

    lines = [
        "| 数据集 | 数据库 | 状态 | 日志 |",
        "|--------|--------|------|------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['db_name']} | {row['status']} | `{row['log_path']}` |"
        )
    return "\n".join(lines) + "\n"


def _render_zero_or_empty_id_section(rows: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for row in rows:
        zero_rows = row["sql_zero_row_sample_ids"]
        zero_or_empty = row["sql_zero_or_empty_sample_ids"]
        if not zero_rows and not zero_or_empty:
            continue
        lines.append(f"- `{row['db_name']}`")
        if zero_rows:
            lines.append(f"  - SQL 0 行样本 ID: {_format_sample_ids(zero_rows)}")
        if zero_or_empty:
            lines.append(f"  - SQL 0/空样本 ID: {_format_sample_ids(zero_or_empty)}")
    return "\n".join(lines) + "\n" if lines else "无\n"


def _generate_markdown_report(
    *,
    docs_dir: Path,
    summaries: dict[str, dict[str, Any]],
    timestamp: str,
    timestamp_file: str,
    create_backup: bool,
) -> None:
    total_db_count = sum(summary["db_count"] for summary in summaries.values())
    total_samples = sum(summary["total_samples"] for summary in summaries.values())
    total_matched = sum(summary["matched_samples"] for summary in summaries.values())
    total_mismatched = sum(summary["mismatched_samples"] for summary in summaries.values())
    total_errors = sum(summary["error_samples"] for summary in summaries.values())
    total_valid = sum(summary["valid_samples"] for summary in summaries.values())
    total_sql_zero_rows = sum(summary["sql_zero_row_samples"] for summary in summaries.values())
    total_sql_all_zero_or_empty_values = sum(
        summary["sql_all_zero_or_empty_value_samples"] for summary in summaries.values()
    )
    total_sql_zero_or_empty = sum(summary["sql_zero_or_empty_samples"] for summary in summaries.values())
    overall_accuracy = round((total_matched / total_valid * 100) if total_valid else 0.0, 2)
    failed_rows = [
        row
        for summary in summaries.values()
        for row in summary["failed_rows"]
    ]

    report = f"""# VKG Dataset Ready 评测报告

**生成时间**：{timestamp}

---

## 综合汇总

| 指标 | 值 |
|-----|-----|
| 总数据库数 | {total_db_count} |
| 总样本数 | {total_samples} |
| 一致样本 | {total_matched} |
| 不一致样本 | {total_mismatched} |
| 错误样本 | {total_errors} |
| 有效样本 | {total_valid} |
| SQL 结果 0 行样本 | {total_sql_zero_rows} |
| SQL 结果全为 0/空值样本 | {total_sql_all_zero_or_empty_values} |
| SQL 结果为 0/空样本 | {total_sql_zero_or_empty} |
| SQL 结果 0 行占比 | {round((total_sql_zero_rows / total_samples * 100) if total_samples else 0.0, 2):.2f}% |
| SQL 结果 0/空占比 | {round((total_sql_zero_or_empty / total_samples * 100) if total_samples else 0.0, 2):.2f}% |
| 失败数据库数 | {len(failed_rows)} |
| **总体精确率** | **{overall_accuracy:.2f}%** |

---

## 数据集汇总

"""

    for dataset in sorted(summaries):
        summary = summaries[dataset]
        report += f"""### {dataset.upper()} 数据集

| 指标 | 值 |
|-----|-----|
| 数据库数 | {summary['db_count']} |
| 平均表数 | {summary['avg_table_count']:.2f} |
| 平均列数 | {summary['avg_column_count']:.2f} |
| 平均外键数 | {summary['avg_fk_count']:.2f} |
| 总样本数 | {summary['total_samples']} |
| 一致样本 | {summary['matched_samples']} |
| 不一致样本 | {summary['mismatched_samples']} |
| 错误样本 | {summary['error_samples']} |
| 有效样本 | {summary['valid_samples']} |
| SQL 结果 0 行样本 | {summary['sql_zero_row_samples']} |
| SQL 结果全为 0/空值样本 | {summary['sql_all_zero_or_empty_value_samples']} |
| SQL 结果为 0/空样本 | {summary['sql_zero_or_empty_samples']} |
| SQL 结果 0 行占比 | {summary['sql_zero_row_ratio_%']:.2f}% |
| SQL 结果 0/空占比 | {summary['sql_zero_or_empty_ratio_%']:.2f}% |
| 失败数据库数 | {summary['failed_db_count']} |
| **精确率** | **{summary['overall_accuracy']:.2f}%** |

{_render_dataset_table(summary['rows'])}

SQL 结果为 0/空的样本 ID：

{_render_zero_or_empty_id_section(summary['rows'])}

"""

    report += f"""---

## 失败数据库

{_render_failure_table(failed_rows)}

---

*此报告由 `scripts/batch_vkgc/batch_vkg_dataset_ready_eval.py` 自动生成*
"""

    docs_dir.mkdir(parents=True, exist_ok=True)
    report_file = docs_dir / "report.md"
    report_file.write_text(report, encoding="utf-8")
    logger.info("Markdown 报告已写入: {}", report_file)

    if create_backup:
        archives_dir = docs_dir / "archives"
        archives_dir.mkdir(parents=True, exist_ok=True)
        report_backup = archives_dir / f"report_{timestamp_file}.md"
        report_backup.write_text(report, encoding="utf-8")
        logger.info("Markdown 报告备份已写入: {}", report_backup)

        for dataset in summaries:
            dataset_archives_dir = docs_dir / dataset / "archives"
            dataset_archives_dir.mkdir(parents=True, exist_ok=True)
            dataset_report_backup = dataset_archives_dir / f"report_{timestamp_file}.md"
            dataset_report_backup.write_text(report, encoding="utf-8")
            logger.info("数据集 Markdown 备份已写入: {}", dataset_report_backup)


def batch_evaluate_dataset_ready(
    input_dir: Path,
    result_dir: Path,
    docs_dir: Path,
    *,
    dataset: str | None = None,
    db_name: str | None = None,
    port: int | None = None,
    create_backup: bool = True,
    force_ontop: bool = False,
) -> dict[str, dict[str, Any]]:
    entries = discover_dataset_ready_dirs(input_dir, dataset=dataset, db_name=db_name)
    if not entries:
        logger.warning("未发现任何可评测的 dataset-ready 数据库目录")
        return {}

    logger.info("共发现 {} 个待评测数据库目录", len(entries))
    rows_by_dataset: dict[str, list[dict[str, Any]]] = {}

    for dataset_name, current_db_name, vkg_dir in entries:
        logger.info("[{}/{}] 开始串行评测", dataset_name, current_db_name)
        row = _evaluate_one_db(
            dataset=dataset_name,
            db_name=current_db_name,
            vkg_dir=vkg_dir,
            result_dir_root=result_dir,
            port=port,
            force_ontop=force_ontop,
        )
        rows_by_dataset.setdefault(dataset_name, []).append(row)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    summaries: dict[str, dict[str, Any]] = {}

    for dataset_name, rows in sorted(rows_by_dataset.items()):
        _write_dataset_csv(
            dataset=dataset_name,
            rows=rows,
            docs_dir=docs_dir,
            timestamp_file=timestamp_file,
            create_backup=create_backup,
        )
        summaries[dataset_name] = _summarize_rows(rows)

    _generate_markdown_report(
        docs_dir=docs_dir,
        summaries=summaries,
        timestamp=timestamp,
        timestamp_file=timestamp_file,
        create_backup=create_backup,
    )
    return summaries
