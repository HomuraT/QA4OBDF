from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _usage_int(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key, 0)
    return int(value) if isinstance(value, int | float) else 0


@dataclass
class RunStats:
    total: int
    skipped_existing: int = 0
    processed_this_run: int = 0
    completed: int = 0
    ok: int = 0
    errors: int = 0
    empty_predictions: int = 0
    execution_match: int = 0
    execution_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_sum: float = 0.0
    latency_count: int = 0
    table_similarity_sum: float = 0.0
    table_similarity_count: int = 0

    def record(self, row: dict[str, Any], *, this_run: bool = True) -> None:
        self.completed += 1
        if this_run:
            self.processed_this_run += 1
        if row.get("status") == "ok":
            self.ok += 1
        elif row.get("status") == "error":
            self.errors += 1

        if not row.get("pred_sql"):
            self.empty_predictions += 1
        if row.get("execution_match"):
            self.execution_match += 1
        if row.get("execution_error"):
            self.execution_errors += 1

        table_similarity_score = row.get("table_similarity_score")
        if isinstance(table_similarity_score, int | float):
            self.table_similarity_sum += float(table_similarity_score)
            self.table_similarity_count += 1

        usage = row.get("usage") or {}
        self.prompt_tokens += _usage_int(usage, "prompt_tokens")
        self.completion_tokens += _usage_int(usage, "completion_tokens")
        self.total_tokens += _usage_int(usage, "total_tokens")

        latency = row.get("latency_seconds")
        if isinstance(latency, int | float):
            self.latency_sum += float(latency)
            self.latency_count += 1

    def to_summary(
        self,
        *,
        task: str,
        model_config: str,
        model: str,
        input_path: str,
        started_at_utc: str,
        finished_at_utc: str,
    ) -> dict[str, Any]:
        return {
            "task": task,
            "model_config": model_config,
            "model": model,
            "input": input_path,
            "total": self.total,
            "completed": self.completed,
            "processed_this_run": self.processed_this_run,
            "skipped_existing": self.skipped_existing,
            "ok": self.ok,
            "errors": self.errors,
            "empty_predictions": self.empty_predictions,
            "execution_match": self.execution_match,
            "execution_match_rate": round(self.execution_match / self.completed, 4)
            if self.completed
            else 0.0,
            "execution_errors": self.execution_errors,
            "average_table_similarity_score": round(
                self.table_similarity_sum / self.table_similarity_count,
                4,
            )
            if self.table_similarity_count
            else None,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "average_latency_seconds": round(self.latency_sum / self.latency_count, 4)
            if self.latency_count
            else None,
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
        }


def build_run_stats(
    *,
    total: int,
    existing_rows: list[dict[str, Any]] | None = None,
) -> RunStats:
    rows = existing_rows or []
    stats = RunStats(total=total, skipped_existing=len(rows))
    for row in rows:
        stats.record(row, this_run=False)
    return stats
