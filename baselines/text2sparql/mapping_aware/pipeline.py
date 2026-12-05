from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Callable

from baselines.common.sparql_tool import evaluate_sparql_execution
from baselines.text2sparql.dfsl_adapter import extract_sparql

FUSION_DATASETS = {"federated_duckdb"}


def _complexity_bucket(mapping_count: int) -> str:
    if mapping_count <= 5:
        return "simple"
    if mapping_count <= 20:
        return "medium"
    if mapping_count <= 40:
        return "complex"
    return "very_complex"


def run_sample_arms(
    sample: dict[str, Any],
    *,
    contexts: dict[str, str],
    caller: Callable[[str], dict[str, Any]],
    execute_query: Callable[[str], dict[str, Any]],
    mapping_count: int,
) -> list[dict[str, Any]]:
    from baselines.text2sparql.mapping_aware.prompt import build_prompt

    gold = str(sample.get("sparql", ""))
    question = str(sample.get("question", ""))
    out: list[dict[str, Any]] = []
    for arm, context_block in contexts.items():
        record = {
            "id": str(sample.get("id", "")),
            "dataset": str(sample.get("dataset", "")),
            "vkg_id": str(sample.get("vkg_id", "")),
            "question": question,
            "arm": arm,
            "mapping_count": mapping_count,
            "status": "ok",
            "error": None,
            # logged for offline analysis; input_prompt makes the record self-contained
            # (no reconstruction needed), latency_seconds is runner-side wall-clock (the
            # provider's usage.latency_checkpoint is relay/model-specific and often absent).
            "input_prompt": None,
            "latency_seconds": None,
            "model_call_count": 0,
            "reasoning_content": None,
        }
        try:
            prompt = build_prompt(question=question, context_block=context_block)
            record["input_prompt"] = prompt
            _t0 = time.perf_counter()
            resp = caller(prompt)
            record["latency_seconds"] = round(time.perf_counter() - _t0, 4)
            record["model_call_count"] = 1
            raw = str(resp.get("content", ""))
            pred = extract_sparql(raw)
            record["raw_output"] = raw
            record["pred_sparql"] = pred
            record["finish_reason"] = resp.get("finish_reason")
            record["usage"] = resp.get("usage")
            record["reasoning_content"] = resp.get("reasoning_content")
            # finish_reason == "length" means the model hit the token limit; empty content
            # usually means it spent the whole budget thinking and never emitted an answer.
            record["truncated"] = resp.get("finish_reason") == "length"
            record["empty_output"] = not raw.strip()
            scored = evaluate_sparql_execution(
                gold_sparql=gold, pred_sparql=pred, execute_sparql=execute_query
            )
            record.update(scored)
            pred_exec = scored.get("pred_execution") or {}
            # evaluate_sparql_execution strips "rows" via _without_full_rows; use row_count.
            record["pred_execution_nonempty"] = bool(pred_exec.get("row_count"))
        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)
            record["execution_match"] = False
            record["pred_execution_nonempty"] = False
            record["truncated"] = False
            record["empty_output"] = True
        out.append(record)
    return out


def _rate(records: list[dict], key: str) -> float:
    if not records:
        return 0.0
    return round(sum(1 for r in records if r.get(key)) / len(records), 4)


def _summary(records: list[dict]) -> dict:
    n = len(records)
    return {
        "n": n,
        "execution_match": _rate(records, "execution_match"),
        "nonempty_result_rate": _rate(records, "pred_execution_nonempty"),
        "truncation_rate": _rate(records, "truncated"),
        "empty_output_rate": _rate(records, "empty_output"),
        "error_rate": round(sum(1 for r in records if r.get("status") == "error") / max(1, n), 4),
    }


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    metrics: dict[str, Any] = {}
    for arm, arm_records in by_arm.items():
        fusion = [r for r in arm_records if r.get("dataset") in FUSION_DATASETS]
        non_fusion = [r for r in arm_records if r.get("dataset") not in FUSION_DATASETS]
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in arm_records:
            buckets[_complexity_bucket(int(r.get("mapping_count", 0)))].append(r)
        metrics[arm] = {
            "overall": _summary(arm_records),
            "fusion": _summary(fusion),
            "non_fusion": _summary(non_fusion),
            "by_complexity": {b: _summary(rs) for b, rs in sorted(buckets.items())},
        }
    return metrics
