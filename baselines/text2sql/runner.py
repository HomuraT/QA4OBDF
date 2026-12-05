from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any

from loguru import logger

from baselines.common.io import append_jsonl, read_jsonl, write_json
from baselines.common.logging import configure_run_logging
from baselines.common.model_client import OpenAIChatModelClient, OpenAIEmbeddingModelClient
from baselines.common.run import build_run_stats
from baselines.text2sql.dail_sql.vkg_adapter import generate_dail_sql, load_allowed_example_pool
from baselines.text2sql.react_original.vkg_adapter import run_react_sql_tool
from baselines.text2sql.common.sql_tool import evaluate_sql_execution, execute_sql_tool
from baselines.text2sql.schema_only_cot.adapter import generate_schema_only_cot_sql
from baselines.text2sql.schema_only.adapter import generate_schema_only_sql

ModelCall = Callable[..., Any]

METHOD_TO_PROMPT = {
    "schema_only": "schema_only_zero_shot",
    "schema_only_cot": "schema_only_cot",
    "dail_sql": "dail_sql",
    "react_original": "react_original",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    from baselines.common.io import read_jsonl as common_read_jsonl

    return common_read_jsonl(path)


def load_samples(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    samples = read_jsonl(path)
    return samples[:limit] if limit is not None else samples


def load_database_index(
    databases_path: Path,
    *,
    dataset_ready_root: Path = Path("datasets/vkg_dataset_ready"),
) -> dict[tuple[str, str], dict[str, Any]]:
    databases = json.loads(databases_path.read_text(encoding="utf-8"))
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for db in databases:
        schema_path = dataset_ready_root / db["schema_sql_path"]
        row = dict(db)
        row["schema_sql"] = schema_path.read_text(encoding="utf-8")
        index[(db["dataset"], db["vkg_id"])] = row
    return index


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def call_openai_compatible_chat(prompt: str, *, model_config: str) -> dict[str, Any]:
    return OpenAIChatModelClient(model_config).complete(prompt).as_dict()


def merge_model_call_usage(model_calls: list[dict[str, Any]]) -> dict[str, int]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for call in model_calls:
        call_usage = call.get("usage") or {}
        for key in usage:
            value = call_usage.get(key, 0)
            if isinstance(value, int | float):
                usage[key] += int(value)
    return usage


def merge_model_call_latency(model_calls: list[dict[str, Any]]) -> float | None:
    total = 0.0
    seen = False
    for call in model_calls:
        latency = call.get("latency_seconds")
        if isinstance(latency, int | float):
            total += float(latency)
            seen = True
    return round(total, 4) if seen else None


def resolve_text2sql_method(
    *,
    method: str | None,
) -> tuple[str, str]:
    resolved_method = method or "schema_only"
    if resolved_method is None:
        resolved_method = "schema_only"
    if resolved_method not in METHOD_TO_PROMPT:
        available = ", ".join(sorted(METHOD_TO_PROMPT))
        raise ValueError(f"unknown text2sql method: {resolved_method}; available: {available}")
    canonical_prompt_name = METHOD_TO_PROMPT[resolved_method]
    return resolved_method, canonical_prompt_name


def load_completed_execution_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(row["id"])
        for row in read_jsonl(path)
        if row.get("status") in {"ok", "error"}
        and row.get("id")
        and "execution_match" in row
    }


def normalize_sql_cache_key(sql: str) -> str:
    return sql.strip().rstrip(";").strip()


def estimate_prompt_tokens(text: str) -> int:
    # Conservative approximation for OpenAI-compatible endpoints when the
    # provider tokenizer is not available locally.
    return max(1, math.ceil(len(text.encode("utf-8")) / 3))


def callable_accepts_keyword(func: Callable[..., Any], name: str) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD or parameter.name == name
        for parameter in signature.parameters.values()
    )


def run_text2sql_baseline(
    *,
    input_path: Path,
    databases_path: Path,
    output_dir: Path,
    model_config: str,
    dataset_ready_root: Path,
    limit: int | None,
    call_model: ModelCall | None = None,
    method: str | None = None,
    resume: bool = True,
    overwrite: bool = False,
    log_level: str = "INFO",
    num_examples: int = 3,
    example_pool_path: Path | None = None,
    embedding_model_config: str | None = "local_qwen_3_embedding_8b",
    execute_sql: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    concurrency: int = 1,
    max_tokens: int | None = None,
    max_total_tokens: int | None = None,
    prompt_token_estimator: Callable[[str], int] = estimate_prompt_tokens,
) -> dict[str, Any]:
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if max_total_tokens is not None and max_total_tokens < 1:
        raise ValueError("max_total_tokens must be a positive integer")
    started_at = utc_now_iso()
    resolved_method, canonical_prompt_name = resolve_text2sql_method(method=method)
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    configure_run_logging(output_dir, level=log_level)

    all_samples = load_samples(input_path, limit=None)
    samples = all_samples[:limit] if limit is not None else all_samples
    db_index = load_database_index(databases_path, dataset_ready_root=dataset_ready_root)
    model_client = OpenAIChatModelClient(model_config, max_tokens=max_tokens)
    model_meta = model_client.metadata()
    caller = call_model or model_client.complete
    caller_accepts_stop = callable_accepts_keyword(caller, "stop")
    caller_accepts_max_tokens = callable_accepts_keyword(caller, "max_tokens")
    example_pool = load_allowed_example_pool(example_pool_path) if resolved_method == "dail_sql" else []
    embedding_client = (
        OpenAIEmbeddingModelClient(embedding_model_config)
        if resolved_method == "dail_sql" and example_pool and embedding_model_config
        else None
    )
    example_embeddings = (
        embedding_client.embed_texts([str(example.get("question", "")) for example in example_pool])
        if embedding_client
        else None
    )
    worker_count = max(1, concurrency)
    sql_execution_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    sql_execution_inflight: dict[tuple[str, str, str], threading.Event] = {}
    sql_execution_cache_lock = threading.Lock()
    predictions_path = output_dir / "predictions.jsonl"
    sample_details_path = output_dir / "sample_details.jsonl"
    sample_ids = {str(sample.get("id", "")) for sample in samples}
    completed_ids = (load_completed_execution_ids(predictions_path) & sample_ids) if resume else set()
    existing_rows = [
        row
        for row in read_jsonl(predictions_path)
        if str(row.get("id", "")) in completed_ids
    ] if completed_ids else []
    stats = build_run_stats(total=len(samples), existing_rows=existing_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "task": "text2sql",
        "input": str(input_path),
        "databases": str(databases_path),
        "dataset_ready_root": str(dataset_ready_root),
        "output": str(output_dir),
        "model_config": model_config,
        "model": model_meta["model"],
        "method": resolved_method,
        "prompt_name": canonical_prompt_name,
        "num_examples": num_examples,
        "example_pool_path": str(example_pool_path) if example_pool_path else None,
        "example_pool_size": len(example_pool),
        "embedding_model_config": embedding_model_config if embedding_client else None,
        "embedding_model": embedding_client.model if embedding_client else None,
        "example_embeddings_precomputed": example_embeddings is not None,
        "example_embeddings_count": len(example_embeddings or []),
        "concurrency": worker_count,
        "max_tokens": max_tokens or model_meta["request_params"].get("max_tokens"),
        "max_total_tokens": max_total_tokens,
        "prompt_token_estimator": (
            "baselines.text2sql.runner.estimate_prompt_tokens"
            if prompt_token_estimator is estimate_prompt_tokens
            else getattr(prompt_token_estimator, "__name__", "custom")
        ),
        "limit": limit,
        "resume": resume,
        "overwrite": overwrite,
        "started_at_utc": started_at,
    }
    write_json(output_dir / "run_config.json", run_config)
    logger.info(
        "text2sql run started: total={} skipped_existing={} model_config={} prompt={} concurrency={}",
        len(samples),
        len(completed_ids),
        model_config,
        canonical_prompt_name,
        worker_count,
    )

    def run_cached_sql(sql: str, db_meta: dict[str, Any]) -> dict[str, Any]:
        sql_executor = execute_sql or (
            lambda query, meta: execute_sql_tool(
                query,
                db_meta=meta,
                dataset_ready_root=dataset_ready_root,
            )
        )
        cache_key = (
            str(db_meta.get("dataset", "")),
            str(db_meta.get("vkg_id", "")),
            normalize_sql_cache_key(sql),
        )
        should_execute = False
        while True:
            with sql_execution_cache_lock:
                cached = sql_execution_cache.get(cache_key)
                if cached is not None:
                    return copy.deepcopy(cached)
                event = sql_execution_inflight.get(cache_key)
                if event is None:
                    event = threading.Event()
                    sql_execution_inflight[cache_key] = event
                    should_execute = True
                    break
            event.wait()

        if should_execute:
            try:
                result = sql_executor(sql, db_meta)
                with sql_execution_cache_lock:
                    sql_execution_cache[cache_key] = copy.deepcopy(result)
            finally:
                with sql_execution_cache_lock:
                    event = sql_execution_inflight.pop(cache_key)
                    event.set()
            with sql_execution_cache_lock:
                cached = sql_execution_cache.get(cache_key)
                if cached is not None:
                    return copy.deepcopy(cached)
            return copy.deepcopy(result)

        with sql_execution_cache_lock:
            cached = sql_execution_cache.get(cache_key)
            if cached is not None:
                return copy.deepcopy(cached)
        return {
            "status": "error",
            "row_count": 0,
            "sample_rows": [],
            "error": "SQL execution cache lookup failed",
            "rows": [],
            "result_truncated": False,
        }

    def process_sample(sample: dict[str, Any]) -> dict[str, Any]:
        sample_id = str(sample.get("id", ""))
        gold_sql = sample.get("sql", "")
        record: dict[str, Any] = {
            "id": sample_id,
            "dataset": sample.get("dataset", ""),
            "vkg_id": sample.get("vkg_id", ""),
            "db_id": sample.get("db_id", ""),
            "question": sample.get("question", ""),
            "gold_sql": gold_sql,
            "method": resolved_method,
            "prompt_name": canonical_prompt_name,
            "model_config": model_config,
            "model": model_meta["model"],
            "raw_output": "",
            "pred_sql": "",
            "execution_match": False,
            "execution_error": None,
            "gold_execution": {},
            "pred_execution": {},
            "execution_diff": {},
            "status": "ok",
            "error": None,
            "latency_seconds": None,
            "usage": {},
            "retrieved_examples": [],
            "retrieved_schema_chunks": [],
            "retrieval": {},
            "model_calls": [],
        }
        call_index = 0

        def traced_call_model(prompt: str, *, stop: list[str] | None = None) -> Any:
            nonlocal call_index
            call_index += 1
            prompt_token_estimate = None
            request_max_tokens = max_tokens
            if max_total_tokens is not None:
                prompt_token_estimate = prompt_token_estimator(prompt)
                total_budget_max_tokens = max(1, max_total_tokens - prompt_token_estimate)
                request_max_tokens = (
                    total_budget_max_tokens
                    if request_max_tokens is None
                    else min(request_max_tokens, total_budget_max_tokens)
                )
            fallback_request_body: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
            }
            if stop is not None:
                fallback_request_body["stop"] = stop
            if request_max_tokens is not None:
                fallback_request_body["max_tokens"] = request_max_tokens
            call_record: dict[str, Any] = {
                "id": sample_id,
                "dataset": sample.get("dataset", ""),
                "vkg_id": sample.get("vkg_id", ""),
                "db_id": sample.get("db_id", ""),
                "method": resolved_method,
                "prompt_name": canonical_prompt_name,
                "model_config": model_config,
                "model": model_meta["model"],
                "call_index": call_index,
                "request": {
                    "body": fallback_request_body,
                },
                "response": {},
                "content": "",
                "usage": {},
                "latency_seconds": None,
                "http_status": None,
                "finish_reason": None,
                "reasoning_content": None,
                "prompt_token_estimate": prompt_token_estimate,
                "max_total_tokens": max_total_tokens,
                "status": "ok",
                "error": None,
            }
            try:
                call_kwargs: dict[str, Any] = {}
                if stop is not None and caller_accepts_stop:
                    call_kwargs["stop"] = stop
                if request_max_tokens is not None and caller_accepts_max_tokens:
                    call_kwargs["max_tokens"] = request_max_tokens
                result = caller(prompt, **call_kwargs) if call_kwargs else caller(prompt)
                result_dict = result.as_dict() if hasattr(result, "as_dict") else dict(result)
                request_body = result_dict.get("request_body")
                if isinstance(request_body, dict):
                    call_record["request"] = {"body": request_body}
                response = result_dict.get("response")
                if isinstance(response, dict):
                    call_record["response"] = response
                call_record["content"] = result_dict.get("content", "")
                call_record["usage"] = result_dict.get("usage") or {}
                call_record["latency_seconds"] = result_dict.get("latency_seconds")
                call_record["http_status"] = result_dict.get("http_status")
                call_record["finish_reason"] = result_dict.get("finish_reason")
                call_record["reasoning_content"] = result_dict.get("reasoning_content")
                record["model_calls"].append(call_record)
                return result
            except Exception as exc:
                request_body = getattr(exc, "request_body", None)
                if isinstance(request_body, dict):
                    call_record["request"] = {"body": request_body}
                http_status = getattr(exc, "http_status", None)
                if isinstance(http_status, int):
                    call_record["http_status"] = http_status
                call_record["status"] = "error"
                call_record["error"] = str(exc)
                record["model_calls"].append(call_record)
                raise

        try:
            db_meta = db_index[(sample["dataset"], sample["vkg_id"])]
            if resolved_method == "schema_only":
                method_result = generate_schema_only_sql(
                    schema_sql=db_meta["schema_sql"],
                    question=sample.get("question", ""),
                    call_model=traced_call_model,
                )
            elif resolved_method == "schema_only_cot":
                method_result = generate_schema_only_cot_sql(
                    schema_sql=db_meta["schema_sql"],
                    question=sample.get("question", ""),
                    call_model=traced_call_model,
                )
            elif resolved_method == "dail_sql":
                method_result = generate_dail_sql(
                    schema_sql=db_meta["schema_sql"],
                    question=sample.get("question", ""),
                    call_model=traced_call_model,
                    example_pool=example_pool,
                    num_examples=num_examples,
                    predicted_sql_for_selection=str(sample.get("predicted_sql_for_selection", "")),
                    embed_texts=embedding_client.embed_texts if embedding_client else None,
                    example_embeddings=example_embeddings,
                )
            elif resolved_method == "react_original":
                method_result = run_react_sql_tool(
                    schema_sql=db_meta["schema_sql"],
                    question=sample.get("question", ""),
                    call_model=traced_call_model,
                    execute_sql=lambda sql: run_cached_sql(sql, db_meta),
                )
            else:
                raise ValueError(f"unknown text2sql method: {resolved_method}")
            record.update(method_result)
            record.update(
                evaluate_sql_execution(
                    gold_sql=gold_sql,
                    pred_sql=record["pred_sql"],
                    execute_sql=lambda sql: run_cached_sql(sql, db_meta),
                )
            )
        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)
            logger.exception("sample failed: id={}", sample_id)

        return record

    prediction_keys = [
        "id",
        "dataset",
        "vkg_id",
        "db_id",
        "question",
        "method",
        "prompt_name",
        "model_config",
        "model",
        "raw_output",
        "reasoning_content",
        "pred_sql",
        "execution_match",
        "execution_error",
        "table_similarity_score",
        "gold_execution",
        "pred_execution",
        "execution_diff",
        "status",
        "error",
        "latency_seconds",
        "usage",
        "retrieved_examples",
        "retrieved_schema_chunks",
        "retrieval",
    ]

    detail_keys = [
        "id",
        "dataset",
        "vkg_id",
        "db_id",
        "question",
        "gold_sql",
        "method",
        "prompt_name",
        "model_config",
        "model",
        "raw_output",
        "reasoning_content",
        "pred_sql",
        "execution_match",
        "execution_error",
        "table_similarity_score",
        "gold_execution",
        "pred_execution",
        "execution_diff",
        "status",
        "error",
        "latency_seconds",
        "usage",
        "retrieved_examples",
        "retrieved_schema_chunks",
        "retrieval",
        "model_calls",
    ]

    def finalize_sample_record(record: dict[str, Any]) -> dict[str, Any]:
        model_calls = record.get("model_calls") or []
        finalized = dict(record)
        if model_calls:
            finalized["usage"] = merge_model_call_usage(model_calls)
            finalized["latency_seconds"] = merge_model_call_latency(model_calls)
            traces = [c.get("reasoning_content") for c in model_calls if c.get("reasoning_content")]
            if traces:
                finalized["reasoning_content"] = "\n\n---\n\n".join(traces)
        return finalized

    def to_prediction_record(record: dict[str, Any]) -> dict[str, Any]:
        finalized = finalize_sample_record(record)
        prediction = {key: finalized.get(key) for key in prediction_keys if key in finalized}
        prediction["model_call_count"] = len(finalized.get("model_calls") or [])
        return prediction

    def to_sample_detail_record(record: dict[str, Any]) -> dict[str, Any]:
        finalized = finalize_sample_record(record)
        return {key: finalized.get(key) for key in detail_keys if key in finalized}

    def record_result(record: dict[str, Any]) -> None:
        nonlocal processed_since_log
        prediction = to_prediction_record(record)
        append_jsonl(predictions_path, prediction)
        append_jsonl(sample_details_path, to_sample_detail_record(record))
        stats.record(prediction)
        processed_since_log += 1
        if processed_since_log % 20 == 0:
            logger.info(
                "progress: processed_this_run={} skipped_existing={} completed={} ok={} errors={} execution_match={}",
                stats.processed_this_run,
                stats.skipped_existing,
                stats.completed,
                stats.ok,
                stats.errors,
                stats.execution_match,
            )

    pending_samples = [
        sample
        for sample in samples
        if str(sample.get("id", "")) not in completed_ids
    ]
    processed_since_log = 0
    if worker_count == 1:
        for sample in pending_samples:
            record_result(process_sample(sample))
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(process_sample, sample) for sample in pending_samples]
            for future in as_completed(futures):
                record_result(future.result())

    finished_at = utc_now_iso()
    summary = stats.to_summary(
        task="text2sql",
        model_config=model_config,
        model=model_meta["model"],
        input_path=str(input_path),
        started_at_utc=started_at,
        finished_at_utc=finished_at,
    )
    summary["method"] = resolved_method
    summary["prompt_name"] = canonical_prompt_name
    summary["num_examples"] = num_examples
    summary["example_pool_path"] = str(example_pool_path) if example_pool_path else None
    summary["example_pool_size"] = len(example_pool)
    summary["embedding_model_config"] = embedding_model_config if embedding_client else None
    summary["embedding_model"] = embedding_client.model if embedding_client else None
    summary["example_embeddings_precomputed"] = example_embeddings is not None
    summary["example_embeddings_count"] = len(example_embeddings or [])
    summary["concurrency"] = worker_count
    summary["max_tokens"] = max_tokens or model_meta["request_params"].get("max_tokens")
    summary["max_total_tokens"] = max_total_tokens
    summary["prompt_token_estimator"] = run_config["prompt_token_estimator"]
    write_json(output_dir / "summary.json", summary)
    run_config["finished_at_utc"] = finished_at
    write_json(output_dir / "run_config.json", run_config)
    logger.info(
        "text2sql run finished: processed_this_run={} skipped_existing={} completed={} ok={} errors={} execution_match={} tokens={}",
        stats.processed_this_run,
        stats.skipped_existing,
        stats.completed,
        stats.ok,
        stats.errors,
        stats.execution_match,
        stats.total_tokens,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a text2sql baseline.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("datasets/processed/unified/non_federated_samples.jsonl"),
    )
    parser.add_argument(
        "--databases",
        type=Path,
        default=Path("datasets/processed/unified/databases.json"),
    )
    parser.add_argument(
        "--dataset-ready-root",
        type=Path,
        default=Path("datasets/vkg_dataset_ready"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", default="local_qwen_3_8b")
    parser.add_argument(
        "--method",
        choices=sorted(METHOD_TO_PROMPT),
        default=None,
        help="Baseline method folder to run.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-examples", type=int, default=3)
    parser.add_argument(
        "--example-pool",
        dest="example_pool_path",
        type=Path,
        default=None,
        help="Allowed external/train/dev JSONL/JSON example pool for DAIL-SQL.",
    )
    parser.add_argument(
        "--embedding-model-config",
        default="local_qwen_3_embedding_8b",
        help="OpenAI-compatible embedding model config for DAIL-SQL example selection; set empty to disable.",
    )
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override chat completion max_tokens for this run.",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help=(
            "Target input+output token budget per model call. The runner estimates "
            "prompt tokens and lowers the API max_tokens sent for each request."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_text2sql_baseline(
        input_path=args.input,
        databases_path=args.databases,
        output_dir=args.output,
        model_config=args.model_config,
        dataset_ready_root=args.dataset_ready_root,
        limit=args.limit,
        method=args.method,
        resume=args.resume,
        overwrite=args.overwrite,
        log_level=args.log_level,
        num_examples=args.num_examples,
        example_pool_path=args.example_pool_path,
        embedding_model_config=args.embedding_model_config or None,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        max_total_tokens=args.max_total_tokens,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
