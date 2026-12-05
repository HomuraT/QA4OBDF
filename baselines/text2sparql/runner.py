"""Lightweight in-repo Text2SPARQL baseline runner."""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from baselines.common.io import append_jsonl, read_jsonl, write_json
from baselines.common.logging import configure_run_logging
from baselines.common.model_client import OpenAIChatModelClient, OpenAIEmbeddingModelClient
from baselines.common.sparql_tool import evaluate_sparql_execution, execute_sparql_tool
from baselines.text2sparql.convert_samples import read_unified_samples
from baselines.text2sparql.dfsl_adapter import (
    build_dfsl_prompt,
    extract_sparql,
    select_top_k_examples,
)
from baselines.text2sparql.materialized_backend import (
    MaterializedSparqlBackend,
    SUPPORTED_CUSTOM_FUNCTION_PROFILES,
    SUPPORTED_MATERIALIZED_ENGINES,
    execute_materialized_sparql,
)
from baselines.text2sparql.ontology_schema import extract_schema_text
from src.evaluation.ports import _find_free_port
from src.ontop.endpoint import OntopEndpoint

ModelCall = Callable[[str], Any]
EmbedTexts = Callable[[list[str]], list[list[float]]]
SparqlExecutor = Callable[..., dict[str, Any]]
EndpointFactory = Callable[..., Any]
PortFactory = Callable[[], int]
SUPPORTED_EXECUTION_BACKENDS = {"ontop", "materialized"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_prompt_tokens(text: str) -> int:
    """Conservative local estimate used to keep prompt+completion under a total budget."""

    return max(1, (len(text) + 2) // 3)


def callable_accepts_keyword(func: Callable[..., Any], keyword: str) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or (parameter.name == keyword and parameter.kind in {parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY})
        for parameter in signature.parameters.values()
    )


def load_database_index(
    databases_path: Path,
    *,
    dataset_ready_root: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    databases = json.loads(databases_path.read_text(encoding="utf-8"))
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for db in databases:
        row = dict(db)
        ontology_path = Path(str(row.get("ontology_path", "vkg.ttl")))
        if not ontology_path.is_absolute():
            ontology_path = dataset_ready_root / ontology_path
        row["ontology_abs_path"] = ontology_path
        index[(str(row["dataset"]), str(row["vkg_id"]))] = row
    return index


def _response_to_dict(response: Any) -> dict[str, Any]:
    if hasattr(response, "as_dict"):
        return response.as_dict()
    if isinstance(response, dict):
        return dict(response)
    return {"content": str(response)}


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


def _model_metadata(model_config: str, call_model: ModelCall | None) -> dict[str, Any]:
    if call_model is not None:
        return {"model_config": model_config, "model": model_config, "request_params": {}}
    return OpenAIChatModelClient(model_config).metadata()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _default_endpoint_factory(*, vkg_dir: Path, port: int, log_path: Path) -> OntopEndpoint:
    return OntopEndpoint(vkg_dir, port=port, log_path=log_path)


def _vkg_dir_for(db_meta: dict[str, Any], *, dataset_ready_root: Path) -> Path:
    root_path = db_meta.get("root_path")
    if root_path:
        return dataset_ready_root / str(root_path)
    return Path(db_meta["ontology_abs_path"]).parent


def _materialized_graph_path(
    *,
    root: Path,
    dataset: str,
    vkg_id: str,
) -> Path:
    graph_dir = root / dataset / vkg_id
    for name in ("graph.nt", "graph.ttl", "graph.nq", "graph.trig", "graph.jsonld"):
        candidate = graph_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"materialized RDF graph not found under {graph_dir}")


def load_eval_rows(samples_path: Path, *, eval_split: str | None = None) -> list[dict[str, Any]]:
    rows = read_unified_samples(samples_path)
    if eval_split is None:
        return rows
    return [
        row
        for row in rows
        if (row.get("metadata") or {}).get("split") == eval_split
    ]


def load_allowed_example_pool(
    example_pool_path: Path | None,
    *,
    example_split: str | None = None,
) -> list[dict[str, Any]]:
    if example_pool_path is None:
        return []
    rows = read_unified_samples(example_pool_path)
    if example_split is None:
        return rows
    return [
        row
        for row in rows
        if (row.get("metadata") or {}).get("split") == example_split
    ]


def _summarize(records: list[dict[str, Any]], *, total: int) -> dict[str, Any]:
    completed = len(records)
    execution_match = sum(1 for row in records if row.get("execution_match"))
    execution_errors = sum(1 for row in records if row.get("execution_error"))
    empty_predictions = sum(1 for row in records if not row.get("pred_sparql"))
    errors = sum(1 for row in records if row.get("status") == "error")
    ok = sum(1 for row in records if row.get("status") == "ok")
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    latency_sum = 0.0
    latency_count = 0
    table_scores: list[float] = []
    for row in records:
        usage = row.get("usage") or {}
        for key, target in (
            ("prompt_tokens", "prompt"),
            ("completion_tokens", "completion"),
            ("total_tokens", "total"),
        ):
            value = usage.get(key, 0)
            if not isinstance(value, int | float):
                continue
            if target == "prompt":
                prompt_tokens += int(value)
            elif target == "completion":
                completion_tokens += int(value)
            else:
                total_tokens += int(value)
        latency = row.get("latency_seconds")
        if isinstance(latency, int | float):
            latency_sum += float(latency)
            latency_count += 1
        table_similarity_score = row.get("table_similarity_score")
        if isinstance(table_similarity_score, int | float):
            table_scores.append(float(table_similarity_score))

    return {
        "total": total,
        "completed": completed,
        "processed_this_run": completed,
        "skipped_existing": 0,
        "ok": ok,
        "errors": errors,
        "empty_predictions": empty_predictions,
        "execution_match": execution_match,
        "execution_match_rate": round(execution_match / completed, 4) if completed else 0.0,
        "execution_errors": execution_errors,
        "average_table_similarity_score": round(sum(table_scores) / len(table_scores), 4)
        if table_scores
        else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "average_latency_seconds": round(latency_sum / latency_count, 4)
        if latency_count
        else None,
    }


def _load_existing_completed_predictions(
    predictions_path: Path,
    *,
    eval_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if not predictions_path.exists():
        return {}

    completed: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(predictions_path):
        sample_id = row.get("id")
        if not sample_id:
            continue
        sample_id = str(sample_id)
        if sample_id not in eval_ids or row.get("status") not in {"ok", "error"}:
            continue
        completed[sample_id] = row
    return completed


def run_text2sparql_baseline(
    *,
    input_path: Path,
    databases_path: Path,
    dataset_ready_root: Path,
    output_dir: Path,
    model_config: str,
    embedding_model_config: str | None = "local_qwen_3_embedding_8b",
    call_model: ModelCall | None = None,
    embed_texts: EmbedTexts | None = None,
    execute_sparql: SparqlExecutor | None = None,
    endpoint_url_by_vkg: dict[str, str] | None = None,
    endpoint_factory: EndpointFactory | None = None,
    port_factory: PortFactory | None = None,
    limit: int | None = None,
    top_k: int = 3,
    example_pool_path: Path | None = None,
    example_split: str | None = None,
    eval_split: str | None = None,
    method: str = "dfsl",
    prompt_name: str = "dfsl_question_few_shot",
    overwrite: bool = False,
    resume: bool = False,
    log_level: str = "INFO",
    concurrency: int = 1,
    execution_backend: str = "ontop",
    materialized_graph_root: Path | None = None,
    materialized_engine: str = "rdflib",
    materialized_custom_function_profile: str = "none",
    max_total_tokens: int | None = None,
    prompt_token_estimator: Callable[[str], int] = estimate_prompt_tokens,
    port_start: int = 18100,
    port_end: int = 18200,
) -> dict[str, Any]:
    started_at = utc_now_iso()
    if overwrite and resume:
        raise ValueError("overwrite and resume are mutually exclusive")
    if execution_backend not in SUPPORTED_EXECUTION_BACKENDS:
        raise ValueError(f"unsupported execution backend: {execution_backend}")
    if materialized_engine not in SUPPORTED_MATERIALIZED_ENGINES:
        raise ValueError(f"unsupported materialized SPARQL engine: {materialized_engine}")
    if materialized_custom_function_profile not in SUPPORTED_CUSTOM_FUNCTION_PROFILES:
        raise ValueError(
            f"unsupported materialized custom function profile: {materialized_custom_function_profile}"
        )
    if max_total_tokens is not None and max_total_tokens < 1:
        raise ValueError("max_total_tokens must be a positive integer")
    if port_start < 1 or port_end < 1 or port_start >= port_end:
        raise ValueError("port_start and port_end must be positive integers with port_start < port_end")
    if execution_backend == "materialized" and materialized_graph_root is None:
        raise ValueError("materialized_graph_root is required for materialized execution")
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    configure_run_logging(output_dir, level=log_level)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_pool = load_allowed_example_pool(example_pool_path, example_split=example_split)
    eval_rows = load_eval_rows(input_path, eval_split=eval_split)
    if limit is not None:
        eval_rows = eval_rows[:limit]
    eval_ids = {str(row.get("id", "")) for row in eval_rows if row.get("id")}
    existing_completed = (
        _load_existing_completed_predictions(output_dir / "predictions.jsonl", eval_ids=eval_ids)
        if resume
        else {}
    )
    skipped_existing = len(existing_completed)
    pending_rows = [
        row
        for row in eval_rows
        if str(row.get("id", "")) not in existing_completed
    ]
    db_index = load_database_index(databases_path, dataset_ready_root=dataset_ready_root)
    model_meta = _model_metadata(model_config, call_model)
    caller = call_model or OpenAIChatModelClient(model_config).complete
    caller_accepts_max_tokens = callable_accepts_keyword(caller, "max_tokens")
    worker_count = max(1, concurrency)
    would_use_embeddings = bool(train_pool and top_k > 0)
    needs_embeddings = bool(pending_rows and would_use_embeddings)
    embedding_client = (
        None
        if embed_texts is not None or embedding_model_config is None or not would_use_embeddings
        else OpenAIEmbeddingModelClient(embedding_model_config)
    )
    embedder = embed_texts or (embedding_client.embed_texts if embedding_client else None)
    if needs_embeddings and embedder is None:
        raise ValueError("embed_texts is required when using an example pool with embeddings disabled")

    train_questions = [str(example.get("question", "")) for example in train_pool]
    train_embeddings = embedder(train_questions) if needs_embeddings and embedder else []
    schema_cache: dict[tuple[str, str], str] = {}
    records: list[dict[str, Any]] = list(existing_completed.values())
    new_records: list[dict[str, Any]] = []

    run_config = {
        "task": "text2sparql",
        "input": str(input_path),
        "databases": str(databases_path),
        "dataset_ready_root": str(dataset_ready_root),
        "output": str(output_dir),
        "model_config": model_config,
        "model": model_meta["model"],
        "method": method,
        "prompt_name": prompt_name,
        "embedding_model_config": embedding_model_config,
        "embedding_model": embedding_client.model if embedding_client else None,
        "example_pool_path": str(example_pool_path) if example_pool_path else None,
        "example_split": example_split,
        "example_pool_size": len(train_pool),
        "eval_split": eval_split,
        "top_k": top_k,
        "limit": limit,
        "concurrency": worker_count,
        "port_start": port_start,
        "port_end": port_end,
        "execution_backend": execution_backend,
        "materialized_graph_root": str(materialized_graph_root) if materialized_graph_root else None,
        "materialized_engine": materialized_engine if execution_backend == "materialized" else None,
        "materialized_custom_function_profile": (
            materialized_custom_function_profile if execution_backend == "materialized" else None
        ),
        "max_tokens": model_meta["request_params"].get("max_tokens"),
        "max_total_tokens": max_total_tokens,
        "prompt_token_estimator": (
            "baselines.text2sparql.runner.estimate_prompt_tokens"
            if prompt_token_estimator is estimate_prompt_tokens
            else "custom"
        ),
        "resume": resume,
        "skipped_existing": skipped_existing,
        "pending_at_start": len(pending_rows),
        "started_at_utc": started_at,
    }
    write_json(output_dir / "run_config.json", run_config)
    logger.info(
        "text2sparql run started: total={} pending={} skipped_existing={} example_pool={} model_config={} prompt={} concurrency={} execution_backend={} resume={}",
        len(eval_rows),
        len(pending_rows),
        skipped_existing,
        len(train_pool),
        model_config,
        prompt_name,
        worker_count,
        execution_backend,
        resume,
    )

    sparql_executor = execute_sparql or execute_sparql_tool
    external_endpoint_map = dict(endpoint_url_by_vkg or {})
    make_endpoint = endpoint_factory or _default_endpoint_factory
    next_port = port_factory or (lambda: _find_free_port(port_start, port_end))
    materialized_backend = (
        MaterializedSparqlBackend(
            engine=materialized_engine,
            custom_function_profile=materialized_custom_function_profile,
        )
        if execution_backend == "materialized"
        else None
    )

    def ensure_endpoint_url(
        db_meta: dict[str, Any],
        *,
        dataset: str,
        vkg_id: str,
        endpoint_stack: ExitStack,
    ) -> str:
        existing = external_endpoint_map.get(vkg_id)
        if existing is not None:
            return existing
        endpoint = endpoint_stack.enter_context(
            make_endpoint(
                vkg_dir=_vkg_dir_for(db_meta, dataset_ready_root=dataset_ready_root),
                port=next_port(),
                log_path=output_dir / "ontop" / f"{dataset}_{vkg_id}.log",
            )
        )
        return str(endpoint.sparql_url)

    def build_empty_record(sample: dict[str, Any]) -> dict[str, Any]:
        sample_id = str(sample.get("id", ""))
        dataset = str(sample.get("dataset", ""))
        vkg_id = str(sample.get("vkg_id", ""))
        model_calls: list[dict[str, Any]] = []
        return {
            "id": sample_id,
            "dataset": dataset,
            "vkg_id": vkg_id,
            "db_id": sample.get("db_id", ""),
            "question": sample.get("question", ""),
            "gold_sparql": str(sample.get("sparql", "")),
            "method": method,
            "prompt_name": prompt_name,
            "model_config": model_config,
            "model": model_meta["model"],
            "raw_output": "",
            "pred_sparql": "",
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
            "model_calls": model_calls,
        }

    def process_sample(
        sample: dict[str, Any],
        *,
        endpoint_url: str,
        execute_query: Callable[[str], dict[str, Any]],
        schema_text: str,
    ) -> dict[str, Any]:
        sample_id = str(sample.get("id", ""))
        dataset = str(sample.get("dataset", ""))
        vkg_id = str(sample.get("vkg_id", ""))
        record = build_empty_record(sample)
        model_calls = record["model_calls"]
        try:
            retrieved: list[dict[str, Any]] = []
            if needs_embeddings and embedder:
                query_embedding = embedder([str(sample.get("question", ""))])[0]
                retrieved = select_top_k_examples(
                    train_pool,
                    example_embeddings=train_embeddings,
                    query_embedding=query_embedding,
                    k=top_k,
                )
            prompt = build_dfsl_prompt(
                question=str(sample.get("question", "")),
                schema_text=schema_text,
                examples=retrieved,
            )
            prompt_token_estimate = None
            request_max_tokens = None
            if max_total_tokens is not None:
                prompt_token_estimate = prompt_token_estimator(prompt)
                request_max_tokens = max(1, max_total_tokens - prompt_token_estimate)
            call_kwargs: dict[str, Any] = {}
            if request_max_tokens is not None and caller_accepts_max_tokens:
                call_kwargs["max_tokens"] = request_max_tokens
            response_data = _response_to_dict(caller(prompt, **call_kwargs))
            raw_output = str(response_data.get("content", ""))
            pred_sparql = extract_sparql(raw_output)
            fallback_request_body = {"messages": [{"role": "user", "content": prompt}]}
            if request_max_tokens is not None:
                fallback_request_body["max_tokens"] = request_max_tokens
            call_record = {
                "id": sample_id,
                "dataset": dataset,
                "vkg_id": vkg_id,
                "db_id": sample.get("db_id", ""),
                "method": method,
                "prompt_name": prompt_name,
                "model_config": model_config,
                "model": model_meta["model"],
                "call_index": 1,
                "request": {"body": response_data.get("request_body") or fallback_request_body},
                "response": response_data.get("response") or {},
                "content": raw_output,
                "usage": response_data.get("usage") or {},
                "latency_seconds": response_data.get("latency_seconds"),
                "http_status": response_data.get("http_status"),
                "finish_reason": response_data.get("finish_reason"),
                "prompt_token_estimate": prompt_token_estimate,
                "max_total_tokens": max_total_tokens,
                "status": "ok",
                "error": None,
            }
            model_calls.append(call_record)
            record.update(
                {
                    "raw_output": raw_output,
                    "pred_sparql": pred_sparql,
                    "retrieved_examples": [
                        {
                            "id": str(example.get("id", "")),
                            "question": example.get("question", ""),
                        }
                        for example in retrieved
                    ],
                    "usage": merge_model_call_usage(model_calls),
                    "latency_seconds": merge_model_call_latency(model_calls),
                }
            )
            record.update(
                evaluate_sparql_execution(
                    gold_sparql=str(sample.get("sparql", "")),
                    pred_sparql=pred_sparql,
                    execute_sparql=execute_query,
                )
            )
        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)
            logger.exception("text2sparql sample failed: id={}", sample_id)

        return record

    def write_record(record: dict[str, Any]) -> None:
        records.append(record)
        new_records.append(record)
        prediction = {
            key: record.get(key)
            for key in [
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
                "pred_sparql",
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
            ]
        }
        prediction["model_call_count"] = len(record.get("model_calls") or [])
        append_jsonl(output_dir / "predictions.jsonl", prediction)
        append_jsonl(output_dir / "sample_details.jsonl", record)

    grouped_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in pending_rows:
        grouped_rows[(str(sample.get("dataset", "")), str(sample.get("vkg_id", "")))].append(sample)

    for (dataset, vkg_id), group_samples in grouped_rows.items():
        logger.info(
            "text2sparql vkg group started: dataset={} vkg_id={} samples={}",
            dataset,
            vkg_id,
            len(group_samples),
        )
        try:
            db_meta = db_index[(dataset, vkg_id)]
            schema_key = (dataset, vkg_id)
            if schema_key not in schema_cache:
                schema_cache[schema_key] = extract_schema_text(db_meta["ontology_abs_path"])
            if execution_backend == "materialized":
                assert materialized_graph_root is not None
                assert materialized_backend is not None
                graph_path = _materialized_graph_path(
                    root=materialized_graph_root,
                    dataset=dataset,
                    vkg_id=vkg_id,
                )
                endpoint_url = f"materialized://{graph_path}"
                group_executor = lambda query, graph_path=graph_path: execute_materialized_sparql(
                    query,
                    graph_path=graph_path,
                    backend=materialized_backend,
                )
                endpoint_stack_context = ExitStack()
            else:
                endpoint_stack_context = ExitStack()
                endpoint_url = ensure_endpoint_url(
                    db_meta,
                    dataset=dataset,
                    vkg_id=vkg_id,
                    endpoint_stack=endpoint_stack_context,
                )
                group_executor = lambda query, endpoint_url=endpoint_url: sparql_executor(
                    query,
                    endpoint_url=endpoint_url,
                )
            with endpoint_stack_context:
                if worker_count == 1 or len(group_samples) <= 1:
                    for sample in group_samples:
                        write_record(
                            process_sample(
                                sample,
                                endpoint_url=endpoint_url,
                                execute_query=group_executor,
                                schema_text=schema_cache[schema_key],
                            )
                        )
                else:
                    with ThreadPoolExecutor(max_workers=worker_count) as executor:
                        futures = [
                            executor.submit(
                                process_sample,
                                sample,
                                endpoint_url=endpoint_url,
                                execute_query=group_executor,
                                schema_text=schema_cache[schema_key],
                            )
                            for sample in group_samples
                        ]
                        for future in as_completed(futures):
                            write_record(future.result())
        except Exception as exc:
            logger.exception(
                "text2sparql vkg group failed: dataset={} vkg_id={}",
                dataset,
                vkg_id,
            )
            for sample in group_samples:
                record = build_empty_record(sample)
                record["status"] = "error"
                record["error"] = str(exc)
                write_record(record)

    finished_at = utc_now_iso()
    summary = _summarize(records, total=len(eval_rows))
    summary["processed_this_run"] = len(new_records)
    summary["skipped_existing"] = skipped_existing
    summary.update(
        {
            "task": "text2sparql",
            "input": str(input_path),
            "model_config": model_config,
            "model": model_meta["model"],
            "method": method,
            "prompt_name": prompt_name,
            "embedding_model_config": embedding_model_config,
            "embedding_model": embedding_client.model if embedding_client else None,
            "example_pool_path": str(example_pool_path) if example_pool_path else None,
            "example_split": example_split,
            "example_pool_size": len(train_pool),
            "eval_split": eval_split,
            "top_k": top_k,
            "concurrency": worker_count,
            "port_start": port_start,
            "port_end": port_end,
            "execution_backend": execution_backend,
            "materialized_graph_root": str(materialized_graph_root) if materialized_graph_root else None,
            "materialized_engine": materialized_engine if execution_backend == "materialized" else None,
            "materialized_custom_function_profile": (
                materialized_custom_function_profile if execution_backend == "materialized" else None
            ),
            "max_tokens": model_meta["request_params"].get("max_tokens"),
            "max_total_tokens": max_total_tokens,
            "resume": resume,
            "pending_at_start": len(pending_rows),
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
        }
    )
    write_json(output_dir / "summary.json", summary)
    run_config["finished_at_utc"] = finished_at
    run_config["processed_this_run"] = len(new_records)
    write_json(output_dir / "run_config.json", run_config)
    logger.info(
        "text2sparql run finished: processed={} ok={} errors={} execution_match={}",
        summary["processed_this_run"],
        summary["ok"],
        summary["errors"],
        summary["execution_match"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a lightweight Text2SPARQL baseline.")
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
    parser.add_argument("--embedding-model-config", default="local_qwen_3_embedding_8b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--example-pool",
        dest="example_pool_path",
        type=Path,
        default=None,
        help="Optional allowed external/example JSONL pool. The input file is never used as a training pool.",
    )
    parser.add_argument("--example-split", default=None)
    parser.add_argument("--eval-split", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--port-start", type=int, default=18100)
    parser.add_argument("--port-end", type=int, default=18200)
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help=(
            "Optional prompt+completion token budget. The runner estimates prompt tokens "
            "and lowers the API max_tokens sent for each request."
        ),
    )
    parser.add_argument("--execution-backend", choices=sorted(SUPPORTED_EXECUTION_BACKENDS), default="ontop")
    parser.add_argument("--materialized-graph-root", type=Path, default=None)
    parser.add_argument("--materialized-engine", choices=sorted(SUPPORTED_MATERIALIZED_ENGINES), default="rdflib")
    parser.add_argument(
        "--materialized-custom-function-profile",
        choices=sorted(SUPPORTED_CUSTOM_FUNCTION_PROFILES),
        default="none",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")
    if not args.overwrite and not args.resume and args.output.exists():
        raise SystemExit(f"output directory already exists; pass --overwrite to replace it: {args.output}")
    summary = run_text2sparql_baseline(
        input_path=args.input,
        databases_path=args.databases,
        dataset_ready_root=args.dataset_ready_root,
        output_dir=args.output,
        model_config=args.model_config,
        embedding_model_config=args.embedding_model_config or None,
        limit=args.limit,
        top_k=args.top_k,
        example_pool_path=args.example_pool_path,
        example_split=args.example_split,
        eval_split=args.eval_split,
        overwrite=args.overwrite,
        resume=args.resume,
        log_level=args.log_level,
        concurrency=args.concurrency,
        execution_backend=args.execution_backend,
        materialized_graph_root=args.materialized_graph_root,
        materialized_engine=args.materialized_engine,
        materialized_custom_function_profile=args.materialized_custom_function_profile,
        max_total_tokens=args.max_total_tokens,
        port_start=args.port_start,
        port_end=args.port_end,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
