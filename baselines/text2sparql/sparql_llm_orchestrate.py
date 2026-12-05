"""Two-stage SPARQL-LLM Text2SPARQL orchestrator (runs in the MAIN project venv).

This process owns the OntopEndpoint lifecycle, scoring and output files. For each
VKG group it opens an Ontop endpoint, synthesises the per-group ``void.ttl`` (from
the VKG TBox) and ``examples.ttl`` (from the allowed few-shot pool), subprocess-calls
``sparql_llm_run_batch`` (inside the isolated sparql-llm venv) to generate predicted
SPARQL against that endpoint, then scores the predictions against the SAME open
endpoint and writes DFSL/ARUQULA-parity records.

The two venvs cannot share a single process (sparql-llm pulls fastembed/qdrant/
langchain pins that conflict with the main project dependency set), so the
sparql-llm driver is reached through a subprocess boundary — mirroring ARUQULA.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from baselines.common.io import append_jsonl, read_jsonl, write_json
from baselines.common.sparql_tool import evaluate_sparql_execution, execute_sparql_tool
from baselines.text2sparql.ontology_metadata import load_ontology_metadata
from baselines.text2sparql.runner import (
    _summarize,
    _vkg_dir_for,
    load_allowed_example_pool,
    load_database_index,
)
from baselines.text2sparql.sparql_llm_examples_from_pool import write_examples_file
from baselines.text2sparql.sparql_llm_void_from_ontology import write_void_file
from src.evaluation.ports import _find_free_port
from src.ontop.endpoint import OntopEndpoint

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = Path("datasets/processed/unified/non_federated_samples.jsonl")
DEFAULT_DATABASES = Path("datasets/processed/unified/databases.json")
DEFAULT_DATASET_READY_ROOT = Path("datasets/vkg_dataset_ready")
DEFAULT_VENV_PYTHON = Path("baselines/text2sparql/.venv_sparql_llm/bin/python")
DEFAULT_EXAMPLE_POOL = Path(
    "baselines/text2sparql/fewshot_sources/manual_format/manual_format_examples.jsonl"
)
RUN_BATCH_MODULE = "baselines.text2sparql.sparql_llm_run_batch"

METHOD = "sparql_llm"
MODEL = "Qwen/Qwen3-8B"
MODEL_CONFIG = "local_qwen_3_8b"

# Generous per-question subprocess budget (retrieval + up to MAX_TRY completions
# plus deterministic VoID validation per question).
PER_QUESTION_TIMEOUT_S = 900

# How often (seconds) the orchestrator tails the run_batch output file for newly
# appended prediction lines. Modest so we don't busy-spin, small enough that
# predictions become durable within a few seconds of run_batch emitting them.
POLL_INTERVAL_S = 3.0

# Default number of VKG groups processed concurrently. Each group spins up its
# own Ontop endpoint (a separate JVM + DuckDB), so this is the dominant memory
# knob. 4 is conservative; 8 is aggressive on a shared box.
DEFAULT_CONCURRENCY = 4

# Localhost TCP port window for Ontop endpoints. Each concurrent worker gets a
# disjoint sub-window so two workers never bind the same port; within its window
# a worker still falls back to _find_free_port to skip a stale-held port.
PORT_RANGE_START = 18100
PORT_RANGE_END = 18900
PORT_WINDOW_PER_WORKER = 20


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_api_key_reader(api_name: str = "local") -> str:
    """Read an API key for ``api_name`` without ever printing it.

    Defaults to ``local`` so the legacy zero-arg call site keeps reading the
    local gateway key; ``--model-config`` resolution passes the model-config's
    own ``api_name`` so a 32B run reads ITS gateway's key.
    """

    from src.config.api_and_models import apis

    return str(apis[api_name]["api_key"])


def _default_api_base_reader(api_name: str = "local") -> str:
    """Read ``api_name``'s base URL (OpenAI-compatible, needs the /v1 suffix).

    Defaults to ``local`` for back-compat; ``--model-config`` resolution passes
    the model-config's own ``api_name``. The ``/v1`` suffix behavior is unchanged.
    """

    from src.config.api_and_models import apis

    base = str(apis[api_name]["base_url"]).rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _resolve_model_config(model_config: str) -> dict[str, str]:
    """Resolve a project model-config key to {model, api_name}.

    Reads ``api_model_configs[model_config]`` so the orchestrator can derive the
    real served model and the gateway ``api_name`` to read its base URL / key
    from. Never returns or logs secrets (only the api_name handle).
    """

    from src.config.api_and_models import api_model_configs

    cfg = api_model_configs[model_config]
    return {"model": str(cfg["model"]), "api_name": str(cfg["api_name"])}


def _default_endpoint_factory(*, vkg_dir: Path, port: int, log_path: Path) -> OntopEndpoint:
    return OntopEndpoint(vkg_dir, port=port, log_path=log_path)


def _default_port_factory(worker_index: int) -> int:
    """Pick a free port inside the worker's disjoint sub-window.

    Each worker slot owns ``[start + i*window, start + (i+1)*window)``, so two
    concurrent workers can never request the same port even if ``_find_free_port``
    races (their search ranges do not overlap). Within its window the worker
    still scans for a free port to skip a port left in TIME_WAIT by a prior group.
    """

    win_start = PORT_RANGE_START + worker_index * PORT_WINDOW_PER_WORKER
    win_end = min(win_start + PORT_WINDOW_PER_WORKER, PORT_RANGE_END)
    return _find_free_port(win_start, win_end)


def _load_samples(input_path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]
    return rows


def _vkg_namespace(ontology_ttl_path: Any) -> str:
    """Derive the per-VKG base namespace the same way the rest of the codebase does.

    The VKG namespace is the ontology's ``default_prefix`` recorded in the adjacent
    ontology_metadata.json (declared ``:`` prefix, else ontology IRI + ``#``, else
    most common subject namespace). Used only to namespace synthetic example IRIs;
    falls back to a stable local namespace if metadata is unavailable.
    """

    if not ontology_ttl_path:
        return "http://example.org/sparql-llm/"
    try:
        return str(load_ontology_metadata(Path(ontology_ttl_path))["default_prefix"])
    except Exception:  # pragma: no cover - defensive; only example IRIs depend on it
        return "http://example.org/sparql-llm/"


# Sentinel error written when run_batch exited WITHOUT ever emitting a line for
# a question (subprocess died early / never reached it). These records are NOT
# real results — they are placeholders so the per-id count stays exact — so
# --resume RETRIES them (treats them as still-pending) instead of stranding them.
NO_PREDICTION_ERROR = "no prediction returned by sparql_llm run_batch"


def _load_completed_ids(predictions_path: Path) -> set[str]:
    """Ids considered done for --resume.

    An ``ok`` record, or an ``error`` record that carries a genuine generation /
    scoring result, is terminal. An ``error`` record marked ``resumable`` (the
    subprocess never produced a line for it) is NOT done: resume must retry it.
    The last record for an id wins, so a later real result supersedes an earlier
    resumable placeholder.
    """
    if not predictions_path.exists():
        return set()
    status_by_id: dict[str, bool] = {}
    for row in read_jsonl(predictions_path):
        sample_id = row.get("id")
        if not sample_id or row.get("status") not in {"ok", "error"}:
            continue
        done = not bool(row.get("resumable"))
        status_by_id[str(sample_id)] = done
    return {sid for sid, done in status_by_id.items() if done}


def _build_record(
    sample: dict[str, Any],
    *,
    model: str = MODEL,
    model_config: str = MODEL_CONFIG,
) -> dict[str, Any]:
    return {
        "id": str(sample.get("id", "")),
        "dataset": str(sample.get("dataset", "")),
        "vkg_id": str(sample.get("vkg_id", "")),
        "db_id": sample.get("db_id", ""),
        "question": sample.get("question", ""),
        "gold_sparql": str(sample.get("sparql", "")),
        "pred_sparql": "",
        "raw_output": "",
        "method": METHOD,
        "model": model,
        "model_config": model_config,
        "status": "ok",
        "error": None,
        # True only for placeholder error records the subprocess never produced
        # output for; --resume retries these. Real ok/error results stay False.
        "resumable": False,
        "usage": {},
        "latency_seconds": None,
        "execution_match": False,
        "execution_error": None,
        "table_similarity_score": None,
        "gold_execution": {},
        "pred_execution": {},
        "execution_diff": {},
    }


def run_sparql_llm_orchestration(
    *,
    input_path: Path,
    databases_path: Path,
    dataset_ready_root: Path,
    output_dir: Path,
    venv_python: Path,
    model: str | None = None,
    model_config: str = MODEL_CONFIG,
    api_base: str | None = None,
    example_pool_path: Path | None = None,
    example_split: str | None = None,
    limit: int | None = None,
    resume: bool = False,
    concurrency: int = DEFAULT_CONCURRENCY,
    endpoint_factory: Callable[..., Any] | None = None,
    port_factory: Callable[[int], int] | None = None,
    subprocess_popen: Callable[..., Any] | None = None,
    poll_interval_s: float = POLL_INTERVAL_S,
    evaluate_fn: Callable[..., dict[str, Any]] | None = None,
    sparql_executor: Callable[..., dict[str, Any]] | None = None,
    api_key_reader: Callable[..., str] | None = None,
    api_base_reader: Callable[..., str] | None = None,
    config_resolver: Callable[[str], dict[str, str]] | None = None,
) -> dict[str, Any]:
    started_at = utc_now_iso()
    # The subprocess runs with cwd=REPO_ROOT, so a relative interpreter path would
    # not resolve. Make it absolute WITHOUT following symlinks: the venv's python
    # is a symlink to the system interpreter, and Path.resolve() would follow it
    # to /usr/bin and break venv detection (pyvenv.cfg lookup).
    venv_python = Path(os.path.abspath(venv_python))
    concurrency = max(1, int(concurrency))
    endpoint_factory = endpoint_factory or _default_endpoint_factory
    # Each worker is handed a disjoint port sub-window keyed by its slot index,
    # so two concurrent endpoints can never collide; _find_free_port only skips
    # stale-held ports inside that worker's own window.
    port_factory = port_factory or _default_port_factory
    subprocess_popen = subprocess_popen or subprocess.Popen
    evaluate_fn = evaluate_fn or evaluate_sparql_execution
    sparql_executor = sparql_executor or execute_sparql_tool
    api_key_reader = api_key_reader or _default_api_key_reader
    api_base_reader = api_base_reader or _default_api_base_reader
    config_resolver = config_resolver or _resolve_model_config

    # Resolve model + gateway api_name from the project model-config. An explicit
    # --model wins over the config's served model; otherwise we use the config's.
    # api_name selects which gateway's base URL / key the readers consult (the
    # record's model_config field is ALWAYS the requested model_config key, so a
    # 32B run is labeled correctly and stays comparable to DFSL/ARUQULA).
    resolved = config_resolver(model_config)
    resolved_model = model if model is not None else resolved["model"]
    api_name = resolved["api_name"]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ontop").mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    run_log_path = output_dir / "run.log"

    samples = _load_samples(input_path, limit=limit)
    db_index = load_database_index(databases_path, dataset_ready_root=dataset_ready_root)
    # Allowed few-shot pool -> turned into a sparql-examples turtle per group.
    example_pool = load_allowed_example_pool(example_pool_path, example_split=example_split)

    completed_ids = _load_completed_ids(predictions_path) if resume else set()
    skipped_existing = len(completed_ids)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[(str(sample.get("dataset", "")), str(sample.get("vkg_id", "")))].append(sample)

    # Read the API key + base once (never logged / written to output). Both honor
    # the resolved gateway api_name; an explicit --api-base still overrides.
    local_api_key = api_key_reader(api_name)
    local_api_base = api_base or api_base_reader(api_name)

    run_config = {
        "task": "text2sparql",
        "method": METHOD,
        "model": resolved_model,
        "model_config": model_config,
        "input": str(input_path),
        "databases": str(databases_path),
        "dataset_ready_root": str(dataset_ready_root),
        "output": str(output_dir),
        "venv_python": str(venv_python),
        "example_pool_path": str(example_pool_path) if example_pool_path else None,
        "example_split": example_split,
        "example_pool_size": len(example_pool),
        "limit": limit,
        "resume": resume,
        "concurrency": concurrency,
        "skipped_existing": skipped_existing,
        "started_at_utc": started_at,
    }
    write_json(output_dir / "run_config.json", run_config)

    new_records: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    if resume and predictions_path.exists():
        all_records = list(read_jsonl(predictions_path))

    # All file/list mutations shared across worker threads go through this lock.
    write_lock = threading.Lock()
    # Pool of disjoint port-window slot indices. A group claims a slot only while
    # it is actively running, so the slot (and its port window) is never shared
    # by two concurrently-running endpoints. Bounded to `concurrency` slots.
    slot_pool: "queue.Queue[int]" = queue.Queue()
    for slot in range(concurrency):
        slot_pool.put(slot)

    def _log(message: str) -> None:
        logger.info(message)
        with write_lock:
            with run_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{utc_now_iso()} {message}\n")

    def _commit_record(record: dict[str, Any]) -> None:
        """Serialized append of ONE record (keeps --resume valid mid-run).

        Every per-question record is flushed to predictions.jsonl as soon as it
        is scored, so killing the orchestrator mid-group keeps every question
        already on disk and a later --resume continues from the next one.
        """
        with write_lock:
            append_jsonl(predictions_path, record)
            new_records.append(record)
            all_records.append(record)
            completed_ids.add(str(record.get("id", "")))

    def _score_and_commit(
        sample: dict[str, Any],
        pred_entry: dict[str, Any] | None,
        group_executor: Callable[..., dict[str, Any]],
        latency_seconds: float | None,
    ) -> None:
        """Build + score ONE question's record against the open endpoint, persist it."""
        record = _build_record(sample, model=resolved_model, model_config=model_config)
        record["latency_seconds"] = latency_seconds
        if pred_entry is None:
            # The subprocess never emitted a line for this question. Persist a
            # placeholder so the per-id count stays exact, but mark it resumable
            # so a later --resume retries it instead of treating it as a result.
            record["status"] = "error"
            record["error"] = NO_PREDICTION_ERROR
            record["resumable"] = True
        else:
            record["pred_sparql"] = pred_entry.get("pred_sparql") or ""
            record["raw_output"] = pred_entry.get("raw_output") or ""
            gen_error = pred_entry.get("error")
            # A non-null error OR an empty pred_sparql is a failed prediction; it
            # still gets scored (against the open endpoint) as a non-match.
            if gen_error:
                record["status"] = "error"
                record["error"] = str(gen_error)
        try:
            record.update(
                evaluate_fn(
                    gold_sparql=record["gold_sparql"],
                    pred_sparql=record["pred_sparql"],
                    execute_sparql=group_executor,
                )
            )
        except Exception as exc:  # pragma: no cover - defensive
            record["status"] = "error"
            record["error"] = (record["error"] or "") + f" | scoring failed: {exc}"
        _commit_record(record)

    def _share_latency(group_started: float, n: int) -> float | None:
        # Attribute per-VKG wall-clock-so-far evenly across the group's records.
        if not n:
            return None
        return round((time.time() - group_started) / n, 4)

    def _process_group(
        dataset: str,
        vkg_id: str,
        pending: list[dict[str, Any]],
    ) -> None:
        group_started = time.time()
        try:
            db_meta = db_index[(dataset, vkg_id)]
        except KeyError:
            error = f"no database entry for dataset={dataset} vkg_id={vkg_id}"
            _log(error)
            for sample in pending:
                record = _build_record(sample, model=resolved_model, model_config=model_config)
                record["status"] = "error"
                record["error"] = error
                record["latency_seconds"] = 0.0
                _commit_record(record)
            return

        vkg_dir = _vkg_dir_for(db_meta, dataset_ready_root=dataset_ready_root)
        # Claim a free port-window slot for the lifetime of this group. Because
        # there are exactly `concurrency` slots and the pool blocks when empty,
        # no two concurrently-running endpoints ever share a window -> no port
        # collision. The slot is returned in `finally` so the next group reuses it.
        worker_index = slot_pool.get()
        port = port_factory(worker_index)
        _log(
            f"vkg group started dataset={dataset} vkg_id={vkg_id} "
            f"pending={len(pending)} port={port} slot={worker_index}"
        )

        # Track which pending ids still need a record so we can both stream as
        # predictions arrive and, at the end, error-out any that never did.
        remaining: dict[str, dict[str, Any]] = {
            str(s.get("id", "")): s for s in pending
        }
        try:
            with endpoint_factory(
                vkg_dir=vkg_dir,
                port=port,
                log_path=output_dir / "ontop" / f"{dataset}_{vkg_id}.log",
            ) as endpoint:
                endpoint_url = str(endpoint.sparql_url)
                group_executor = lambda query, url=endpoint_url: sparql_executor(
                    query, endpoint_url=url
                )

                # Stream generation: launch run_batch (non-blocking) and consume
                # its per-question output INCREMENTALLY, scoring + persisting each
                # prediction the moment it is emitted.
                _stream_predictions(
                    pending=pending,
                    remaining=remaining,
                    endpoint_url=endpoint_url,
                    ontology_ttl_path=db_meta.get("ontology_abs_path"),
                    vkg_dir=vkg_dir,
                    example_pool=example_pool,
                    venv_python=venv_python,
                    model=resolved_model,
                    local_api_key=local_api_key,
                    local_api_base=local_api_base,
                    subprocess_popen=subprocess_popen,
                    run_log_path=run_log_path,
                    log_lock=write_lock,
                    timeout_s=PER_QUESTION_TIMEOUT_S * max(1, len(pending)),
                    output_dir=output_dir,
                    group_key=f"{dataset}_{vkg_id}",
                    poll_interval_s=poll_interval_s,
                    score_and_commit=lambda sample, pred_entry: _score_and_commit(
                        sample,
                        pred_entry,
                        group_executor,
                        _share_latency(group_started, len(pending)),
                    ),
                )

                # Drain: any pending id that never produced a prediction line is
                # an error (subprocess died early / skipped the question).
                for sample_id, sample in list(remaining.items()):
                    _score_and_commit(
                        sample, None, group_executor,
                        _share_latency(group_started, len(pending)),
                    )
                    remaining.pop(sample_id, None)
        except Exception as exc:
            # Failure isolation: one group's endpoint/subprocess blowing up must
            # not kill the run. Mark its STILL-pending samples as errors and
            # continue. Questions already streamed + committed above are kept.
            error = f"vkg group failed dataset={dataset} vkg_id={vkg_id}: {exc}"
            logger.exception(error)
            with write_lock:
                with run_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"{utc_now_iso()} {error}\n")
            for sample in remaining.values():
                record = _build_record(sample, model=resolved_model, model_config=model_config)
                record["status"] = "error"
                record["error"] = str(exc)
                record["latency_seconds"] = _share_latency(group_started, len(pending))
                _commit_record(record)
        finally:
            # Release the port-window slot so a queued group can reuse it.
            slot_pool.put(worker_index)

    # Build the worklist: drop fully-completed groups, keep only pending ids.
    worklist: list[tuple[str, str, list[dict[str, Any]]]] = []
    for (dataset, vkg_id), group_samples in grouped.items():
        pending = [s for s in group_samples if str(s.get("id", "")) not in completed_ids]
        if not pending:
            _log(f"skip vkg group dataset={dataset} vkg_id={vkg_id} (all completed)")
            continue
        worklist.append((dataset, vkg_id, pending))

    effective_workers = max(1, min(concurrency, len(worklist))) if worklist else 1
    if effective_workers <= 1:
        for dataset, vkg_id, pending in worklist:
            _process_group(dataset, vkg_id, pending)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            futures = {
                pool.submit(_process_group, dataset, vkg_id, pending): (dataset, vkg_id)
                for dataset, vkg_id, pending in worklist
            }
            for future in as_completed(futures):
                # _process_group swallows per-group failures; a raised exception
                # here is an orchestration bug. Log and keep collecting others.
                exc = future.exception()
                if exc is not None:  # pragma: no cover - defensive
                    dataset, vkg_id = futures[future]
                    logger.exception(
                        f"unexpected error in worker dataset={dataset} vkg_id={vkg_id}: {exc}"
                    )

    finished_at = utc_now_iso()
    # Deduplicate by id (last record wins) before summarizing: a --resume retry of
    # a resumable placeholder appends a NEW real record for the same id, so the
    # raw list can hold two rows per retried id. The on-disk predictions.jsonl is
    # an append-only log (both kept for audit), but counts must reflect one per id.
    deduped: dict[str, dict[str, Any]] = {}
    for record in all_records:
        deduped[str(record.get("id", ""))] = record
    summary = _summarize(list(deduped.values()), total=len(samples))
    summary["processed_this_run"] = len(new_records)
    summary["skipped_existing"] = skipped_existing
    summary.update(
        {
            "task": "text2sparql",
            "method": METHOD,
            "model": resolved_model,
            "model_config": model_config,
            "input": str(input_path),
            "example_pool_path": str(example_pool_path) if example_pool_path else None,
            "example_split": example_split,
            "example_pool_size": len(example_pool),
            "resume": resume,
            "concurrency": concurrency,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
        }
    )
    write_json(output_dir / "summary.json", summary)
    run_config["finished_at_utc"] = finished_at
    run_config["processed_this_run"] = len(new_records)
    write_json(output_dir / "run_config.json", run_config)
    _log(
        f"run finished processed={summary['processed_this_run']} "
        f"ok={summary['ok']} errors={summary['errors']} "
        f"execution_match={summary['execution_match']}"
    )
    return summary


def _prepare_group_files(
    *,
    ontology_ttl_path: Any,
    vkg_dir: Path,
    example_pool: list[dict[str, Any]],
    scratch: Path,
) -> tuple[str, str]:
    """Write the per-group ``void.ttl`` + ``examples.ttl`` the driver consumes.

    void.ttl is synthesised from the VKG TBox (domain/range -> class-level VoID);
    examples.ttl is the allowed few-shot pool rendered as sparql-examples turtle,
    IRI-namespaced under the VKG namespace so example IRIs never collide.
    """
    ttl = Path(ontology_ttl_path) if ontology_ttl_path else (vkg_dir / "vkg.ttl")
    void_path = scratch / "void.ttl"
    examples_path = scratch / "examples.ttl"
    write_void_file(ttl, void_path)
    base_iri = f"{_vkg_namespace(ttl)}examples/"
    write_examples_file(example_pool, examples_path, base_iri=base_iri)
    return str(void_path), str(examples_path)


def _stream_predictions(
    *,
    pending: list[dict[str, Any]],
    remaining: dict[str, dict[str, Any]],
    endpoint_url: str,
    ontology_ttl_path: Any,
    vkg_dir: Path,
    example_pool: list[dict[str, Any]],
    venv_python: Path,
    model: str,
    local_api_key: str,
    local_api_base: str,
    subprocess_popen: Callable[..., Any],
    run_log_path: Path,
    timeout_s: int,
    output_dir: Path,
    group_key: str,
    score_and_commit: Callable[[dict[str, Any], dict[str, Any] | None], None],
    poll_interval_s: float = POLL_INTERVAL_S,
    log_lock: "threading.Lock | None" = None,
) -> None:
    """Launch run_batch (non-blocking) and consume its output INCREMENTALLY.

    run_batch writes one JSON line per question to ``--output`` and flushes per
    line, so partial output exists while it runs. We tail that file: every poll
    cycle we parse any newly-appended COMPLETE JSON lines (a trailing partial
    line is left for the next cycle) and hand each prediction to
    ``score_and_commit``, which scores it against the still-open endpoint and
    appends it to predictions.jsonl immediately. Each committed id is removed
    from ``remaining`` so the caller can error-out the leftover at the end.

    The run_batch output file lives under the run's output dir (tailable for
    debugging) rather than a temp dir that vanishes on interrupt.
    """

    # run_batch is launched with cwd=REPO_ROOT, so every path handed to it (and
    # used by us to tail) MUST be absolute — a relative path would resolve against
    # REPO_ROOT, but we resolve explicitly to be robust to any cwd.
    gen_dir = (output_dir / "sparql_llm_run_batch" / group_key).resolve()
    gen_dir.mkdir(parents=True, exist_ok=True)
    questions_path = gen_dir / "questions.jsonl"
    output_path = gen_dir / "predictions.jsonl"
    # Start fresh: the driver opens --output in APPEND mode, so a stale file from
    # an earlier interrupted run would otherwise be replayed (and duplicate rows).
    # The orchestrator's own predictions.jsonl is the durable record; this file is
    # a transient stream buffer that must be truncated per invocation.
    with contextlib.suppress(FileNotFoundError):
        output_path.unlink()

    # Per-group void + examples turtle the driver loads to build its index.
    void_file, examples_file = _prepare_group_files(
        ontology_ttl_path=ontology_ttl_path,
        vkg_dir=vkg_dir,
        example_pool=example_pool,
        scratch=gen_dir,
    )

    with questions_path.open("w", encoding="utf-8") as fh:
        for sample in pending:
            fh.write(
                json.dumps(
                    {
                        "id": str(sample.get("id", "")),
                        "question": sample.get("question", ""),
                        "endpoint_url": endpoint_url,
                        "void_file": void_file,
                        "examples_file": examples_file,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    cmd = [
        str(venv_python),
        "-m",
        RUN_BATCH_MODULE,
        "--input",
        str(questions_path),
        "--output",
        str(output_path),
        "--model",
        model,
        "--api-base",
        local_api_base,
    ]
    # Strip the parent (main venv / uv) interpreter context so the sparql-llm
    # venv python uses its OWN site-packages. Inheriting PYTHONPATH / VIRTUAL_ENV
    # from `uv run` shadows fastembed/qdrant/langchain and friends.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME"}
        and not k.startswith("UV_")
    }
    # The driver reads the API key from --api-key-env (default LOCAL_LLM_API_KEY)
    # and forwards it to ChatOpenAI as the OpenAI key for the local gateway.
    env.update(
        {
            "LOCAL_LLM_API_KEY": local_api_key,
            "OPENAI_API_KEY": local_api_key,
        }
    )

    # Capture run_batch stdout/stderr to a file (we no longer block on
    # communicate(), and PIPE buffers can deadlock if we never drain them).
    log_path = gen_dir / "run_batch.log"
    seen_ids: set[str] = set()
    deadline = time.monotonic() + timeout_s

    def _consume_new_lines(consumed_lines: int) -> int:
        """Parse complete JSON lines past ``consumed_lines``; commit each new id.

        Returns the new consumed-line count. A trailing line WITHOUT a newline
        is treated as partial and not consumed (so we never parse half a record).
        """
        if not output_path.exists():
            return consumed_lines
        text = output_path.read_text(encoding="utf-8")
        if not text:
            return consumed_lines
        # Only fully-terminated lines are safe to parse; a final fragment with no
        # newline is still being written. ``text.split("\n")`` always yields a
        # trailing element after the last "\n" — the empty string when the text
        # ends in "\n", or the in-progress partial line otherwise. Dropping it
        # via [:-1] leaves exactly the complete lines.
        full_lines = text.split("\n")[:-1]
        for idx in range(consumed_lines, len(full_lines)):
            line = full_lines[idx].strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Defensive: a line we counted as complete failed to parse. Skip
                # it this cycle; if it was truly partial the count won't advance.
                return idx
            sample_id = str(row.get("id", ""))
            if sample_id in seen_ids:
                continue
            sample = remaining.pop(sample_id, None)
            if sample is None:
                # An id not in our pending set (or already drained) — ignore.
                seen_ids.add(sample_id)
                continue
            seen_ids.add(sample_id)
            score_and_commit(sample, row)
        return len(full_lines)

    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess_popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        consumed = 0
        timed_out = False
        try:
            while True:
                rc = proc.poll()
                consumed = _consume_new_lines(consumed)
                if rc is not None:
                    break
                if time.monotonic() > deadline:
                    timed_out = True
                    with contextlib.suppress(Exception):
                        proc.kill()
                    break
                time.sleep(poll_interval_s)
        finally:
            # One final drain after exit to catch lines flushed just before the
            # process ended (or anything written between our last poll and exit).
            consumed = _consume_new_lines(consumed)

        rc = getattr(proc, "returncode", None)

    lock_ctx = log_lock if log_lock is not None else contextlib.nullcontext()
    with lock_ctx:
        with run_log_path.open("a", encoding="utf-8") as fh:
            fh.write(
                f"{utc_now_iso()} run_batch group={group_key} rc={rc} "
                f"streamed={len(seen_ids)} remaining={len(remaining)}"
                + (" TIMED_OUT" if timed_out else "")
                + "\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPARQL-LLM two-stage Text2SPARQL orchestrator.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--databases", type=Path, default=DEFAULT_DATABASES)
    parser.add_argument("--dataset-ready-root", type=Path, default=DEFAULT_DATASET_READY_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--venv-python",
        type=Path,
        default=DEFAULT_VENV_PYTHON,
        help="Interpreter of the isolated sparql-llm venv that runs run_batch.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Served model id. If omitted, resolved from --model-config "
            "(api_model_configs[mc]['model']). An explicit value overrides it."
        ),
    )
    parser.add_argument(
        "--model-config",
        default=MODEL_CONFIG,
        help=(
            "Project model-config key (src.config.api_and_models.api_model_configs). "
            "Resolves the served model + gateway api_name (base URL / key) and is "
            "recorded verbatim as the record's model_config for baseline comparability. "
            f"Default {MODEL_CONFIG!r}."
        ),
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help=(
            "OpenAI-compatible base URL (with /v1). Defaults to the gateway resolved "
            "from --model-config's api_name."
        ),
    )
    parser.add_argument(
        "--example-pool",
        dest="example_pool_path",
        type=Path,
        default=DEFAULT_EXAMPLE_POOL,
        help=(
            "Allowed few-shot example JSONL pool rendered into the per-group "
            "examples.ttl (SciQA / CK25 selectable via a different path/split)."
        ),
    )
    parser.add_argument("--example-split", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=(
            "Number of VKG groups to process concurrently. Each group runs its "
            "own Ontop endpoint (separate JVM + DuckDB), so this is the dominant "
            f"memory knob. Default {DEFAULT_CONCURRENCY} is conservative; 8 is "
            "aggressive on a shared box."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_sparql_llm_orchestration(
        input_path=args.input,
        databases_path=args.databases,
        dataset_ready_root=args.dataset_ready_root,
        output_dir=args.output,
        venv_python=args.venv_python,
        model=args.model,
        model_config=args.model_config,
        api_base=args.api_base,
        example_pool_path=args.example_pool_path,
        example_split=args.example_split,
        limit=args.limit,
        resume=args.resume,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
