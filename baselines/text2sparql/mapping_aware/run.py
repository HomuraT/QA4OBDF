from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from baselines.common.io import append_jsonl, write_json
from baselines.common.model_client import OpenAIChatModelClient, OpenAIEmbeddingModelClient
from baselines.common.sparql_tool import execute_sparql_tool
from baselines.text2sparql.ontology_schema import extract_schema_text
from baselines.text2sparql.runner import load_database_index, load_eval_rows
from src.evaluation.ports import _find_free_port
from src.ontop.endpoint import OntopEndpoint

from baselines.text2sparql.mapping_aware.context_levels import (
    VALID_ARMS, build_context, canonical_arm,
)
from baselines.text2sparql.mapping_aware.mapping_fewshot import exemplar_text, retrieve_top_k
from baselines.text2sparql.mapping_aware.mapping_parse import parse_obda
from baselines.text2sparql.mapping_aware.mapping_select import select_representative
from baselines.text2sparql.mapping_aware.pipeline import aggregate_metrics, run_sample_arms


def _load_samples(inputs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in inputs:
        rows.extend(load_eval_rows(path))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Mapping-aware text2sparql comparison")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True,
                        help="unified sample jsonl files (the 500-subset = the two subset250 files)")
    parser.add_argument("--databases", type=Path,
                        default=Path("datasets/processed/unified/databases.json"))
    parser.add_argument("--dataset-ready-root", type=Path,
                        default=Path("datasets/vkg_dataset_ready"))
    parser.add_argument("--model-config", default="local_qwen_3_5_9b")
    parser.add_argument("--embed-config", default="local_qwen_3_embedding_8b")
    parser.add_argument("--arms", default="ontology,mapping_all,mapping_rag")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-assertion-chars", type=int, default=6000)
    parser.add_argument("--request-timeout", type=float, default=600.0,
                        help="per-request timeout in seconds; large-context thinking calls "
                             "(e.g. 64k server) can exceed the default 300s")
    parser.add_argument("--sparql-timeout", type=float, default=60.0,
                        help="SPARQL execution read timeout (s); runaway model queries on big "
                             "fusion DBs hang Ontop, so fail them fast (default 60 vs the 420 default)")
    parser.add_argument("--sparql-retries", type=int, default=1,
                        help="SPARQL execution attempts; a deterministic query timeout won't "
                             "succeed on retry, so default to no retry")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in VALID_ARMS:
            raise SystemExit(f"unknown arm {arm}; choose from {sorted(VALID_ARMS)}")
    needs_embed = any(canonical_arm(a) in ("B", "M3B") for a in arms)

    args.out.mkdir(parents=True, exist_ok=True)
    logger.add(args.out / "run.log", level="INFO")

    samples = _load_samples(args.inputs)
    if args.limit:
        samples = samples[: args.limit]
    db_index = load_database_index(databases_path=args.databases, dataset_ready_root=args.dataset_ready_root)

    chat = OpenAIChatModelClient(args.model_config, timeout=args.request_timeout)
    embedder = OpenAIEmbeddingModelClient(args.embed_config) if needs_embed else None

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in samples:
        grouped[(str(s.get("dataset", "")), str(s.get("vkg_id", "")))].append(s)

    all_records: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}

    for (dataset, vkg_id), group in grouped.items():
        db_meta = db_index.get((dataset, vkg_id))
        if db_meta is None:
            logger.warning("no db_index entry for ({}, {}); skipping {} samples", dataset, vkg_id, len(group))
            continue
        try:
            vkg_dir = Path(db_meta["ontology_abs_path"]).parent
            schema_text = extract_schema_text(db_meta["ontology_abs_path"])
            model = parse_obda(vkg_dir / "vkg.obda")
            representative, sel_stats = select_representative(
                list(model.triple_maps),
                max_chars=args.max_assertion_chars,
                default_ns=model.default_ns,
            )
            coverage[f"{dataset}/{vkg_id}"] = {
                "mapping_count": len(model.triple_maps),
                "selection": sel_stats,
            }

            exemplar_embeddings: list[list[float]] = []
            if needs_embed and model.triple_maps:
                texts = [exemplar_text(tm, default_ns=model.default_ns) for tm in model.triple_maps]
                exemplar_embeddings = embedder.embed_texts(texts)

            static_ctx: dict[str, str] = {}
            for arm in arms:
                if canonical_arm(arm) in ("B", "M3B"):
                    continue
                block, _stats = build_context(
                    arm=arm, schema_text=schema_text, mapping_model=model,
                    representative=representative, max_assertion_chars=args.max_assertion_chars,
                )
                static_ctx[arm] = block

            port = _find_free_port()
            log_path = args.out / "ontop_logs" / f"{dataset}__{vkg_id}.log"
            with ExitStack() as stack:
                endpoint = stack.enter_context(
                    OntopEndpoint(vkg_dir, port=port, log_path=log_path)
                )
                endpoint_url = endpoint.sparql_url

                def execute_query(sparql: str) -> dict[str, Any]:
                    return execute_sparql_tool(
                        sparql, endpoint_url=endpoint_url,
                        read_timeout_s=args.sparql_timeout, max_retries=args.sparql_retries,
                    )

                def caller(prompt: str) -> dict[str, Any]:
                    # No max_tokens -> server uses all remaining context (max_model_len -
                    # prompt) for the completion, so long outputs aren't truncated.
                    return chat.complete(prompt).as_dict()

                for sample in group:
                    contexts = dict(static_ctx)
                    if needs_embed and exemplar_embeddings:
                        q_emb = embedder.embed_texts([str(sample.get("question", ""))])[0]
                        retrieved = retrieve_top_k(
                            list(model.triple_maps), exemplar_embeddings, q_emb, k=args.top_k
                        )
                        for arm in arms:
                            if canonical_arm(arm) in ("B", "M3B"):
                                block, _stats = build_context(
                                    arm=arm, schema_text=schema_text, mapping_model=model,
                                    representative=representative, retrieved=retrieved,
                                    max_assertion_chars=args.max_assertion_chars,
                                )
                                contexts[arm] = block

                    records = run_sample_arms(
                        sample, contexts=contexts, caller=caller,
                        execute_query=execute_query, mapping_count=len(model.triple_maps),
                    )
                    for r in records:
                        append_jsonl(args.out / f"predictions.{r['arm']}.jsonl", r)
                    all_records.extend(records)
            logger.info("done group dataset={} vkg_id={} samples={}", dataset, vkg_id, len(group))
        except Exception:
            logger.exception("group failed dataset={} vkg_id={}; skipping", dataset, vkg_id)
            continue

    metrics = aggregate_metrics(all_records)
    write_json(args.out / "metrics.json", metrics)
    write_json(args.out / "run_config.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [str(p) for p in args.inputs],
        "model_config": args.model_config,
        "embed_config": args.embed_config,
        "arms": arms,
        "top_k": args.top_k,
        "max_assertion_chars": args.max_assertion_chars,
        "request_timeout": args.request_timeout,
        "sparql_timeout": args.sparql_timeout,
        "sparql_retries": args.sparql_retries,
        "limit": args.limit,
        "n_samples": len(samples),
        "coverage": coverage,
        "model_metadata": chat.metadata(),
        "embed_metadata": embedder.metadata() if embedder else None,
    })
    logger.info("wrote metrics + run_config to {}", args.out)


if __name__ == "__main__":
    main()
