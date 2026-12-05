from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_EVAL_SAMPLES = Path("datasets/processed/unified/non_federated_samples.jsonl")
DEFAULT_DATABASES = Path("datasets/processed/unified/databases.json")
DEFAULT_DATASET_READY_ROOT = Path("datasets/vkg_dataset_ready")
DEFAULT_OUTPUT = Path("outputs/text2sql/example_pools/external_train_disjoint_examples.jsonl")


def normalize_text(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def schema_signature_from_tables(tables: list[dict[str, Any]]) -> str:
    pieces: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    for table in tables:
        table_name = normalize_text(table.get("table") or table.get("name"))
        columns = tuple(
            sorted(
                (
                    normalize_text(column.get("name")),
                    normalize_type(column.get("type")),
                )
                for column in table.get("columns", [])
                if column.get("name")
            )
        )
        if table_name and columns:
            pieces.append((table_name, columns))
    return hashlib.sha256(json.dumps(sorted(pieces), sort_keys=True).encode("utf-8")).hexdigest()


def normalize_type(value: object) -> str:
    text = normalize_text(value)
    if text in {"bigint", "integer", "int", "smallint", "tinyint", "number"}:
        return "integer"
    if text in {"double", "float", "real", "numeric", "decimal"}:
        return "number"
    if text in {"varchar", "text", "string"}:
        return "text"
    if text.startswith("timestamp") or text in {"date", "datetime", "time"}:
        return text
    return text


def schema_signature_from_spider_table_json(row: dict[str, Any]) -> str:
    table_names = row.get("table_names_original") or row.get("table_names") or []
    table_to_columns: dict[int, list[tuple[str, str]]] = {}
    column_names = row.get("column_names_original") or row.get("column_names") or []
    column_types = row.get("column_types") or []
    for index, pair in enumerate(column_names):
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            continue
        table_index, column_name = pair
        if table_index == -1:
            continue
        column_type = column_types[index] if index < len(column_types) else ""
        table_to_columns.setdefault(int(table_index), []).append(
            (normalize_text(column_name), normalize_type(column_type))
        )
    pieces = [
        (normalize_text(table_names[table_index]), tuple(sorted(columns)))
        for table_index, columns in table_to_columns.items()
        if 0 <= table_index < len(table_names)
    ]
    return hashlib.sha256(json.dumps(sorted(pieces), sort_keys=True).encode("utf-8")).hexdigest()


def external_schema_signatures(source_root: Path) -> dict[tuple[str, str], str]:
    signatures: dict[tuple[str, str], str] = {}
    for origin, path in [
        ("bird_train", source_root / "bird_data/train/train/train_tables.json"),
        ("spider_train_spider", source_root / "spider_data/spider_data/tables.json"),
        ("spider_train_others", source_root / "spider_data/spider_data/tables.json"),
    ]:
        for row in read_json(path):
            db_id = str(row.get("db_id") or "").strip()
            if db_id:
                signatures[(origin, normalize_text(db_id))] = schema_signature_from_spider_table_json(row)
    return signatures


def load_eval_schema_signatures(databases_path: Path, dataset_ready_root: Path) -> set[str]:
    signatures: set[str] = set()
    for row in read_json(databases_path):
        schema_json_path = row.get("schema_json_path")
        if not schema_json_path:
            continue
        path = dataset_ready_root / schema_json_path
        data = read_json(path)
        signatures.add(schema_signature_from_tables(data.get("tables", [])))
    return signatures


def load_eval_blocklist(
    eval_samples_path: Path,
    databases_path: Path,
    dataset_ready_root: Path,
) -> dict[str, set[str]]:
    rows = read_jsonl(eval_samples_path)
    return {
        "ids": {normalize_text(row.get("id")) for row in rows},
        "db_ids": {normalize_text(row.get("db_id")) for row in rows},
        "vkg_ids": {normalize_text(row.get("vkg_id")) for row in rows},
        "questions": {normalize_text(row.get("question")) for row in rows},
        "sql": {normalize_text(row.get("sql")) for row in rows},
        "schema_signatures": load_eval_schema_signatures(databases_path, dataset_ready_root),
    }


def candidate_paths(source_root: Path) -> list[tuple[str, Path]]:
    return [
        ("bird_train", source_root / "bird_data/train/train/train.json"),
        ("spider_train_spider", source_root / "spider_data/spider_data/train_spider.json"),
        ("spider_train_others", source_root / "spider_data/spider_data/train_others.json"),
    ]


def iter_candidates(source_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    signatures = external_schema_signatures(source_root)
    for source_name, path in candidate_paths(source_root):
        data = read_json(path)
        for index, row in enumerate(data):
            question = str(row.get("question") or "").strip()
            sql = str(row.get("SQL") or row.get("query") or row.get("sql") or "").strip()
            db_id = str(row.get("db_id") or "").strip()
            if not question or not sql or not db_id:
                continue
            rows.append(
                {
                    "id": f"{source_name}-{index}",
                    "question": question,
                    "sql": sql,
                    "source": "train",
                    "origin": source_name,
                    "db_id": db_id,
                    "schema_signature": signatures.get((source_name, normalize_text(db_id))),
                    "source_path": str(path),
                }
            )
    return rows


def filter_candidates(
    candidates: list[dict[str, Any]],
    blocklist: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    filtered: list[dict[str, Any]] = []
    seen_question_sql: set[tuple[str, str]] = set()
    rejects: Counter[str] = Counter()
    for row in candidates:
        question = normalize_text(row["question"])
        sql = normalize_text(row["sql"])
        db_id = normalize_text(row["db_id"])
        schema_signature = str(row.get("schema_signature") or "")
        if db_id in blocklist["db_ids"] or db_id in blocklist["vkg_ids"]:
            rejects["eval_database_name_overlap"] += 1
            continue
        if schema_signature and schema_signature in blocklist["schema_signatures"]:
            rejects["eval_database_schema_overlap"] += 1
            continue
        if question in blocklist["questions"]:
            rejects["eval_question_overlap"] += 1
            continue
        if sql in blocklist["sql"]:
            rejects["eval_sql_overlap"] += 1
            continue
        key = (question, sql)
        if key in seen_question_sql:
            rejects["duplicate_question_sql"] += 1
            continue
        seen_question_sql.add(key)
        filtered.append(row)
    return filtered, rejects


def build_pool(
    *,
    source_root: Path,
    eval_samples_path: Path,
    databases_path: Path,
    dataset_ready_root: Path,
    output_path: Path,
    size: int,
    seed: int,
) -> dict[str, Any]:
    blocklist = load_eval_blocklist(eval_samples_path, databases_path, dataset_ready_root)
    candidates = iter_candidates(source_root)
    filtered, rejects = filter_candidates(candidates, blocklist)
    rng = random.Random(seed)
    selected = filtered[:]
    rng.shuffle(selected)
    if size > 0:
        selected = selected[:size]
    selected.sort(key=lambda row: row["id"])
    write_jsonl(output_path, selected)

    source_counts = Counter(row["origin"] for row in selected)
    source_db_counts = Counter((row["origin"], row["db_id"]) for row in selected)
    source_files = {name: path for name, path in candidate_paths(source_root)}
    manifest = {
        "output": str(output_path),
        "output_sha256": file_sha256(output_path),
        "size_requested": size,
        "size_written": len(selected),
        "seed": seed,
        "source_root": str(source_root),
        "eval_samples_path": str(eval_samples_path),
        "eval_samples_sha256": file_sha256(eval_samples_path),
        "databases_path": str(databases_path),
        "databases_sha256": file_sha256(databases_path),
        "dataset_ready_root": str(dataset_ready_root),
        "candidate_files": {
            name: {
                "path": str(path),
                "sha256": file_sha256(path),
            }
            for name, path in source_files.items()
        },
        "filter_policy": {
            "included_splits": ["bird_train", "spider_train_spider", "spider_train_others"],
            "excluded_if_db_id_or_vkg_id_in_eval": True,
            "excluded_if_schema_signature_in_eval": True,
            "excluded_if_question_in_eval": True,
            "excluded_if_sql_in_eval": True,
            "deduplicated_by_question_sql": True,
            "uses_eval_gold_as_prompt_examples": False,
        },
        "counts": {
            "raw_candidates": len(candidates),
            "eligible_after_filters": len(filtered),
            "written_by_origin": dict(sorted(source_counts.items())),
            "rejected_by_reason": dict(sorted(rejects.items())),
        },
        "eval_schema_signature_count": len(blocklist["schema_signatures"]),
        "written_db_count": len({row["db_id"] for row in selected}),
        "written_schema_signature_count": len({row.get("schema_signature") for row in selected if row.get("schema_signature")}),
        "written_top_origin_db_counts": [
            {"origin": origin, "db_id": db_id, "count": count}
            for (origin, db_id), count in source_db_counts.most_common(20)
        ],
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a non-overlapping external Text2SQL example pool.")
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help=(
            "Root of the external Text2SQL train corpora (contains bird_data/ and "
            "spider_data/). These live outside this repo; pass the path explicitly."
        ),
    )
    parser.add_argument("--eval-samples", type=Path, default=DEFAULT_EVAL_SAMPLES)
    parser.add_argument("--databases", type=Path, default=DEFAULT_DATABASES)
    parser.add_argument("--dataset-ready-root", type=Path, default=DEFAULT_DATASET_READY_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260603)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_pool(
        source_root=args.source_root,
        eval_samples_path=args.eval_samples,
        databases_path=args.databases,
        dataset_ready_root=args.dataset_ready_root,
        output_path=args.output,
        size=args.size,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
