"""Build explicit external Text2SPARQL example pools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import yaml


DEFAULT_CK25_URL = "https://github.com/eccenca/ck25-dataset"
DEFAULT_CK25_LICENSE = "CC-BY-4.0"
DEFAULT_SCIQA_URL = "https://huggingface.co/datasets/orkg/SciQA"
DEFAULT_SCIQA_LICENSE = "CC-BY-4.0"
ENCYCLOPEDIA_MARKERS = (
    "dbpedia.org",
    "wikidata.org",
    "wikipedia.org",
    "dbpedia",
    "wikidata",
    "wikipedia",
)


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _has_encyclopedia_marker(*values: str) -> bool:
    text = "\n".join(values).lower()
    return any(marker in text for marker in ENCYCLOPEDIA_MARKERS)


def load_ck25_examples(
    source_path: Path,
    *,
    exclude_encyclopedia_markers: bool = True,
) -> list[dict[str, Any]]:
    """Load CK25 corporate questions as runner-compatible examples."""
    data = yaml.safe_load(source_path.read_text(encoding="utf-8")) or {}
    dataset = data.get("dataset") or {}
    dataset_id = str(dataset.get("id", ""))
    prefix = str(dataset.get("prefix", "ck25"))

    rows: list[dict[str, Any]] = []
    for entry in data.get("questions") or []:
        question_id = str(entry.get("id", "")).strip()
        question_value = entry.get("question") or {}
        question = (
            question_value.get("en", "")
            if isinstance(question_value, dict)
            else str(question_value)
        ).strip()
        query_value = entry.get("query") or {}
        sparql = (
            query_value.get("sparql", "")
            if isinstance(query_value, dict)
            else str(query_value)
        ).strip()
        if not question_id or not question or not sparql:
            continue
        if exclude_encyclopedia_markers and _has_encyclopedia_marker(question, sparql):
            continue

        rows.append(
            {
                "id": f"{prefix}:{question_id}-en",
                "question": question,
                "sparql": sparql,
                "metadata": {
                    "source_dataset_id": dataset_id,
                    "source_question_id": question_id,
                    "features": _as_str_list(entry.get("features")),
                    "classes": _as_str_list(entry.get("classes")),
                    "properties": _as_str_list(entry.get("properties")),
                },
            }
        )
    return rows


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def load_sciqa_examples(
    parquet_paths: list[tuple[str, Path]],
    *,
    exclude_encyclopedia_markers: bool = True,
) -> list[dict[str, Any]]:
    """Load SciQA parquet splits as runner-compatible examples."""
    rows: list[dict[str, Any]] = []
    con = duckdb.connect()
    try:
        for split, parquet_path in parquet_paths:
            query = f"""
                SELECT
                  id,
                  query_type,
                  question.string AS question_text,
                  "query".sparql AS sparql,
                  template_id,
                  query_shape,
                  query_class,
                  auto_generated,
                  number_of_patterns
                FROM read_parquet('{_sql_path(parquet_path)}')
            """
            for (
                question_id,
                query_type,
                question,
                sparql,
                template_id,
                query_shape,
                query_class,
                auto_generated,
                number_of_patterns,
            ) in con.execute(query).fetchall():
                question_id = str(question_id).strip()
                question = str(question or "").strip()
                sparql = str(sparql or "").strip()
                if not question_id or not question or not sparql:
                    continue
                if exclude_encyclopedia_markers and _has_encyclopedia_marker(question, sparql):
                    continue
                rows.append(
                    {
                        "id": f"sciqa:{question_id}",
                        "question": question,
                        "sparql": sparql,
                        "metadata": {
                            "source_dataset_id": "orkg/SciQA",
                            "source_question_id": question_id,
                            "source_split": split,
                            "query_type": str(query_type or ""),
                            "template_id": str(template_id or ""),
                            "query_shape": str(query_shape or ""),
                            "query_class": str(query_class or ""),
                            "auto_generated": bool(auto_generated),
                            "number_of_patterns": int(number_of_patterns or 0),
                        },
                    }
                )
    finally:
        con.close()
    return rows


def write_example_pool(
    examples: list[dict[str, Any]],
    *,
    output_path: Path,
    manifest_path: Path | None,
    source_name: str,
    source_path: Path,
    source_url: str,
    license_name: str,
) -> dict[str, Any]:
    """Write examples to JSONL and a compact provenance manifest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_rows: list[dict[str, Any]] = []
    for example in examples:
        metadata = dict(example.get("metadata") or {})
        metadata.update(
            {
                "source": source_name,
                "source_url": source_url,
                "license": license_name,
            }
        )
        row = dict(example)
        row["metadata"] = metadata
        normalized_rows.append(row)

    with output_path.open("w", encoding="utf-8") as handle:
        for row in normalized_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "source_name": source_name,
        "source_path": str(source_path),
        "source_url": source_url,
        "license": license_name,
        "output_path": str(output_path),
        "record_count": len(normalized_rows),
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build external Text2SPARQL example pools.")
    subparsers = parser.add_subparsers(dest="source", required=True)

    ck25 = subparsers.add_parser("ck25", help="Build examples from CK25 questions.yml.")
    ck25.add_argument("--input", type=Path, required=True)
    ck25.add_argument("--output", type=Path, required=True)
    ck25.add_argument("--manifest", type=Path, default=None)
    ck25.add_argument("--source-url", default=DEFAULT_CK25_URL)
    ck25.add_argument("--license", default=DEFAULT_CK25_LICENSE)

    sciqa = subparsers.add_parser("sciqa", help="Build examples from SciQA parquet splits.")
    sciqa.add_argument("--parquet-dir", type=Path, required=True)
    sciqa.add_argument("--splits", nargs="+", default=["train", "validation"])
    sciqa.add_argument("--output", type=Path, required=True)
    sciqa.add_argument("--manifest", type=Path, default=None)
    sciqa.add_argument("--source-url", default=DEFAULT_SCIQA_URL)
    sciqa.add_argument("--license", default=DEFAULT_SCIQA_LICENSE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source == "ck25":
        examples = load_ck25_examples(args.input)
        manifest = write_example_pool(
            examples,
            output_path=args.output,
            manifest_path=args.manifest,
            source_name="ck25",
            source_path=args.input,
            source_url=args.source_url,
            license_name=args.license,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.source == "sciqa":
        parquet_paths = [
            (split, args.parquet_dir / f"{split}.parquet")
            for split in args.splits
        ]
        examples = load_sciqa_examples(parquet_paths)
        manifest = write_example_pool(
            examples,
            output_path=args.output,
            manifest_path=args.manifest,
            source_name="sciqa",
            source_path=args.parquet_dir,
            source_url=args.source_url,
            license_name=args.license,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
