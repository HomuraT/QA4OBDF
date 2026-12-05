from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from math import sqrt
from pathlib import Path
from typing import Any

from baselines.common.io import read_jsonl
from baselines.text2sql.common.extraction import extract_sql, normalize_sql

ModelCall = Callable[[str], Any]
EmbeddingCall = Callable[[list[str]], list[list[float]]]

PUBLIC_SOURCE = "BeachWang/DAIL-SQL"
DISALLOWED_EXAMPLE_SOURCES = {"eval", "evaluation", "test", "target", "gold"}


def _as_dict(model_result: Any) -> dict[str, Any]:
    if hasattr(model_result, "as_dict"):
        return model_result.as_dict()
    return model_result


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _counter_cosine(left: str, right: str) -> float:
    left_counter = Counter(_tokens(left))
    right_counter = Counter(_tokens(right))
    if not left_counter or not right_counter:
        return 0.0
    dot = sum(left_counter[token] * right_counter.get(token, 0) for token in left_counter)
    left_norm = sqrt(sum(value * value for value in left_counter.values()))
    right_norm = sqrt(sum(value * value for value in right_counter.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _vector_cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(l * r for l, r in zip(left, right, strict=True))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _sql_skeleton(sql: str) -> str:
    clean = normalize_sql(sql)
    clean = re.sub(r"'[^']*'", "_", clean)
    clean = re.sub(r"\b-?\d+(?:\.\d+)?\b", "_", clean)
    keywords = {
        "select",
        "from",
        "where",
        "join",
        "left",
        "right",
        "inner",
        "outer",
        "on",
        "group",
        "by",
        "order",
        "having",
        "limit",
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "distinct",
        "and",
        "or",
        "as",
        "desc",
        "asc",
        "union",
        "intersect",
        "except",
        "in",
        "not",
        "like",
        "between",
        "case",
        "when",
        "then",
        "else",
        "end",
    }
    pieces: list[str] = []
    for token in re.findall(r"[a-z_][a-z0-9_]*|[(),=*<>!+-]", clean):
        pieces.append(token if token in keywords or not re.match(r"[a-z_]", token) else "_")
    skeleton = " ".join(pieces)
    while "_ , _" in skeleton:
        skeleton = skeleton.replace("_ , _", "_")
    return re.sub(r"\s+", " ", skeleton).strip()


def _jaccard(left: str, right: str) -> float:
    left_tokens = left.split()
    right_tokens = right.split()
    if not left_tokens or not right_tokens:
        return 0.0
    left_counter = Counter(left_tokens)
    right_counter = Counter(right_tokens)
    intersection = sum(min(left_counter[token], right_counter[token]) for token in left_counter)
    union = len(left_tokens) + len(right_tokens) - intersection
    return intersection / union if union else 0.0


def _format_examples(examples: list[dict[str, Any]]) -> str:
    if not examples:
        return ""
    blocks = ["/* Some SQL examples are provided based on similar problems: */"]
    for example in examples:
        blocks.append(
            "/* Answer the following: "
            f"{str(example.get('question', '')).strip()} */\n"
            f"{str(example.get('sql') or example.get('query') or '').strip()}"
        )
    return "\n\n".join(blocks) + "\n\n"


def format_dail_sql_prompt(
    *,
    schema_sql: str,
    question: str,
    examples: list[dict[str, Any]] | None = None,
) -> str:
    return (
        "/* Adapted from DAIL-SQL SQLPrompt and QuestionSqlExampleStyle. */\n"
        f"{_format_examples(examples or [])}"
        "/* Given the following database schema: */\n"
        f"{schema_sql.strip()}\n\n"
        f"/* Answer the following: {question.strip()} */\n"
        "SELECT"
    )


def post_process_dail_sql_output(raw_output: str) -> str:
    sql = extract_sql(raw_output)
    if not sql:
        return ""
    stripped = sql.strip()
    if stripped.lower().startswith("select"):
        return stripped
    return "SELECT " + stripped.lstrip()


def _is_allowed_example(row: dict[str, Any]) -> bool:
    source = str(row.get("source") or row.get("split") or "").lower()
    if source in DISALLOWED_EXAMPLE_SOURCES:
        return False
    return bool(row.get("question") and (row.get("sql") or row.get("query")))


def load_allowed_example_pool(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"DAIL-SQL example pool not found: {path}")
    rows = read_jsonl(path) if path.suffix == ".jsonl" else json.loads(path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("examples") or rows.get("data") or []
    examples: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not _is_allowed_example(row):
            continue
        example = dict(row)
        example.setdefault("id", f"example-{index}")
        example["sql"] = str(example.get("sql") or example.get("query") or "").strip()
        examples.append(example)
    return examples


def select_dail_sql_examples(
    examples: list[dict[str, Any]],
    *,
    question: str,
    predicted_sql: str = "",
    num_examples: int,
    embed_texts: EmbeddingCall | None = None,
    example_embeddings: list[list[float]] | None = None,
) -> list[dict[str, Any]]:
    if num_examples <= 0 or not examples:
        return []
    target_skeleton = _sql_skeleton(predicted_sql) if predicted_sql else ""
    embedding_scores: dict[int, float] = {}
    if embed_texts is not None:
        if example_embeddings is not None and len(example_embeddings) == len(examples):
            query_embeddings = embed_texts([question])
            target_embedding = query_embeddings[0] if query_embeddings else []
            embedding_scores = {
                index: _vector_cosine(target_embedding, example_embedding)
                for index, example_embedding in enumerate(example_embeddings)
            }
        else:
            texts = [question] + [str(example.get("question", "")) for example in examples]
            embeddings = embed_texts(texts)
            if len(embeddings) == len(texts):
                target_embedding = embeddings[0]
                embedding_scores = {
                    index: _vector_cosine(target_embedding, example_embedding)
                    for index, example_embedding in enumerate(embeddings[1:])
                }
    scored: list[tuple[float, float, int, dict[str, Any]]] = []
    for index, example in enumerate(examples):
        question_score = embedding_scores.get(index)
        if question_score is None:
            question_score = _counter_cosine(question, str(example.get("question", "")))
        if target_skeleton:
            example_sql = str(example.get("predicted_sql") or example.get("sql") or "")
            skeleton_score = _jaccard(target_skeleton, _sql_skeleton(example_sql))
        else:
            skeleton_score = 0.0
        scored.append((skeleton_score, question_score, -index, example))
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
    return [example for _, _, _, example in scored[:num_examples]]


def generate_dail_sql(
    *,
    schema_sql: str,
    question: str,
    call_model: ModelCall,
    example_pool: list[dict[str, Any]] | None = None,
    num_examples: int = 0,
    predicted_sql_for_selection: str = "",
    embed_texts: EmbeddingCall | None = None,
    example_embeddings: list[list[float]] | None = None,
) -> dict[str, Any]:
    examples = select_dail_sql_examples(
        example_pool or [],
        question=question,
        predicted_sql=predicted_sql_for_selection,
        num_examples=num_examples,
        embed_texts=embed_texts,
        example_embeddings=example_embeddings,
    )
    prompt = format_dail_sql_prompt(
        schema_sql=schema_sql,
        question=question,
        examples=examples,
    )
    model_result = _as_dict(call_model(prompt))
    raw_output = model_result.get("content", "")
    return {
        "raw_output": raw_output,
        "pred_sql": post_process_dail_sql_output(raw_output),
        "latency_seconds": model_result.get("latency_seconds"),
        "usage": model_result.get("usage") or {},
        "retrieved_examples": examples,
        "retrieved_schema_chunks": [],
        "retrieval": {
            "method": "dail_sql_public_adapter",
            "public_source": PUBLIC_SOURCE,
            "num_examples_requested": num_examples,
            "num_examples_selected": len(examples),
        },
        "tool_calls": [],
    }
