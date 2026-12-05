"""Lightweight DFSL-style prompt, retrieval, and extraction helpers."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence


OPEN_TAG = "<SPARQL>"
CLOSE_TAG = "</SPARQL>"


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def select_top_k_examples(
    examples: list[dict[str, Any]],
    *,
    example_embeddings: list[list[float]],
    query_embedding: list[float],
    k: int,
) -> list[dict[str, Any]]:
    scored = [
        (_cosine(embedding, query_embedding), index, example)
        for index, (example, embedding) in enumerate(zip(examples, example_embeddings, strict=True))
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [example for _, _, example in scored[:k]]


def build_dfsl_prompt(
    *,
    question: str,
    schema_text: str,
    examples: list[dict[str, Any]],
) -> str:
    parts = [
        "Translate the English question into SPARQL for this virtual RDF graph.",
        "Use only the ontology schema below and the example question/query pairs.",
        "Every returned query must copy the prefix declarations from the schema at the start.",
        "Use ':' only for local ontology classes and properties shown in the schema.",
        "Do not use any undeclared prefix, invented prefix, bare property name, or Markdown fence.",
        "Labels in this graph have no language tag; do not add LANG filters.",
        "Return only one executable SPARQL query; no explanation outside the tags.",
        f"Return the query between {OPEN_TAG} and {CLOSE_TAG} tags.",
        "",
        "Ontology schema:",
        schema_text,
        "",
        "Examples:",
    ]
    for example in examples:
        parts.extend(
            [
                f"Question: {example['question']}",
                OPEN_TAG,
                example["sparql"].strip(),
                CLOSE_TAG,
                "",
            ]
        )
    parts.extend(["Target question:", question, OPEN_TAG])
    return "\n".join(parts)


def extract_sparql(raw_output: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL | re.IGNORECASE)
    tagged = re.search(
        re.escape(OPEN_TAG) + r"(.*?)" + re.escape(CLOSE_TAG),
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if tagged:
        return tagged.group(1).strip()
    fenced = re.search(r"```(?:sparql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    if re.search(r"<think\b", text, flags=re.IGNORECASE):
        query_start = re.search(
            r"(?im)^\s*(?:PREFIX|SELECT|ASK|CONSTRUCT|DESCRIBE)\b",
            text,
        )
        return text[query_start.start() :].strip() if query_start else ""
    return text.strip()
