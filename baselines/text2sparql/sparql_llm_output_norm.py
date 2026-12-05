"""Normalize local-LLM output so upstream's ```sparql extractor/validator can read it.

Upstream sparql-llm extracts/validates SPARQL by matching a ```sparql ... ``` markdown
code block whose first line is a `#+ endpoint: <url>` comment. Large hosted models reliably
emit that shape; a local Qwen3-8B does not always — it may print the bare query (with or
without the endpoint comment) right after its </think> block, unfenced. This module re-wraps
such bare output in a sparql code block so the UNCHANGED upstream functions still apply. It
only reformats text; it never rewrites the query body.

Kept dependency-free (only `re`) so it is unit-testable in the main venv, while the batch
driver that consumes it runs in the isolated sparql-llm venv.
"""
from __future__ import annotations

import re

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_QUERY_START_RE = re.compile(
    r"(#\+\s*endpoint:|PREFIX\s|SELECT\b|ASK\b|CONSTRUCT\b|DESCRIBE\b)", re.IGNORECASE
)
# A real SPARQL query's final blank-line-separated segment always contains one of these
# (the WHERE close brace or a solution modifier); a trailing segment with none is prose.
_QUERY_TAIL_TOKENS = ("}", "LIMIT", "OFFSET", "ORDER", "GROUP", "HAVING", "VALUES")


def ensure_sparql_fence(raw: str) -> str:
    """Return `raw` unchanged if it already has a ```sparql block; otherwise wrap the bare
    query in one.

    If no fenced block is present, strip the <think> reasoning, find where the query begins
    (its `#+ endpoint:` header or a leading SPARQL keyword), and wrap from there to the end in
    a sparql code block. If no query-like start is found, return `raw` unchanged.
    """
    if "```sparql" in raw:
        return raw
    body = _THINK_RE.sub("", raw).strip()
    match = _QUERY_START_RE.search(body)
    if not match:
        return raw
    query = body[match.start():].strip()
    # If the model appended an explanation after the query (blank-line separated), drop a
    # trailing segment that carries no SPARQL structure so prose isn't wrapped into the query.
    # A real query's final segment always contains a closing brace or a solution modifier, so
    # this only strips genuine trailing prose. Loop to handle multiple appended paragraphs.
    while "\n\n" in query:
        head, _, tail = query.rpartition("\n\n")
        if not head.strip() or any(tok in tail.upper() for tok in _QUERY_TAIL_TOKENS):
            break
        query = head.strip()
    return f"```sparql\n{query}\n```"
