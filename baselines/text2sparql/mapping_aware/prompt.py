from __future__ import annotations

import json
import os

from baselines.text2sparql.dfsl_adapter import OPEN_TAG, CLOSE_TAG


def _fewshot_block() -> list[str]:
    """Optional generic few-shot format examples, enabled via MAPPING_FEWSHOT_FILE env.

    No-op by default (env unset) so production behaviour is unchanged. Examples are
    generic format/pattern demos (a fake demo namespace), not tied to any eval VKG.
    """
    path = os.environ.get("MAPPING_FEWSHOT_FILE")
    if not path:
        return []
    lines: list[str] = [
        "Example question/query pairs below are FORMAT references only "
        "(a different demo graph). Use the schema and mapping above for the real query.",
    ]
    with open(path) as f:
        for row in f:
            row = row.strip()
            if not row:
                continue
            ex = json.loads(row)
            lines.extend([
                f"Question: {ex['question']}",
                OPEN_TAG,
                str(ex["sparql"]).strip(),
                CLOSE_TAG,
                "",
            ])
    return lines


def build_prompt(*, question: str, context_block: str) -> str:
    parts = [
        "Translate the English question into SPARQL for this Virtual Knowledge Graph (VKG).",
        "Ground your query in the ontology schema and the VKG mapping context below.",
        "The mapping context (when present) shows entity IRI templates, which classes and",
        "properties are actually populated, and how literal values are stored (e.g. lowercased",
        "slugs produced by CASE/LOWER/REGEXP). Match those stored value formats exactly.",
        "Every returned query must copy the prefix declarations from the schema at the start.",
        "Use ':' only for local ontology classes and properties shown in the schema.",
        "Do not use any undeclared prefix, invented prefix, bare property name, or Markdown fence.",
        "Labels in this graph have no language tag; do not add LANG filters.",
        "Return only one executable SPARQL query; no explanation outside the tags.",
        f"Return the query between {OPEN_TAG} and {CLOSE_TAG} tags.",
        "",
        "Context:",
        context_block,
        "",
        *_fewshot_block(),
        "Target question:",
        question,
        OPEN_TAG,
    ]
    return "\n".join(parts)
