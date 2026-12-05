from __future__ import annotations

from baselines.text2sparql.mapping_aware.mapping_parse import TripleMap

_INDENT = " " * 11  # aligns under the subject (labels are padded to 11 columns)


def _entity_base(default_ns: str) -> str:
    return default_ns.rstrip("#") + "/" if default_ns else ""


def _short_iri(iri_token: str, default_ns: str) -> str:
    """`<...#City>` -> `:City`; `<http://ex/d/city/..>` -> `<…/city/..>`."""
    if not (iri_token.startswith("<") and iri_token.endswith(">")):
        return iri_token
    inner = iri_token[1:-1]
    if default_ns and inner.startswith(default_ns):
        return ":" + inner[len(default_ns):]
    base = _entity_base(default_ns)
    if base and inner.startswith(base):
        return "<…/" + inner[len(base):] + ">"
    return iri_token


def _pred(pred_local: str) -> str:
    return pred_local if ":" in pred_local else ":" + pred_local


def render_triple_map(tm: TripleMap, *, default_ns: str = "") -> str:
    po: list[str] = []
    if tm.classes:
        po.append("a " + ", ".join(":" + c for c in tm.classes))
    for pred, col, dt in tm.data_props:
        po.append(f"{_pred(pred)} {{{col}}}^^xsd:{dt}")
    for pred, obj in tm.object_props:
        po.append(f"{_pred(pred)} {_short_iri(obj, default_ns)}")

    subj = _short_iri(tm.subject_template, default_ns)
    lines = [f"mappingId  {tm.mapping_id}"]
    if not po:
        lines.append(f"target     {subj} .")
    else:
        sep0 = " ;" if len(po) > 1 else " ."
        lines.append(f"target     {subj} {po[0]}{sep0}")
        for i, part in enumerate(po[1:], start=1):
            term = " ;" if i < len(po) - 1 else " ."
            lines.append(f"{_INDENT}{part}{term}")
    lines.append(f"source     {tm.source_sql.strip()}")
    return "\n".join(lines)
