from __future__ import annotations

from baselines.text2sparql.mapping_aware.mapping_parse import TripleMap
from baselines.text2sparql.mapping_aware.mapping_render import render_triple_map


def select_representative(
    triple_maps: list[TripleMap],
    *,
    max_chars: int = 6000,
    default_ns: str = "",
) -> tuple[list[TripleMap], dict]:
    """Pick value-processing assertions first, then ensure one example per class,
    under a character budget. Returns (selected, coverage_stats)."""
    value_proc = [tm for tm in triple_maps if tm.has_value_processing]
    others = [tm for tm in triple_maps if not tm.has_value_processing]

    ordered: list[TripleMap] = list(value_proc)
    covered = {c for tm in ordered for c in tm.classes}
    for tm in others:
        new_classes = [c for c in tm.classes if c not in covered]
        if new_classes:
            ordered.append(tm)
            covered.update(tm.classes)

    selected: list[TripleMap] = []
    used = 0
    for tm in ordered:
        cost = len(render_triple_map(tm, default_ns=default_ns)) + 2
        if selected and used + cost > max_chars:
            continue
        selected.append(tm)
        used += cost

    stats = {
        "total": len(triple_maps),
        "selected": len(selected),
        "dropped": len(triple_maps) - len(selected),
        "value_processing": len(value_proc),
        "chars": used,
    }
    return selected, stats
