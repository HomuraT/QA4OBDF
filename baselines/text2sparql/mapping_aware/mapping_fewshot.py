from __future__ import annotations

from baselines.text2sparql.dfsl_adapter import _cosine
from baselines.text2sparql.mapping_aware.mapping_parse import TripleMap
from baselines.text2sparql.mapping_aware.mapping_render import render_triple_map


def exemplar_text(tm: TripleMap, *, default_ns: str = "") -> str:
    """Compact text used to embed/retrieve a triple-map (the readable render)."""
    return render_triple_map(tm, default_ns=default_ns)


def retrieve_top_k(
    triple_maps: list[TripleMap],
    embeddings: list[list[float]],
    query_embedding: list[float],
    *,
    k: int,
) -> list[TripleMap]:
    scored = [
        (_cosine(emb, query_embedding), idx, tm)
        for idx, (tm, emb) in enumerate(zip(triple_maps, embeddings, strict=True))
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [tm for _s, _i, tm in scored[:k]]
