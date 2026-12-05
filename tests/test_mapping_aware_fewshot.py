from baselines.text2sparql.mapping_aware.mapping_parse import TripleMap
from baselines.text2sparql.mapping_aware.mapping_fewshot import (
    exemplar_text,
    retrieve_top_k,
)


def _tm(mid, cls):
    return TripleMap(
        mapping_id=mid, subject_template=f"<x/{cls}/id={{id}}>", classes=(cls,),
        data_props=(("name", "name", "string"),), object_props=(),
        source_sql=f'SELECT * FROM "{cls}"', raw_target="", has_value_processing=False,
    )


def test_exemplar_text_includes_class_and_predicate():
    txt = exemplar_text(_tm("m1", "City"), default_ns="http://example.org/d#")
    assert "City" in txt and "name" in txt


def test_retrieve_top_k_by_cosine():
    maps = [_tm("m1", "City"), _tm("m2", "Film"), _tm("m3", "Actor")]
    embeddings = [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]
    query = [1.0, 0.0]
    top = retrieve_top_k(maps, embeddings, query, k=2)
    assert [tm.mapping_id for tm in top] == ["m1", "m3"]
