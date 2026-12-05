from baselines.text2sparql.mapping_aware.mapping_parse import TripleMap
from baselines.text2sparql.mapping_aware.mapping_select import select_representative


def _tm(mid, cls, vp, sql="SELECT 1"):
    return TripleMap(
        mapping_id=mid, subject_template=f"<x/{mid}>", classes=(cls,) if cls else (),
        data_props=(("p", "c", "string"),), object_props=(), source_sql=sql,
        raw_target="", has_value_processing=vp,
    )


def test_value_processing_first_then_per_class_with_budget():
    maps = [
        _tm("m1", "A", False),
        _tm("m2", "A", True),
        _tm("m3", "B", False),
        _tm("m4", "C", True),
    ]
    selected, stats = select_representative(maps, max_chars=10_000)
    ids = [tm.mapping_id for tm in selected]
    assert ids[0] in {"m2", "m4"} and ids[1] in {"m2", "m4"}
    assert {"A", "B", "C"}.issubset({c for tm in selected for c in tm.classes})
    assert stats["selected"] == len(selected)
    assert stats["total"] == 4
    assert stats["dropped"] == 4 - len(selected)


def test_budget_truncates_and_logs_drop():
    maps = [_tm(f"m{i}", "A", True, sql="SELECT " + "x" * 500) for i in range(10)]
    selected, stats = select_representative(maps, max_chars=600)
    assert stats["dropped"] > 0
    assert stats["selected"] < 10
