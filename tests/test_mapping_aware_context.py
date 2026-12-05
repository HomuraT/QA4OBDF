from baselines.text2sparql.mapping_aware.mapping_parse import parse_obda_text
from baselines.text2sparql.mapping_aware.context_levels import ARMS, build_context

OBDA = """[MappingDeclaration] @collection [[
mappingId\tmap-city
target\t\t<http://example.org/d/city/city_id={city_id}> a <http://example.org/d#City> ; <http://example.org/d#cityId> {city_id}^^xsd:integer .
source\t\tSELECT * FROM "city"

mappingId\tmap-dept
target\t\t<http://example.org/d/subject/key={subject_key}> a <http://example.org/d#SubjectArea> ; <http://example.org/d#subjectName> {subject_name}^^xsd:string .
source\t\tSELECT CASE WHEN LOWER(x) LIKE '%c%' THEN 'cs' END AS subject_key, x AS subject_name FROM "DEPARTMENT"
]]
"""
SCHEMA = "Prefix declarations:\nPREFIX : <http://example.org/d#>\nClasses:\n  City \"City\"\n  SubjectArea \"SubjectArea\""


def _ctx(arm, model, representative, retrieved=None):
    block, _stats = build_context(
        arm=arm, schema_text=SCHEMA, mapping_model=model,
        representative=representative, retrieved=retrieved,
    )
    return block


def test_arms_are_cumulative():
    model = parse_obda_text(OBDA)
    from baselines.text2sparql.mapping_aware.mapping_select import select_representative
    rep, _ = select_representative(list(model.triple_maps), default_ns=model.default_ns)

    m0 = _ctx("M0", model, rep)
    m1 = _ctx("M1", model, rep)
    m2 = _ctx("M2", model, rep)
    m3 = _ctx("M3", model, rep)
    m4 = _ctx("M4", model, rep)

    assert m0 == SCHEMA
    assert "Data-backed terms" in m1 and m1.startswith(SCHEMA)
    assert "cityId" in m1 and "integer" in m1
    assert "Entity IRI templates" in m2 and "Data-backed terms" in m2
    assert "city/city_id={city_id}" in m2
    assert "Mapping assertions" in m3 and "mappingId" in m3
    assert "CASE WHEN" in m3
    assert m4.count("mappingId") >= m3.count("mappingId")


def test_b_arm_uses_retrieved_assertions():
    model = parse_obda_text(OBDA)
    retrieved = [model.triple_maps[0]]
    b = _ctx("B", model, representative=[], retrieved=retrieved)
    assert "Mapping assertions" in b
    assert b.count("mappingId") == 1
    assert set(ARMS) == {"M0", "M1", "M2", "M3", "M4", "B", "M3B"}


def test_m3b_unions_and_dedups_representative_and_retrieved():
    model = parse_obda_text(OBDA)
    rep = [model.triple_maps[0]]
    retrieved = [model.triple_maps[1]]
    block, _stats = build_context(
        arm="M3B", schema_text=SCHEMA, mapping_model=model,
        representative=rep, retrieved=retrieved,
    )
    assert block.count("mappingId") == 2  # union of two distinct maps
    block_dup, _ = build_context(
        arm="M3B", schema_text=SCHEMA, mapping_model=model,
        representative=rep, retrieved=rep,
    )
    assert block_dup.count("mappingId") == 1  # dedup when retrieved == representative


def test_friendly_arm_names_alias_to_internal_codes():
    model = parse_obda_text(OBDA)
    from baselines.text2sparql.mapping_aware.mapping_select import select_representative
    rep, _ = select_representative(list(model.triple_maps), default_ns=model.default_ns)

    def block(arm, retrieved=None):
        return build_context(arm=arm, schema_text=SCHEMA, mapping_model=model,
                             representative=rep, retrieved=retrieved)[0]

    assert block("ontology") == block("M0")
    assert block("mapping_all") == block("M4")
    retr = [model.triple_maps[0]]
    assert block("mapping_rag", retr) == block("B", retr)
    _, stats = build_context(arm="mapping_all", schema_text=SCHEMA, mapping_model=model, representative=rep)
    assert stats["arm"] == "mapping_all"
