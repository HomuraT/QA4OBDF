from baselines.text2sparql.mapping_aware.mapping_parse import parse_obda_text
from baselines.text2sparql.mapping_aware.mapping_render import render_triple_map

OBDA = """[MappingDeclaration] @collection [[
mappingId\tmap-city
target\t\t<http://example.org/d/city/city_id={city_id}> a <http://example.org/d#City> ; rdfs:label {city}^^xsd:string ; <http://example.org/d#cityId> {city_id}^^xsd:integer .
source\t\tSELECT * FROM "city"
]]
"""


def test_render_is_readable_obda():
    model = parse_obda_text(OBDA)
    tm = model.triple_maps[0]
    out = render_triple_map(tm, default_ns=model.default_ns)
    lines = out.splitlines()
    assert lines[0] == "mappingId  map-city"
    assert lines[1].startswith("target")
    assert "a :City ;" in out
    assert "rdfs:label {city}^^xsd:string ;" in out
    assert ":cityId {city_id}^^xsd:integer ." in out
    assert out.rstrip().endswith('source     SELECT * FROM "city"')
    assert ":City" in out and "http://example.org/d#City" not in out
