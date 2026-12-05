from baselines.text2sparql.mapping_aware.mapping_parse import parse_obda_text

OBDA = """[PrefixDeclaration]
rdfs:\thttp://www.w3.org/2000/01/rdf-schema#
xsd:\thttp://www.w3.org/2001/XMLSchema#

[MappingDeclaration] @collection [[
mappingId\tmap-city
target\t\t<http://example.org/d/city/city_id={city_id}> a <http://example.org/d#City> ; rdfs:label {city}^^xsd:string ; <http://example.org/d#cityId> {city_id}^^xsd:integer .
source\t\tSELECT * FROM "city"

mappingId\tmap-fa-film
target\t\t<http://example.org/d/film_actor/actor_id={fa_actor_id};film_id={fa_film_id}> <http://example.org/d#hasFilm> <http://example.org/d/film/film_id={film_film_id}> .
source\t\tSELECT "film_actor"."actor_id" AS "fa_actor_id", "film_actor"."film_id" AS "fa_film_id", "film"."film_id" AS "film_film_id" FROM "film_actor", "film" WHERE "film_actor"."film_id" = "film"."film_id"

mappingId\tmap-subject
target\t\t<http://example.org/d/subject/key={subject_key}> a <http://example.org/d#SubjectArea> ; <http://example.org/d#subjectName> {subject_name}^^xsd:string .
source\t\tSELECT CASE WHEN LOWER(DEPT_NAME) LIKE '%comp%' THEN 'computer_science' ELSE LOWER(DEPT_NAME) END AS subject_key, DEPT_NAME AS subject_name FROM "DEPARTMENT"
]]
"""


def test_parse_extracts_classes_props_datatypes_and_value_processing():
    model = parse_obda_text(OBDA)
    assert model.default_ns == "http://example.org/d#"
    by_id = {tm.mapping_id: tm for tm in model.triple_maps}
    assert set(by_id) == {"map-city", "map-fa-film", "map-subject"}

    city = by_id["map-city"]
    assert city.classes == ("City",)
    assert city.subject_template == "<http://example.org/d/city/city_id={city_id}>"
    assert ("rdfs:label", "city", "string") in city.data_props
    assert ("cityId", "city_id", "integer") in city.data_props
    assert city.object_props == ()
    assert city.has_value_processing is False

    fa = by_id["map-fa-film"]
    assert fa.classes == ()
    assert fa.data_props == ()
    assert fa.object_props == (
        ("hasFilm", "<http://example.org/d/film/film_id={film_film_id}>"),
    )
    assert "actor_id={fa_actor_id};film_id={fa_film_id}" in fa.subject_template

    subj = by_id["map-subject"]
    assert subj.has_value_processing is True

    assert "City" in model.mapped_classes
    assert ("subjectName", "string") in model.mapped_data_props
    assert "hasFilm" in model.mapped_object_props
