from pathlib import Path

import duckdb

from src.ontop.obda_compat import rewrite_obda_for_ontop_duckdb


def test_rewrite_obda_quotes_duckdb_table_references_with_actual_case(tmp_path: Path) -> None:
    db_path = tmp_path / "sample.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE SCHEMA bird_authors")
        con.execute('CREATE TABLE bird_authors."Paper" (Id INTEGER, Title VARCHAR)')
        con.execute('CREATE TABLE bird_authors."PaperAuthor" (PaperId INTEGER, AuthorId INTEGER)')
    finally:
        con.close()
    obda = (
        "[MappingDeclaration] @collection [[\n"
        "mappingId\tm1\n"
        "target\t\t<http://example.org/paper/{Id}> a <http://example.org/Paper> .\n"
        "source\t\tSELECT p.Id FROM bird_authors.Paper AS p "
        "JOIN bird_authors.PaperAuthor AS pa ON pa.PaperId = p.Id\n"
        "]]\n"
    )

    rewritten = rewrite_obda_for_ontop_duckdb(obda, db_path=db_path)

    assert 'FROM "bird_authors"."Paper" AS p' in rewritten
    assert 'JOIN "bird_authors"."PaperAuthor" AS pa' in rewritten
    assert "bird_authors.Paper " not in rewritten


def test_rewrite_obda_repairs_known_academic_incomplete_targets() -> None:
    obda = (
        "[MappingDeclaration] @collection [[\n"
        "mappingId\tfusion-work-bird_authors-record-for-canonical\n"
        "target\t\t<http://example.org/academic_paper_fusion#recordFor> "
        "<http://example.org/academic_paper_fusion/paper/{paper_key}> .\n"
        "source\t\tSELECT 'bird' AS record_source, '1' AS source_paper_id, 'k' AS paper_key\n"
        "]]\n"
    )

    rewritten = rewrite_obda_for_ontop_duckdb(obda, db_path=None)

    assert (
        "target\t\t<http://example.org/academic_paper_fusion/paper-record/{record_source}/{source_paper_id}> "
        "<http://example.org/academic_paper_fusion#recordFor> "
        "<http://example.org/academic_paper_fusion/paper/{paper_key}> ."
    ) in rewritten


def test_rewrite_obda_collapses_multiline_source_without_changing_sql_tokens() -> None:
    obda = (
        "[MappingDeclaration] @collection [[\n"
        "mappingId\tm1\n"
        "target\t\t<http://example.org/race/{raceId}> a <http://example.org/Race> .\n"
        "source\t\tSELECT raceId,\n"
        "       name\n"
        "       FROM races\n"
        "       WHERE raceId > 0\n"
        "]]\n"
    )

    rewritten = rewrite_obda_for_ontop_duckdb(obda, db_path=None)

    assert "source\t\tSELECT raceId, name FROM races WHERE raceId > 0\n" in rewritten
    assert "Unknown parameter name" not in rewritten
