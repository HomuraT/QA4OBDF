import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from baselines.text2sparql.dfsl_adapter import (
    build_dfsl_prompt,
    extract_sparql,
    select_top_k_examples,
)
from baselines.text2sparql.external_example_pools import (
    load_ck25_examples,
    load_sciqa_examples,
    write_example_pool,
)
from baselines.text2sparql.materialized_backend import (
    MaterializedSparqlBackend,
    execute_materialized_sparql,
)
from baselines.text2sparql.ontology_schema import extract_schema_text
from baselines.text2sparql.protocol import Text2SparqlResult
from baselines.text2sparql.runner import (
    load_allowed_example_pool,
    load_eval_rows,
    run_text2sparql_baseline,
)


def _write_test_ontology_metadata(
    ttl: Path,
    *,
    dataset: str = "archer",
    vkg_id: str = "v1",
    ontology_path: str = "archer/v1/vkg.ttl",
    default_prefix: str = "http://example.org/v1#",
) -> None:
    (ttl.parent / "ontology_metadata.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "vkg_id": vkg_id,
                "ontology_path": ontology_path,
                "ontology_iri": default_prefix.rstrip("#"),
                "default_prefix": default_prefix,
                "prefixes": {
                    "": default_prefix,
                    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                    "xsd": "http://www.w3.org/2001/XMLSchema#",
                    "owl": "http://www.w3.org/2002/07/owl#",
                },
                "source": {
                    "generated_from": "vkg.ttl",
                    "inferred_default_prefix": False,
                    "inference_rule": "declared_default_prefix",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_eval_rows_can_filter_source_split_without_default_example_pool(tmp_path: Path) -> None:
    rows = [
        {
            "id": "train_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "question": "train question",
            "sparql": "SELECT ?x WHERE { ?x ?p ?o }",
            "metadata": {"split": "train"},
        },
        {
            "id": "dev_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "question": "dev question",
            "sparql": "ASK { ?s ?p ?o }",
            "metadata": {"split": "dev"},
        },
        {
            "id": "unsplit_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "question": "unsplit question",
            "sparql": "SELECT ?z WHERE { ?z ?p ?o }",
            "metadata": {},
        },
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    eval_rows = load_eval_rows(samples_path, eval_split="dev")
    example_pool = load_allowed_example_pool(None)

    assert [row["id"] for row in eval_rows] == ["dev_1"]
    assert example_pool == []


def test_write_ck25_external_example_pool_normalizes_question_yaml(tmp_path: Path) -> None:
    source_path = tmp_path / "questions.yml"
    source_path.write_text(
        """---
dataset:
  id: https://text2sparql.aksw.org/2025/corporate/
  prefix: ck25
questions:
  - id: 1
    question:
      en: In which department is Ms. Brant?
    features:
      - SELECT
    classes:
      - :Department
      - :Employee
    properties:
      - :memberOf
    query:
      sparql: |
        PREFIX pv: <http://ld.company.org/prod-vocab/>
        SELECT DISTINCT ?result
        WHERE {
          ?person pv:memberOf ?result .
        }
  - id: 2
    question:
      en: Who is our Sensor expert?
    query:
      sparql: |
        SELECT DISTINCT ?result
        WHERE {
          ?result <http://example.org/areaOfExpertise> ?category .
        }
  - id: 3
    question:
      en: Which suppliers are in the United States?
    query:
      sparql: |
        SELECT DISTINCT ?supplier
        WHERE {
          ?supplier <http://example.org/country> <http://dbpedia.org/resource/United_States> .
        }
""",
        encoding="utf-8",
    )
    output_path = tmp_path / "ck25_examples.jsonl"
    manifest_path = tmp_path / "ck25_examples.manifest.json"

    examples = load_ck25_examples(source_path)
    all_examples = load_ck25_examples(source_path, exclude_encyclopedia_markers=False)
    manifest = write_example_pool(
        examples,
        output_path=output_path,
        manifest_path=manifest_path,
        source_name="ck25",
        source_path=source_path,
        source_url="https://github.com/eccenca/ck25-dataset",
        license_name="CC-BY-4.0",
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line
    ]

    assert [row["id"] for row in all_examples] == ["ck25:1-en", "ck25:2-en", "ck25:3-en"]
    assert [row["id"] for row in rows] == ["ck25:1-en", "ck25:2-en"]
    assert rows[0]["question"] == "In which department is Ms. Brant?"
    assert rows[0]["sparql"].startswith("PREFIX pv:")
    assert rows[0]["metadata"] == {
        "source": "ck25",
        "source_dataset_id": "https://text2sparql.aksw.org/2025/corporate/",
        "source_question_id": "1",
        "source_url": "https://github.com/eccenca/ck25-dataset",
        "license": "CC-BY-4.0",
        "features": ["SELECT"],
        "classes": [":Department", ":Employee"],
        "properties": [":memberOf"],
    }
    assert load_allowed_example_pool(output_path)[1]["sparql"].startswith("SELECT DISTINCT")
    assert manifest["record_count"] == 2
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["source_name"] == "ck25"


def test_write_sciqa_external_example_pool_reads_parquet_and_filters_markers(
    tmp_path: Path,
) -> None:
    parquet_path = tmp_path / "train.parquet"
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE sciqa AS
        SELECT
          'AQ1'::VARCHAR AS id,
          'Factoid'::VARCHAR AS query_type,
          struct_pack(string := 'Which papers use the DDI extraction corpus?') AS question,
          []::VARCHAR[] AS paraphrased_question,
          struct_pack(sparql := 'SELECT ?paper WHERE { ?paper ?p ?o . }') AS query,
          'T02'::VARCHAR AS template_id,
          'Tree'::VARCHAR AS query_shape,
          'WHICH-WHAT'::VARCHAR AS query_class,
          true AS auto_generated,
          3::INTEGER AS number_of_patterns
        UNION ALL
        SELECT
          'AQ2'::VARCHAR AS id,
          'Factoid'::VARCHAR AS query_type,
          struct_pack(string := 'Which DBpedia papers should be excluded?') AS question,
          []::VARCHAR[] AS paraphrased_question,
          struct_pack(sparql := 'SELECT ?x WHERE { ?x ?p <http://dbpedia.org/resource/Test> . }') AS query,
          'T99'::VARCHAR AS template_id,
          'Tree'::VARCHAR AS query_shape,
          'WHICH-WHAT'::VARCHAR AS query_class,
          false AS auto_generated,
          1::INTEGER AS number_of_patterns
        UNION ALL
        SELECT
          'AQ3'::VARCHAR AS id,
          'Factoid'::VARCHAR AS query_type,
          struct_pack(string := 'Which model is best on the DBpedia benchmark dataset?') AS question,
          []::VARCHAR[] AS paraphrased_question,
          struct_pack(sparql := 'SELECT ?model WHERE { ?dataset rdfs:label ?dataset_lbl . FILTER (str(?dataset_lbl) = "DBpedia") }') AS query,
          'T05'::VARCHAR AS template_id,
          'Tree'::VARCHAR AS query_shape,
          'WHICH-WHAT'::VARCHAR AS query_class,
          true AS auto_generated,
          2::INTEGER AS number_of_patterns
        """
    )
    con.execute(f"COPY sciqa TO '{parquet_path}' (FORMAT PARQUET)")
    output_path = tmp_path / "sciqa_examples.jsonl"

    examples = load_sciqa_examples([("train", parquet_path)])
    manifest = write_example_pool(
        examples,
        output_path=output_path,
        manifest_path=None,
        source_name="sciqa",
        source_path=tmp_path,
        source_url="https://huggingface.co/datasets/orkg/SciQA",
        license_name="CC-BY-4.0",
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line
    ]

    assert [row["id"] for row in rows] == ["sciqa:AQ1"]
    assert rows[0]["question"] == "Which papers use the DDI extraction corpus?"
    assert rows[0]["sparql"] == "SELECT ?paper WHERE { ?paper ?p ?o . }"
    assert rows[0]["metadata"] == {
        "source": "sciqa",
        "source_dataset_id": "orkg/SciQA",
        "source_question_id": "AQ1",
        "source_split": "train",
        "source_url": "https://huggingface.co/datasets/orkg/SciQA",
        "license": "CC-BY-4.0",
        "query_type": "Factoid",
        "template_id": "T02",
        "query_shape": "Tree",
        "query_class": "WHICH-WHAT",
        "auto_generated": True,
        "number_of_patterns": 3,
    }
    assert manifest["record_count"] == 1


def test_extract_schema_text_lists_classes_properties_and_prefix(tmp_path: Path) -> None:
    ttl = tmp_path / "vkg.ttl"
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n"
        ":Snapshot a owl:Class ; rdfs:label \"Snapshot\" .\n"
        ":atStation a owl:ObjectProperty ; rdfs:label \"at station\" ;\n"
        "  rdfs:domain :Snapshot ; rdfs:range :Station .\n",
        encoding="utf-8",
    )
    (ttl.parent / "ontology_metadata.json").write_text(
        json.dumps(
            {
                "dataset": "test",
                "vkg_id": "v1",
                "ontology_path": "vkg.ttl",
                "ontology_iri": None,
                "default_prefix": "http://example.org/v1#",
                "prefixes": {
                    "": "http://example.org/v1#",
                    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                    "xsd": "http://www.w3.org/2001/XMLSchema#",
                    "owl": "http://www.w3.org/2002/07/owl#",
                },
                "source": {
                    "generated_from": "vkg.ttl",
                    "inferred_default_prefix": False,
                    "inference_rule": "declared_default_prefix",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    text = extract_schema_text(ttl)

    assert "Prefix declarations:" in text
    assert "PREFIX : <http://example.org/v1#>" in text
    assert "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>" in text
    assert "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>" in text
    assert "http://example.org/v1#" in text
    assert "Station \"Station\"" in text
    assert "atStation \"at station\" [domain Snapshot; range Station]" in text
    assert "LANG(" not in text


def test_extract_schema_text_uses_adjacent_ontology_metadata(tmp_path: Path) -> None:
    ttl = tmp_path / "bird" / "bird_books" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        "<http://example.org/bird_books> a owl:Ontology .\n"
        '<http://example.org/bird_books#Book> a owl:Class ; rdfs:label "Book" .\n'
        "<http://example.org/bird_books#bookId> a owl:DatatypeProperty ;\n"
        '  rdfs:label "book id" ;\n'
        "  rdfs:domain <http://example.org/bird_books#Book> ;\n"
        "  rdfs:range xsd:integer .\n",
        encoding="utf-8",
    )
    (ttl.parent / "ontology_metadata.json").write_text(
        json.dumps(
            {
                "dataset": "bird",
                "vkg_id": "bird_books",
                "ontology_path": "bird/bird_books/vkg.ttl",
                "ontology_iri": "http://example.org/bird_books",
                "default_prefix": "http://example.org/bird_books#",
                "prefixes": {
                    "": "http://example.org/bird_books#",
                    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                    "xsd": "http://www.w3.org/2001/XMLSchema#",
                    "owl": "http://www.w3.org/2002/07/owl#",
                },
                "source": {
                    "generated_from": "vkg.ttl",
                    "inferred_default_prefix": True,
                    "inference_rule": "ontology_iri_plus_hash",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    text = extract_schema_text(ttl)

    assert "PREFIX : <http://example.org/bird_books#>" in text
    assert str(ttl.resolve()) not in text
    assert 'bookId "book id" [domain Book; range integer]' in text


def test_extract_schema_text_requires_metadata_by_default(tmp_path: Path) -> None:
    ttl = tmp_path / "bird" / "bird_books" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://example.org/bird_books> a owl:Ontology .\n"
        "<http://example.org/bird_books#Book> a owl:Class .\n",
        encoding="utf-8",
    )

    try:
        extract_schema_text(ttl)
    except FileNotFoundError as exc:
        assert "ontology_metadata.json" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_select_top_k_examples_uses_cosine_similarity_without_eval_pool() -> None:
    examples = [
        {"id": "a", "question": "first"},
        {"id": "b", "question": "second"},
        {"id": "c", "question": "third"},
    ]
    example_embeddings = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]
    query_embedding = [0.0, 1.0]

    selected = select_top_k_examples(
        examples,
        example_embeddings=example_embeddings,
        query_embedding=query_embedding,
        k=2,
    )

    assert [row["id"] for row in selected] == ["b", "c"]


def test_build_dfsl_prompt_includes_schema_and_examples_not_target_gold() -> None:
    examples = [
        {
            "question": "How many stations are there?",
            "sparql": "SELECT (COUNT(?s) AS ?count) WHERE { ?s a :Station . }",
        }
    ]

    prompt = build_dfsl_prompt(
        question="Which station has the most docks?",
        schema_text=(
            "Prefix declarations:\n"
            "PREFIX : <http://example.org/v1#>\n"
            "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
            "\n"
            "Classes:\n"
            "  Station \"Station\""
        ),
        examples=examples,
    )

    assert "Classes:" in prompt
    assert "How many stations are there?" in prompt
    assert "SELECT (COUNT(?s) AS ?count)" in prompt
    assert "Which station has the most docks?" in prompt
    assert "copy the prefix declarations" in prompt.lower()
    assert "do not use any undeclared prefix" in prompt.lower()
    assert "PREFIX : <http://example.org/v1#>" in prompt
    assert "target gold" not in prompt.lower()
    assert prompt.rstrip().endswith("<SPARQL>")


def test_extract_sparql_prefers_tagged_query_and_strips_thinking() -> None:
    raw = (
        "<think>I should inspect the schema</think>\n"
        "Here is the answer:\n"
        "<SPARQL>\n"
        "PREFIX : <http://example.org/v1#>\n"
        "SELECT ?s WHERE { ?s a :Station . }\n"
        "</SPARQL>"
    )

    assert extract_sparql(raw) == (
        "PREFIX : <http://example.org/v1#>\n"
        "SELECT ?s WHERE { ?s a :Station . }"
    )


def test_extract_sparql_handles_unclosed_thinking_without_executing_trace() -> None:
    raw_with_query = (
        "<think>reasoning that never closes\n"
        "PREFIX : <http://example.org/v1#>\n"
        "SELECT ?s WHERE { ?s a :Station . }"
    )
    raw_without_query = "<think>reasoning that never closes and no final query"

    assert extract_sparql(raw_with_query) == (
        "PREFIX : <http://example.org/v1#>\n"
        "SELECT ?s WHERE { ?s a :Station . }"
    )
    assert extract_sparql(raw_without_query) == ""


def test_materialized_sparql_backend_executes_select_and_ask(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.ttl"
    graph_path.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station1 a :Station ; rdfs:label \"Central\" .\n",
        encoding="utf-8",
    )

    backend = MaterializedSparqlBackend()

    select_result = execute_materialized_sparql(
        "PREFIX : <http://example.org/v1#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?label WHERE { ?s a :Station ; rdfs:label ?label . }",
        graph_path=graph_path,
        backend=backend,
    )
    ask_result = execute_materialized_sparql(
        "PREFIX : <http://example.org/v1#>\nASK { ?s a :Station . }",
        graph_path=graph_path,
        backend=backend,
    )

    assert select_result["status"] == "ok"
    assert select_result["rows"] == [{"label": "Central"}]
    assert ask_result["status"] == "ok"
    assert ask_result["rows"] == [{"ASK": "true"}]


def test_materialized_sparql_backend_serializes_rdflib_queries_under_concurrency(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.ttl"
    graph_path.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station1 a :Station ; rdfs:label \"Central\" .\n",
        encoding="utf-8",
    )
    query = (
        "PREFIX : <http://example.org/v1#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?label WHERE { ?s a :Station ; rdfs:label ?label . }"
    )
    backend = MaterializedSparqlBackend(engine="rdflib")

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _index: execute_materialized_sparql(
                    query,
                    graph_path=graph_path,
                    backend=backend,
                ),
                range(20),
            )
        )

    assert all(result["status"] == "ok" for result in results)
    assert all(result["rows"] == [{"label": "Central"}] for result in results)


def test_materialized_sparql_backend_executes_select_and_ask_with_oxigraph(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.ttl"
    graph_path.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station1 a :Station ; rdfs:label \"Central\" .\n",
        encoding="utf-8",
    )

    backend = MaterializedSparqlBackend(engine="oxigraph")

    select_result = execute_materialized_sparql(
        "PREFIX : <http://example.org/v1#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?label WHERE { ?s a :Station ; rdfs:label ?label . }",
        graph_path=graph_path,
        backend=backend,
    )
    ask_result = execute_materialized_sparql(
        "PREFIX : <http://example.org/v1#>\nASK { ?s a :Station . }",
        graph_path=graph_path,
        backend=backend,
    )

    assert select_result["status"] == "ok"
    assert select_result["rows"] == [{"label": "Central"}]
    assert ask_result["status"] == "ok"
    assert ask_result["rows"] == [{"ASK": "true"}]


def test_materialized_sparql_backend_respects_max_rows_with_oxigraph(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.nt"
    graph_path.write_text(
        "\n".join(
            f'<http://example.org/s{index}> <http://example.org/p> "{index}" .'
            for index in range(5)
        )
        + "\n",
        encoding="utf-8",
    )
    backend = MaterializedSparqlBackend(engine="oxigraph")

    result = execute_materialized_sparql(
        "SELECT ?s ?value WHERE { ?s <http://example.org/p> ?value . } ORDER BY ?value",
        graph_path=graph_path,
        backend=backend,
        max_rows=2,
    )

    assert result["status"] == "ok"
    assert len(result["rows"]) == 2
    assert result["row_count"] == 2
    assert result["result_truncated"] is True


def test_materialized_sparql_backend_runs_oxigraph_queries_under_concurrency(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.ttl"
    graph_path.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station1 a :Station ; rdfs:label \"Central\" .\n",
        encoding="utf-8",
    )
    query = (
        "PREFIX : <http://example.org/v1#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?label WHERE { ?s a :Station ; rdfs:label ?label . }"
    )
    backend = MaterializedSparqlBackend(engine="oxigraph")

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _index: execute_materialized_sparql(
                    query,
                    graph_path=graph_path,
                    backend=backend,
                ),
                range(20),
            )
        )

    assert all(result["status"] == "ok" for result in results)
    assert all(result["rows"] == [{"label": "Central"}] for result in results)


def test_oxigraph_graphdb_compat_supports_days_between(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.nt"
    graph_path.write_text("", encoding="utf-8")
    backend = MaterializedSparqlBackend(
        engine="oxigraph",
        custom_function_profile="graphdb_compat",
    )

    result = execute_materialized_sparql(
        """
        PREFIX ofn: <http://www.ontotext.com/sparql/functions/>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        SELECT (ofn:daysBetween("2020-01-01"^^xsd:date, "2020-01-04"^^xsd:date) AS ?days)
        WHERE {}
        """,
        graph_path=graph_path,
        backend=backend,
    )

    assert result["status"] == "ok"
    assert result["rows"] == [{"days": "3"}]


def test_oxigraph_graphdb_compat_adds_missing_xsd_prefix(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.nt"
    graph_path.write_text(
        '<http://example.org/s> <http://example.org/id> "7" .\n',
        encoding="utf-8",
    )
    backend = MaterializedSparqlBackend(
        engine="oxigraph",
        custom_function_profile="graphdb_compat",
    )

    result = execute_materialized_sparql(
        """
        SELECT ?id WHERE {
          ?s <http://example.org/id> ?id .
        }
        ORDER BY xsd:integer(?id)
        """,
        graph_path=graph_path,
        backend=backend,
    )

    assert result["status"] == "ok"
    assert result["rows"] == [{"id": "7"}]


def test_oxigraph_graphdb_compat_rewrites_unbound_sum_sentinel(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.nt"
    graph_path.write_text("", encoding="utf-8")
    backend = MaterializedSparqlBackend(
        engine="oxigraph",
        custom_function_profile="graphdb_compat",
    )

    result = execute_materialized_sparql(
        "SELECT (IF(COUNT(?x) = 0, ?__unbound_sum, SUM(?x)) AS ?total) WHERE {}",
        graph_path=graph_path,
        backend=backend,
    )

    assert result["status"] == "ok"
    assert result["rows"] == [{"total": ""}]


def test_text2sparql_result_tracks_usage_and_model_calls() -> None:
    result = Text2SparqlResult(
        pred_sparql="SELECT ?s WHERE { ?s ?p ?o }",
        raw_output="raw",
        usage={"total_tokens": 7},
        model_calls=[{"finish_reason": "stop"}],
        retrieved_examples=[{"id": "train_1"}],
    )

    assert result.pred_sparql.startswith("SELECT")
    assert result.usage["total_tokens"] == 7
    assert result.model_call_count == 1


def test_run_text2sparql_baseline_does_not_use_input_train_split_as_fewshot_by_default(tmp_path: Path) -> None:
    samples = [
        {
            "id": "train_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "How many stations are there?",
            "sparql": "SELECT (COUNT(?s) AS ?count) WHERE { ?s a :Station . }",
            "metadata": {"split": "train"},
        },
        {
            "id": "dev_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "Is there a station?",
            "sparql": "ASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        },
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )
    captured_prompts: list[str] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "How many" in text else [0.9, 0.1] for text in texts]

    def fake_call_model(prompt: str) -> dict:
        captured_prompts.append(prompt)
        return {
            "content": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>",
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            "latency_seconds": 0.25,
            "http_status": 200,
            "request_body": {"messages": [{"role": "user", "content": prompt}]},
            "response": {"choices": [{"finish_reason": "stop"}]},
            "finish_reason": "stop",
        }

    def fake_execute(_sparql: str, *, endpoint_url: str) -> dict:
        assert endpoint_url == "fake://v1"
        return {"status": "ok", "rows": [{"answer": True}], "result_truncated": False}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        embedding_model_config="local_qwen_3_embedding_8b",
        call_model=fake_call_model,
        embed_texts=fake_embed,
        execute_sparql=fake_execute,
        endpoint_url_by_vkg={"v1": "fake://v1"},
        limit=None,
        top_k=1,
        eval_split="dev",
    )

    assert summary["total"] == 1
    assert summary["execution_match"] == 1
    assert summary["execution_match_rate"] == 1.0
    assert summary["example_pool_size"] == 0
    assert "ASK { ?s a :Station . }" not in captured_prompts[0]
    assert "How many stations are there?" not in captured_prompts[0]
    prediction = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    assert prediction["id"] == "dev_1"
    assert prediction["retrieved_examples"] == []


def test_run_text2sparql_baseline_starts_one_endpoint_per_vkg(tmp_path: Path) -> None:
    samples = [
        {
            "id": "train_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "How many stations are there?",
            "sparql": "SELECT (COUNT(?s) AS ?count) WHERE { ?s a :Station . }",
            "metadata": {"split": "train"},
        },
        {
            "id": "dev_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "Is there a station?",
            "sparql": "ASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        },
        {
            "id": "dev_2",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "List stations.",
            "sparql": "SELECT ?s WHERE { ?s a :Station . }",
            "metadata": {"split": "dev"},
        },
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )
    endpoint_events: list[tuple[str, str]] = []
    endpoint_urls: list[str] = []

    class FakeEndpoint:
        sparql_url = "fake://started-v1"

        def __enter__(self) -> "FakeEndpoint":
            endpoint_events.append(("enter", "fake://started-v1"))
            return self

        def __exit__(self, *_args: object) -> None:
            endpoint_events.append(("exit", "fake://started-v1"))

    def fake_endpoint_factory(*, vkg_dir: Path, port: int, log_path: Path) -> FakeEndpoint:
        assert vkg_dir == ready_root / "archer" / "v1"
        assert port == 18123
        assert log_path.name == "archer_v1.log"
        return FakeEndpoint()

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def fake_call_model(_prompt: str) -> dict:
        return {"content": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>"}

    def fake_execute(_sparql: str, *, endpoint_url: str) -> dict:
        endpoint_urls.append(endpoint_url)
        return {"status": "ok", "rows": [{"answer": True}], "result_truncated": False}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        embedding_model_config="local_qwen_3_embedding_8b",
        call_model=fake_call_model,
        embed_texts=fake_embed,
        execute_sparql=fake_execute,
        endpoint_factory=fake_endpoint_factory,
        port_factory=lambda: 18123,
        limit=None,
        top_k=1,
        eval_split="dev",
    )

    assert summary["total"] == 2
    assert endpoint_events == [("enter", "fake://started-v1"), ("exit", "fake://started-v1")]
    assert endpoint_urls == ["fake://started-v1"] * 4


def test_run_text2sparql_baseline_uses_custom_port_range(tmp_path: Path, monkeypatch) -> None:
    samples = [
        {
            "id": "dev_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "Is there a station?",
            "sparql": "ASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        }
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )
    observed_ranges: list[tuple[int, int]] = []
    observed_ports: list[int] = []

    def fake_find_free_port(start: int, end: int) -> int:
        observed_ranges.append((start, end))
        return 18321

    monkeypatch.setattr("baselines.text2sparql.runner._find_free_port", fake_find_free_port)

    class FakeEndpoint:
        sparql_url = "fake://custom-port"

        def __enter__(self) -> "FakeEndpoint":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_endpoint_factory(*, vkg_dir: Path, port: int, log_path: Path) -> FakeEndpoint:
        observed_ports.append(port)
        return FakeEndpoint()

    def fake_call_model(_prompt: str) -> dict:
        return {"content": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>"}

    def fake_execute(_sparql: str, *, endpoint_url: str) -> dict:
        assert endpoint_url == "fake://custom-port"
        return {"status": "ok", "rows": [{"answer": True}], "result_truncated": False}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        embedding_model_config=None,
        call_model=fake_call_model,
        execute_sparql=fake_execute,
        endpoint_factory=fake_endpoint_factory,
        top_k=0,
        eval_split="dev",
        port_start=18300,
        port_end=18400,
    )

    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    assert observed_ranges == [(18300, 18400)]
    assert observed_ports == [18321]
    assert summary["port_start"] == 18300
    assert summary["port_end"] == 18400
    assert run_config["port_start"] == 18300
    assert run_config["port_end"] == 18400


def test_run_text2sparql_baseline_records_and_uses_concurrency(tmp_path: Path) -> None:
    samples = [
        {
            "id": f"dev_{index}",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": f"Question {index}?",
            "sparql": "ASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        }
        for index in range(2)
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_call_model(_prompt: str) -> dict:
        time.sleep(0.05)
        return {"content": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>"}

    def fake_execute(_sparql: str, *, endpoint_url: str) -> dict:
        assert endpoint_url == "fake://v1"
        return {"status": "ok", "rows": [{"answer": True}], "result_truncated": False}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        embedding_model_config=None,
        call_model=fake_call_model,
        execute_sparql=fake_execute,
        endpoint_url_by_vkg={"v1": "fake://v1"},
        top_k=0,
        eval_split="dev",
        concurrency=2,
    )

    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    predictions = [
        json.loads(line)
        for line in (tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert summary["total"] == 2
    assert summary["concurrency"] == 2
    assert run_config["concurrency"] == 2
    assert {row["id"] for row in predictions} == {"dev_0", "dev_1"}


def test_run_text2sparql_baseline_converts_total_token_budget_to_per_request_max_tokens(
    tmp_path: Path,
) -> None:
    samples = [
        {
            "id": "dev_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "Is there a station?",
            "sparql": "ASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        }
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )
    seen_max_tokens: list[int | None] = []

    def fake_call_model(_prompt: str, *, max_tokens: int | None = None) -> dict:
        seen_max_tokens.append(max_tokens)
        return {
            "content": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>",
            "request_body": {
                "messages": [{"role": "user", "content": "prompt"}],
                "max_tokens": max_tokens,
            },
        }

    def fake_execute(_sparql: str, *, endpoint_url: str) -> dict:
        assert endpoint_url == "fake://v1"
        return {"status": "ok", "rows": [{"answer": True}], "result_truncated": False}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        embedding_model_config=None,
        call_model=fake_call_model,
        execute_sparql=fake_execute,
        endpoint_url_by_vkg={"v1": "fake://v1"},
        top_k=0,
        eval_split="dev",
        max_total_tokens=100,
        prompt_token_estimator=lambda _prompt: 37,
    )

    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    assert seen_max_tokens == [63]
    assert detail["model_calls"][0]["request"]["body"]["max_tokens"] == 63
    assert detail["model_calls"][0]["prompt_token_estimate"] == 37
    assert detail["model_calls"][0]["max_total_tokens"] == 100
    assert run_config["max_total_tokens"] == 100
    assert summary["max_total_tokens"] == 100


def test_run_text2sparql_baseline_resume_skips_existing_ids_and_appends(tmp_path: Path) -> None:
    samples = [
        {
            "id": f"dev_{index}",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": f"Question {index}?",
            "sparql": "ASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        }
        for index in range(3)
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"
    existing_prediction = {
        "id": "dev_1",
        "dataset": "archer",
        "vkg_id": "v1",
        "db_id": "v1",
        "question": "Question 1?",
        "method": "dfsl",
        "prompt_name": "dfsl_question_few_shot",
        "model_config": "local_qwen_3_8b",
        "model": "local_qwen_3_8b",
        "raw_output": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>",
        "pred_sparql": "ASK { ?s a :Station . }",
        "execution_match": True,
        "execution_error": None,
        "gold_execution": {"status": "ok", "rows": [{"answer": True}]},
        "pred_execution": {"status": "ok", "rows": [{"answer": True}]},
        "execution_diff": {},
        "status": "ok",
        "error": None,
        "latency_seconds": 0.1,
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "retrieved_examples": [],
        "model_call_count": 1,
    }
    output_dir.mkdir()
    (output_dir / "predictions.jsonl").write_text(
        json.dumps(existing_prediction) + "\n",
        encoding="utf-8",
    )
    (output_dir / "sample_details.jsonl").write_text(
        json.dumps({**existing_prediction, "model_calls": [{"status": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    called_ids: list[str] = []

    def fake_call_model(prompt: str) -> dict:
        if "Question 0?" in prompt:
            called_ids.append("dev_0")
        elif "Question 2?" in prompt:
            called_ids.append("dev_2")
        else:
            called_ids.append("unexpected")
        return {"content": "<SPARQL>\nASK { ?s a :Station . }\n</SPARQL>"}

    def fake_execute(_sparql: str, *, endpoint_url: str) -> dict:
        assert endpoint_url == "fake://v1"
        return {"status": "ok", "rows": [{"answer": True}], "result_truncated": False}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=output_dir,
        model_config="local_qwen_3_8b",
        embedding_model_config=None,
        call_model=fake_call_model,
        execute_sparql=fake_execute,
        endpoint_url_by_vkg={"v1": "fake://v1"},
        top_k=0,
        eval_split="dev",
        concurrency=2,
        resume=True,
    )

    predictions = [
        json.loads(line)
        for line in (output_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    run_config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))

    assert set(called_ids) == {"dev_0", "dev_2"}
    assert [row["id"] for row in predictions].count("dev_1") == 1
    assert {row["id"] for row in predictions} == {"dev_0", "dev_1", "dev_2"}
    assert summary["total"] == 3
    assert summary["completed"] == 3
    assert summary["processed_this_run"] == 2
    assert summary["skipped_existing"] == 1
    assert summary["execution_match"] == 3
    assert summary["concurrency"] == 2
    assert summary["resume"] is True
    assert run_config["resume"] is True
    assert run_config["skipped_existing"] == 1


def test_run_text2sparql_baseline_can_use_materialized_backend_without_endpoint(tmp_path: Path) -> None:
    samples = [
        {
            "id": "dev_1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "Is there a station?",
            "sparql": "PREFIX : <http://example.org/v1#>\nASK { ?s a :Station . }",
            "metadata": {"split": "dev"},
        }
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    ready_root = tmp_path / "ready"
    ttl = ready_root / "archer" / "v1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Station a owl:Class ; rdfs:label \"Station\" .\n",
        encoding="utf-8",
    )
    _write_test_ontology_metadata(ttl)
    graph_path = tmp_path / "materialized" / "archer" / "v1" / "graph.ttl"
    graph_path.parent.mkdir(parents=True)
    graph_path.write_text(
        "@prefix : <http://example.org/v1#> .\n"
        ":station1 a :Station .\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "archer",
                    "vkg_id": "v1",
                    "db_id": "v1",
                    "root_path": "archer/v1",
                    "ontology_path": "archer/v1/vkg.ttl",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_endpoint_factory(**_kwargs: object) -> object:
        raise AssertionError("materialized backend should not start Ontop")

    def fake_call_model(_prompt: str) -> dict:
        return {"content": "<SPARQL>\nPREFIX : <http://example.org/v1#>\nASK { ?s a :Station . }\n</SPARQL>"}

    summary = run_text2sparql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=ready_root,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        embedding_model_config=None,
        call_model=fake_call_model,
        endpoint_factory=fake_endpoint_factory,
        top_k=0,
        eval_split="dev",
        execution_backend="materialized",
        materialized_graph_root=tmp_path / "materialized",
        materialized_engine="oxigraph",
        materialized_custom_function_profile="graphdb_compat",
    )

    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    assert summary["execution_backend"] == "materialized"
    assert summary["materialized_engine"] == "oxigraph"
    assert summary["materialized_custom_function_profile"] == "graphdb_compat"
    assert run_config["execution_backend"] == "materialized"
    assert run_config["materialized_engine"] == "oxigraph"
    assert run_config["materialized_custom_function_profile"] == "graphdb_compat"
    assert summary["execution_match"] == 1
