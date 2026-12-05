"""Tests for ensure_sparql_fence: re-wrap bare local-LLM SPARQL output in a ```sparql block."""
from __future__ import annotations

from baselines.text2sparql.sparql_llm_output_norm import ensure_sparql_fence

ENDPOINT = "http://127.0.0.1:18104/sparql"


def test_already_fenced_is_unchanged():
    raw = f"Here:\n```sparql\n#+ endpoint: {ENDPOINT}\nSELECT * WHERE {{ ?s ?p ?o }}\n```"
    assert ensure_sparql_fence(raw) == raw


def test_bare_query_after_think_gets_fenced():
    # The exact failure mode observed in the smoke: query emitted unfenced after </think>.
    raw = (
        "<think>\nlet me reason a lot about the schema...\n</think>\n\n"
        f"#+ endpoint: {ENDPOINT}\n"
        "SELECT ?specialFeature\nWHERE {\n  ?film a <http://example.org/bird_movie_3#Film> .\n}"
    )
    out = ensure_sparql_fence(raw)
    assert "```sparql" in out
    assert "</think>" not in out  # reasoning stripped
    assert f"#+ endpoint: {ENDPOINT}" in out
    assert "SELECT ?specialFeature" in out


def test_bare_query_starting_with_prefix_gets_fenced():
    raw = "<think>x</think>\nPREFIX : <http://example.org/d#>\nSELECT ?p WHERE { ?p a :Person }"
    out = ensure_sparql_fence(raw)
    assert out.startswith("```sparql")
    assert out.rstrip().endswith("```")
    assert "PREFIX : <http://example.org/d#>" in out


def test_trailing_prose_after_bare_query_is_dropped():
    raw = (
        "<think>x</think>\n"
        f"#+ endpoint: {ENDPOINT}\n"
        "SELECT ?p WHERE { ?p a <http://example.org/d#Person> }\n\n"
        "This query returns every person in the dataset."
    )
    out = ensure_sparql_fence(raw)
    assert "This query returns every person" not in out
    assert "SELECT ?p WHERE" in out
    assert out.count("```") == 2


def test_blank_line_inside_query_is_preserved():
    # A blank line between PREFIX and the query body must NOT be treated as trailing prose,
    # because the final segment still contains the WHERE close brace.
    raw = (
        "<think>x</think>\n"
        "PREFIX : <http://example.org/d#>\n\n"
        "SELECT ?p WHERE { ?p a :Person } LIMIT 5"
    )
    out = ensure_sparql_fence(raw)
    assert "PREFIX : <http://example.org/d#>" in out
    assert "SELECT ?p WHERE { ?p a :Person } LIMIT 5" in out


def test_no_query_like_content_is_unchanged():
    raw = "<think>I cannot answer this.</think>\nSorry, no idea."
    assert ensure_sparql_fence(raw) == raw
