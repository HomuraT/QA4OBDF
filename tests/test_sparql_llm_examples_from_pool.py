from __future__ import annotations
import rdflib
from baselines.text2sparql.sparql_llm_examples_from_pool import build_examples_turtle

POOL = [
    {"question": "List all people", "query": "SELECT ?p WHERE { ?p a <http://example.org/demo/v1#Person> }"},
    {"question": "Count companies", "query": "SELECT (COUNT(?c) AS ?n) WHERE { ?c a <http://example.org/demo/v1#Company> }"},
]

def test_examples_turtle_is_loadable_by_upstream_query():
    ttl = build_examples_turtle(POOL, base_iri="http://example.org/demo/v1/examples/")
    g = rdflib.Graph(); g.parse(data=ttl, format="turtle")
    q = """PREFIX sh: <http://www.w3.org/ns/shacl#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?sq ?comment ?query WHERE {
      ?sq a sh:SPARQLExecutable ; rdfs:comment ?comment ;
          sh:select|sh:ask|sh:construct ?query . }"""
    rows = list(g.query(q))
    assert len(rows) == 2
    comments = {str(r.comment) for r in rows}
    assert "List all people" in comments
