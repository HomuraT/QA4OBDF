"""Convert an allowed few-shot example pool (jsonl rows with question+query) into a
sparql-examples turtle file consumable by upstream SparqlExamplesLoader(examples_file=...).

We mirror the minimal shape the upstream GET_SPARQL_EXAMPLES_QUERY matches:
?sq a sh:SPARQLExecutable ; rdfs:comment <question> ; sh:select <query> .
SELECT/ASK/CONSTRUCT are routed to sh:select/sh:ask/sh:construct by query form.
"""
from __future__ import annotations

import re
from rdflib import Graph, RDF, RDFS, Literal, Namespace, URIRef

SH = Namespace("http://www.w3.org/ns/shacl#")
SPEX = Namespace("https://purl.expasy.org/sparql-examples/ontology#")


def _form(query: str) -> URIRef:
    head = re.sub(r"\s+", " ", query.strip().upper())
    if head.startswith("ASK") or " ASK " in head[:40]:
        return SH.ask
    if head.startswith("CONSTRUCT"):
        return SH.construct
    return SH.select


def build_examples_turtle(pool: list[dict], *, base_iri: str) -> str:
    g = Graph()
    g.bind("sh", SH)
    g.bind("spex", SPEX)
    for i, row in enumerate(pool):
        q = row.get("query") or row.get("sparql")
        question = row.get("question") or row.get("comment") or ""
        if not q:
            continue
        sq = URIRef(f"{base_iri}{i}")
        g.add((sq, RDF.type, SH.SPARQLExecutable))
        g.add((sq, RDFS.comment, Literal(question)))
        g.add((sq, _form(q), Literal(q)))
    return g.serialize(format="turtle")


def write_examples_file(pool: list[dict], out_path, *, base_iri: str) -> str:
    from pathlib import Path
    Path(out_path).write_text(build_examples_turtle(pool, base_iri=base_iri))
    return str(out_path)
