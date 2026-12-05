"""Tests for sparql_llm_void_from_ontology: vkg.ttl TBox -> class-level VoID turtle."""
from __future__ import annotations
import rdflib
from baselines.text2sparql.sparql_llm_void_from_ontology import build_void_turtle

TTL = """
@prefix ex: <http://example.org/demo/v1#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Person a owl:Class ; rdfs:label "Person" .
ex:Company a owl:Class ; rdfs:label "Company" .
ex:worksAt a owl:ObjectProperty ; rdfs:domain ex:Person ; rdfs:range ex:Company .
ex:age a owl:DatatypeProperty ; rdfs:domain ex:Person ; rdfs:range xsd:integer .
"""

def test_build_void_turtle_has_class_partitions(tmp_path):
    out = build_void_turtle(TTL)
    g = rdflib.Graph(); g.parse(data=out, format="turtle")
    VOID = rdflib.Namespace("http://rdfs.org/ns/void#")
    VOIDEXT = rdflib.Namespace("http://ldf.fi/void-ext#")
    EX = rdflib.Namespace("http://example.org/demo/v1#")
    XSD = rdflib.Namespace("http://www.w3.org/2001/XMLSchema#")
    subj_classes = set(g.objects(None, VOID["class"]))
    assert EX.Person in subj_classes and EX.Company in subj_classes
    obj_classes = set(g.objects(None, VOID["class"]))
    assert EX.Company in obj_classes
    datatypes = set(g.objects(None, VOIDEXT["datatype"]))
    assert XSD.integer in datatypes

def test_void_turtle_answers_GET_VOID_DESC(tmp_path):
    """The generated turtle must be queryable by the upstream GET_VOID_DESC shape."""
    out = build_void_turtle(TTL)
    g = rdflib.Graph(); g.parse(data=out, format="turtle")
    q = """PREFIX void: <http://rdfs.org/ns/void#>
    SELECT ?subjectClass ?prop ?objectClass WHERE {
      ?cp void:class ?subjectClass ; void:propertyPartition ?pp .
      ?pp void:property ?prop .
      OPTIONAL { ?pp void:classPartition [ void:class ?objectClass ] }
    }"""
    rows = list(g.query(q))
    pairs = {(str(r.subjectClass), str(r.prop)) for r in rows}
    assert ("http://example.org/demo/v1#Person", "http://example.org/demo/v1#worksAt") in pairs


def test_every_class_carries_rdfs_label(tmp_path):
    """Instances are looked up by rdfs:label in these VKGs, but rdfs:label has no
    domain/range in the TBox; the generator must still attach it (xsd:string) to EVERY
    class so the ShEx shapes tell the model entities are identified by their label.
    """
    out = build_void_turtle(TTL)
    g = rdflib.Graph(); g.parse(data=out, format="turtle")
    RDFS = rdflib.RDFS
    q = """PREFIX void: <http://rdfs.org/ns/void#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?subjectClass WHERE {
      ?cp void:class ?subjectClass ; void:propertyPartition ?pp .
      ?pp void:property rdfs:label .
    }"""
    labelled = {str(r.subjectClass) for r in g.query(q)}
    # Both Person (has props) and Company (range-only, no outgoing props) must carry a label.
    assert "http://example.org/demo/v1#Person" in labelled
    assert "http://example.org/demo/v1#Company" in labelled
