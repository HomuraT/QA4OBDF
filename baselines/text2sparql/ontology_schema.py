"""Extract compact prompt-friendly schema text from a VKG ontology."""

from __future__ import annotations

from pathlib import Path

from rdflib import OWL, RDF, RDFS, Graph, URIRef

from baselines.text2sparql.ontology_metadata import load_ontology_metadata


RDF_PREFIX = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS_PREFIX = "http://www.w3.org/2000/01/rdf-schema#"
XSD_PREFIX = "http://www.w3.org/2001/XMLSchema#"


def _local_name(uri: URIRef) -> str:
    text = str(uri)
    if "#" in text:
        return text.rsplit("#", 1)[1] or text
    return text.rstrip("/").rsplit("/", 1)[-1] or text


def extract_schema_text(ttl_path: Path) -> str:
    metadata = load_ontology_metadata(ttl_path)
    prefixes = metadata["prefixes"]
    local_namespace = metadata["default_prefix"]

    graph = Graph()
    graph.parse(str(ttl_path), format="turtle")

    lines = [
        "Prefix declarations:",
        f"PREFIX : <{local_namespace}>",
        f"PREFIX rdf: <{prefixes.get('rdf', RDF_PREFIX)}>",
        f"PREFIX rdfs: <{prefixes.get('rdfs', RDFS_PREFIX)}>",
        f"PREFIX xsd: <{prefixes.get('xsd', XSD_PREFIX)}>",
        "",
        "Namespaces:",
        f"  {local_namespace}",
    ]

    def label_of(subject: URIRef) -> str:
        label = graph.value(subject, RDFS.label)
        return str(label) if label is not None else _local_name(subject)

    classes = sorted(
        {
            subject
            for subject in graph.subjects(RDF.type, OWL.Class)
            if isinstance(subject, URIRef)
        },
        key=_local_name,
    )
    lines.append("Classes:")
    for cls in classes:
        parents = [
            parent
            for parent in graph.objects(cls, RDFS.subClassOf)
            if isinstance(parent, URIRef)
        ]
        suffix = f" (subClassOf {', '.join(_local_name(parent) for parent in parents)})" if parents else ""
        lines.append(f"  {_local_name(cls)} \"{label_of(cls)}\"{suffix}")

    property_types = (OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property)
    properties = sorted(
        {
            subject
            for property_type in property_types
            for subject in graph.subjects(RDF.type, property_type)
            if isinstance(subject, URIRef)
        },
        key=_local_name,
    )
    lines.append("Properties:")
    for prop in properties:
        domains = [
            domain
            for domain in graph.objects(prop, RDFS.domain)
            if isinstance(domain, URIRef)
        ]
        ranges = [
            range_
            for range_ in graph.objects(prop, RDFS.range)
            if isinstance(range_, URIRef)
        ]
        domain_text = ", ".join(_local_name(domain) for domain in domains) if domains else "?"
        range_text = ", ".join(_local_name(range_) for range_ in ranges) if ranges else "?"
        lines.append(
            f"  {_local_name(prop)} \"{label_of(prop)}\" [domain {domain_text}; range {range_text}]"
        )

    return "\n".join(lines)
