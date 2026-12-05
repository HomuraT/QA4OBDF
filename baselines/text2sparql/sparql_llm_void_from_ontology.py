"""Generate a class-level VoID description (turtle) from a VKG ontology TBox.

The upstream SparqlVoidShapesLoader reads VoID via the GET_VOID_DESC query. Our Ontop
endpoint exposes only the ABox (no VoID), so we synthesise an ontology-level VoID from
vkg.ttl domain/range declarations — NO ABox scan. Output is passed as `void_file`.
"""
from __future__ import annotations

import rdflib
from rdflib import RDF, RDFS, OWL, XSD, BNode, Namespace, URIRef

VOID = Namespace("http://rdfs.org/ns/void#")
VOIDEXT = Namespace("http://ldf.fi/void-ext#")


def build_void_turtle(ttl_text: str) -> str:
    """vkg.ttl text -> VoID turtle string queryable by upstream GET_VOID_DESC."""
    tbox = rdflib.Graph()
    tbox.parse(data=ttl_text, format="turtle")

    out = rdflib.Graph()
    out.bind("void", VOID)
    out.bind("void-ext", VOIDEXT)
    out.bind("rdfs", RDFS)

    # subjectClass -> list[(prop, range_uri, is_object_property)]
    by_subject: dict[URIRef, list[tuple[URIRef, URIRef | None, bool]]] = {}
    for prop in set(tbox.subjects(RDF.type, OWL.ObjectProperty)) | set(
        tbox.subjects(RDF.type, OWL.DatatypeProperty)
    ):
        is_obj = (prop, RDF.type, OWL.ObjectProperty) in tbox
        for dom in tbox.objects(prop, RDFS.domain):
            if not isinstance(dom, URIRef):
                continue
            rng = next((r for r in tbox.objects(prop, RDFS.range) if isinstance(r, URIRef)), None)
            by_subject.setdefault(dom, []).append((prop, rng, is_obj))

    # Every class gets a partition — including classes with no outgoing object/datatype
    # property and classes that appear only as a range. Instances in these VKGs are looked
    # up by rdfs:label (every gold query matches entities via rdfs:label), but rdfs:label is
    # a standard annotation property carrying no domain/range in the TBox, so a pure
    # domain/range scan misses it while a data-derived VoID would include it. Inject
    # rdfs:label (xsd:string) into every class shape so the generated ShEx tells the model
    # that entities of each class are identified by their rdfs:label.
    all_classes: set[URIRef] = {
        c for c in tbox.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)
    }
    all_classes |= set(by_subject)
    for props in by_subject.values():
        all_classes |= {rng for _, rng, is_obj in props if is_obj and rng is not None}

    for subject_cls in sorted(all_classes):
        cp = BNode()
        out.add((cp, VOID["class"], subject_cls))

        # rdfs:label (xsd:string) on every class
        label_pp = BNode()
        out.add((cp, VOID.propertyPartition, label_pp))
        out.add((label_pp, VOID.property, RDFS.label))
        label_part = BNode()
        out.add((label_pp, VOIDEXT.datatypePartition, label_part))
        out.add((label_part, VOIDEXT.datatype, XSD.string))

        for prop, rng, is_obj in by_subject.get(subject_cls, []):
            pp = BNode()
            out.add((cp, VOID.propertyPartition, pp))
            out.add((pp, VOID.property, prop))
            if rng is not None:
                part = BNode()
                if is_obj:
                    out.add((pp, VOID.classPartition, part))
                    out.add((part, VOID["class"], rng))
                else:
                    out.add((pp, VOIDEXT.datatypePartition, part))
                    out.add((part, VOIDEXT.datatype, rng))
    return out.serialize(format="turtle")


def prefix_map_from_ontology(ttl_text: str, *, vkg_namespace: str) -> dict[str, str]:
    """Minimal prefix map so loaders need not query the endpoint for prefixes."""
    return {
        "": vkg_namespace,
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "owl": "http://www.w3.org/2002/07/owl#",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    }


def write_void_file(ttl_path, out_path) -> str:
    from pathlib import Path
    text = Path(ttl_path).read_text()
    Path(out_path).write_text(build_void_turtle(text))
    return str(out_path)
