"""Build and validate per-VKG ontology metadata for prompt rendering."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from rdflib import OWL, RDF, RDFS, XSD, Graph, URIRef


METADATA_FILENAME = "ontology_metadata.json"

RDF_PREFIX = str(RDF)
RDFS_PREFIX = str(RDFS)
XSD_PREFIX = str(XSD)
OWL_PREFIX = str(OWL)

REQUIRED_PREFIXES = {
    "rdf": RDF_PREFIX,
    "rdfs": RDFS_PREFIX,
    "xsd": XSD_PREFIX,
    "owl": OWL_PREFIX,
}
SYSTEM_NAMESPACES = frozenset(REQUIRED_PREFIXES.values())


def _is_http_namespace(value: object) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _namespace_of(uri: URIRef) -> str | None:
    text = str(uri)
    if not _is_http_namespace(text):
        return None
    if "#" in text:
        namespace = text.rsplit("#", 1)[0] + "#"
    elif "/" in text:
        namespace = text.rsplit("/", 1)[0] + "/"
    else:
        return None
    if namespace in SYSTEM_NAMESPACES:
        return None
    return namespace


def _ontology_iri(graph: Graph) -> str | None:
    ontology_subjects = sorted(
        str(subject)
        for subject in graph.subjects(RDF.type, OWL.Ontology)
        if isinstance(subject, URIRef) and _is_http_namespace(str(subject))
    )
    return ontology_subjects[0] if ontology_subjects else None


def _used_namespaces(graph: Graph) -> set[str]:
    namespaces: set[str] = set()
    for subject, predicate, object_ in graph:
        for term in (subject, predicate, object_):
            if isinstance(term, URIRef):
                namespace = _namespace_of(term)
                if namespace is None and _is_http_namespace(str(term)):
                    text = str(term)
                    if "#" in text:
                        namespace = text.rsplit("#", 1)[0] + "#"
                    elif "/" in text:
                        namespace = text.rsplit("/", 1)[0] + "/"
                if namespace is not None:
                    namespaces.add(namespace)
    return namespaces


def _declared_prefixes(graph: Graph) -> dict[str, str]:
    used_namespaces = _used_namespaces(graph)
    prefixes: dict[str, str] = {}
    for prefix, namespace in graph.namespaces():
        namespace_text = str(namespace)
        if _is_http_namespace(namespace_text) and namespace_text in used_namespaces:
            prefixes[str(prefix)] = namespace_text
    prefixes.update({key: value for key, value in REQUIRED_PREFIXES.items() if key not in prefixes})
    return prefixes


def _subject_namespace_counts(graph: Graph) -> Counter[str]:
    namespaces: Counter[str] = Counter()
    for subject in graph.subjects():
        if isinstance(subject, URIRef):
            namespace = _namespace_of(subject)
            if namespace is not None:
                namespaces[namespace] += 1
    return namespaces


def _infer_default_prefix(
    *,
    ttl_path: Path,
    prefixes: dict[str, str],
    ontology_iri: str | None,
    subject_namespaces: Counter[str],
) -> tuple[str, bool, str]:
    declared_default = prefixes.get("")
    if _is_http_namespace(declared_default):
        return declared_default, False, "declared_default_prefix"

    if ontology_iri is not None:
        ontology_hash_namespace = f"{ontology_iri.rstrip('#')}#"
        if ontology_hash_namespace in subject_namespaces:
            return ontology_hash_namespace, True, "ontology_iri_plus_hash"

    if subject_namespaces:
        default_prefix = sorted(
            subject_namespaces,
            key=lambda namespace: (-subject_namespaces[namespace], namespace),
        )[0]
        return default_prefix, True, "most_common_subject_namespace"

    raise ValueError(f"Could not infer an HTTP default prefix from {ttl_path}")


def build_ontology_metadata(
    ttl_path: Path,
    *,
    dataset_ready_root: Path,
    dataset: str,
    vkg_id: str,
) -> dict[str, Any]:
    """Extract normalized ontology metadata from a VKG Turtle file."""

    ttl_path = Path(ttl_path)
    graph = Graph()
    graph.parse(str(ttl_path), format="turtle")

    prefixes = _declared_prefixes(graph)
    ontology_iri = _ontology_iri(graph)
    default_prefix, inferred, rule = _infer_default_prefix(
        ttl_path=ttl_path,
        prefixes=prefixes,
        ontology_iri=ontology_iri,
        subject_namespaces=_subject_namespace_counts(graph),
    )
    prefixes[""] = default_prefix

    try:
        ontology_path = ttl_path.resolve().relative_to(Path(dataset_ready_root).resolve()).as_posix()
    except ValueError:
        ontology_path = ttl_path.as_posix()

    metadata: dict[str, Any] = {
        "dataset": dataset,
        "vkg_id": vkg_id,
        "ontology_path": ontology_path,
        "ontology_iri": ontology_iri,
        "default_prefix": default_prefix,
        "prefixes": dict(sorted(prefixes.items())),
        "source": {
            "generated_from": ttl_path.name,
            "inferred_default_prefix": inferred,
            "inference_rule": rule,
        },
    }
    validate_ontology_metadata(metadata)
    return metadata


def validate_ontology_metadata(metadata: dict[str, Any]) -> None:
    """Raise ValueError if metadata cannot safely drive SPARQL prefixes."""

    required_keys = {
        "dataset",
        "vkg_id",
        "ontology_path",
        "ontology_iri",
        "default_prefix",
        "prefixes",
        "source",
    }
    missing = sorted(required_keys - set(metadata))
    if missing:
        raise ValueError(f"Ontology metadata is missing required keys: {missing}")

    default_prefix = metadata["default_prefix"]
    if not _is_http_namespace(default_prefix):
        raise ValueError("Ontology metadata default_prefix must be an HTTP(S) namespace")

    ontology_iri = metadata["ontology_iri"]
    if ontology_iri is not None and not _is_http_namespace(ontology_iri):
        raise ValueError("Ontology metadata ontology_iri must be null or an HTTP(S) IRI")

    prefixes = metadata["prefixes"]
    if not isinstance(prefixes, dict):
        raise ValueError("Ontology metadata prefixes must be an object")
    if prefixes.get("") != default_prefix:
        raise ValueError('Ontology metadata prefixes[""] must equal default_prefix')

    for prefix_name, expected_namespace in REQUIRED_PREFIXES.items():
        namespace = prefixes.get(prefix_name)
        if namespace is None:
            raise ValueError(f"Ontology metadata is missing required prefix {prefix_name!r}")
        if not _is_http_namespace(namespace):
            raise ValueError(f"Ontology metadata prefix {prefix_name!r} must be HTTP(S)")
        if namespace != expected_namespace:
            raise ValueError(
                f"Ontology metadata prefix {prefix_name!r} must be {expected_namespace}"
            )

    for prefix_name, namespace in prefixes.items():
        if not isinstance(prefix_name, str):
            raise ValueError("Ontology metadata prefix names must be strings")
        if not _is_http_namespace(namespace):
            raise ValueError(f"Ontology metadata prefix {prefix_name!r} must be HTTP(S)")

    source = metadata["source"]
    if not isinstance(source, dict):
        raise ValueError("Ontology metadata source must be an object")
    if source.get("generated_from") != "vkg.ttl":
        raise ValueError('Ontology metadata source.generated_from must be "vkg.ttl"')


def write_ontology_metadata(ttl_path: Path, metadata: dict[str, Any]) -> Path:
    """Write adjacent ontology metadata JSON and return its path."""

    validate_ontology_metadata(metadata)
    path = Path(ttl_path).parent / METADATA_FILENAME
    path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def load_ontology_metadata(ttl_path: Path) -> dict[str, Any]:
    """Load adjacent ontology metadata for a VKG Turtle file."""

    path = Path(ttl_path).parent / METADATA_FILENAME
    metadata = json.loads(path.read_text(encoding="utf-8"))
    validate_ontology_metadata(metadata)
    return metadata
