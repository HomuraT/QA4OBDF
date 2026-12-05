import json
from pathlib import Path

import pytest

from baselines.text2sparql.ontology_metadata import (
    build_ontology_metadata,
    load_ontology_metadata,
    write_ontology_metadata,
)


def test_build_ontology_metadata_uses_declared_default_prefix(tmp_path: Path) -> None:
    ttl = tmp_path / "archer" / "archer_bike_1" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix : <http://example.org/archer/archer_bike_1#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":BikeTrip a owl:Class .\n",
        encoding="utf-8",
    )

    metadata = build_ontology_metadata(
        ttl,
        dataset_ready_root=tmp_path,
        dataset="archer",
        vkg_id="archer_bike_1",
    )

    assert metadata["dataset"] == "archer"
    assert metadata["vkg_id"] == "archer_bike_1"
    assert metadata["ontology_path"] == "archer/archer_bike_1/vkg.ttl"
    assert metadata["default_prefix"] == "http://example.org/archer/archer_bike_1#"
    assert metadata["prefixes"][""] == "http://example.org/archer/archer_bike_1#"
    assert metadata["prefixes"]["rdf"] == "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    assert "brick" not in metadata["prefixes"]
    assert metadata["source"]["inferred_default_prefix"] is False
    assert metadata["source"]["inference_rule"] == "declared_default_prefix"


def test_build_ontology_metadata_infers_default_prefix_from_ontology_iri(
    tmp_path: Path,
) -> None:
    ttl = tmp_path / "bird" / "bird_books" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "<http://example.org/bird_books> a owl:Ontology .\n"
        '<http://example.org/bird_books#Book> a owl:Class ; rdfs:label "Book" .\n',
        encoding="utf-8",
    )

    metadata = build_ontology_metadata(
        ttl,
        dataset_ready_root=tmp_path,
        dataset="bird",
        vkg_id="bird_books",
    )

    assert metadata["ontology_iri"] == "http://example.org/bird_books"
    assert metadata["default_prefix"] == "http://example.org/bird_books#"
    assert metadata["prefixes"][""] == "http://example.org/bird_books#"
    assert metadata["source"]["inferred_default_prefix"] is True
    assert metadata["source"]["inference_rule"] == "ontology_iri_plus_hash"


def test_write_and_load_ontology_metadata_round_trip(tmp_path: Path) -> None:
    ttl = tmp_path / "bird" / "bird_books" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://example.org/bird_books> a owl:Ontology .\n"
        "<http://example.org/bird_books#Book> a owl:Class .\n",
        encoding="utf-8",
    )
    metadata = build_ontology_metadata(
        ttl,
        dataset_ready_root=tmp_path,
        dataset="bird",
        vkg_id="bird_books",
    )

    path = write_ontology_metadata(ttl, metadata)

    assert path == ttl.parent / "ontology_metadata.json"
    assert json.loads(path.read_text(encoding="utf-8")) == metadata
    assert load_ontology_metadata(ttl) == metadata


def test_build_ontology_metadata_refuses_filesystem_default_prefix(
    tmp_path: Path,
) -> None:
    ttl = tmp_path / "bad" / "bad_vkg" / "vkg.ttl"
    ttl.parent.mkdir(parents=True)
    ttl.write_text("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not infer an HTTP default prefix"):
        build_ontology_metadata(
            ttl,
            dataset_ready_root=tmp_path,
            dataset="bad",
            vkg_id="bad_vkg",
        )
