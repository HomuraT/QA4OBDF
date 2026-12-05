from pathlib import Path

import pytest

from src.ontop.endpoint import OntopEndpoint, _ensure_ontop_jdbc_jars, _prepare_runtime_properties


def test_ensure_ontop_jdbc_jars_installs_relative_vkg_jars(tmp_path: Path) -> None:
    vkg_dir = tmp_path / "ready" / "archer" / "sample"
    vkg_dir.mkdir(parents=True)
    shared_jdbc = tmp_path / "ready" / "jdbc"
    shared_jdbc.mkdir()
    source_jar = shared_jdbc / "duckdb_jdbc.jar"
    source_jar.write_bytes(b"duckdb jar")
    (vkg_dir / "vkg.properties").write_text(
        "jdbc.driver = org.duckdb.DuckDBDriver\n"
        "jdbc.jars = ../../jdbc/duckdb_jdbc.jar\n",
        encoding="utf-8",
    )
    ontop_home = tmp_path / "tools" / "ontop"
    ontop_home.mkdir(parents=True)
    ontop_cli = ontop_home / "ontop"
    ontop_cli.write_text("#!/bin/bash\n", encoding="utf-8")

    installed = _ensure_ontop_jdbc_jars(vkg_dir, ontop_cli)

    target = ontop_home / "jdbc" / "duckdb_jdbc.jar"
    assert installed == [target]
    assert target.exists()
    assert target.read_bytes() == b"duckdb jar"


def test_ensure_ontop_jdbc_jars_resolves_stale_absolute_jar_from_ontop_jdbc(tmp_path: Path) -> None:
    vkg_dir = tmp_path / "ready" / "federated" / "sample"
    vkg_dir.mkdir(parents=True)
    (vkg_dir / "vkg.properties").write_text(
        "jdbc.driver = org.duckdb.DuckDBDriver\n"
        "jdbc.jars = /opt/legacy-host/ontop-cli/jdbc/duckdb_jdbc-1.3.2.0.jar\n",
        encoding="utf-8",
    )
    ontop_home = tmp_path / "tools" / "ontop"
    ontop_jdbc = ontop_home / "jdbc"
    ontop_jdbc.mkdir(parents=True)
    ontop_cli = ontop_home / "ontop"
    ontop_cli.write_text("#!/bin/bash\n", encoding="utf-8")
    existing_jar = ontop_jdbc / "duckdb_jdbc-1.3.2.0.jar"
    existing_jar.write_bytes(b"current duckdb jar")

    installed = _ensure_ontop_jdbc_jars(vkg_dir, ontop_cli)

    assert installed == [existing_jar]


def test_prepare_runtime_properties_rewrites_stale_duckdb_url_without_mutating_dataset(tmp_path: Path) -> None:
    vkg_dir = tmp_path / "ready" / "federated" / "sample"
    data_dir = vkg_dir / "data"
    data_dir.mkdir(parents=True)
    duckdb_path = data_dir / "sample.duckdb"
    duckdb_path.write_bytes(b"duckdb")
    properties_path = vkg_dir / "vkg.properties"
    original = (
        "jdbc.url = jdbc:duckdb:/opt/legacy-host/old/sample.duckdb;duckdb.read_only=true\n"
        "jdbc.jars = ../../jdbc/duckdb_jdbc.jar\n"
    )
    properties_path.write_text(original, encoding="utf-8")
    runtime_dir = tmp_path / "runtime"

    prepared = _prepare_runtime_properties(vkg_dir, runtime_dir=runtime_dir)

    assert properties_path.read_text(encoding="utf-8") == original
    assert prepared != properties_path
    prepared_text = prepared.read_text(encoding="utf-8")
    assert f"jdbc.url = jdbc:duckdb:{duckdb_path.resolve()};duckdb.read_only=true" in prepared_text


def test_ontop_endpoint_cleans_process_when_readiness_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vkg_dir = tmp_path / "vkg"
    vkg_dir.mkdir()
    (vkg_dir / "vkg.ttl").write_text("", encoding="utf-8")
    (vkg_dir / "vkg.obda").write_text("", encoding="utf-8")
    (vkg_dir / "vkg.properties").write_text("", encoding="utf-8")
    ontop_cli = tmp_path / "ontop" / "ontop"
    ontop_cli.parent.mkdir()
    ontop_cli.write_text("#!/bin/bash\n", encoding="utf-8")
    signals: list[tuple[int, int]] = []

    class FakeProcess:
        pid = 12345

        def poll(self) -> None:
            return None

        def wait(self, timeout: int | None = None) -> None:
            return None

    monkeypatch.setattr("src.ontop.endpoint._port_in_use", lambda _port: False)
    monkeypatch.setattr("src.ontop.endpoint.subprocess.Popen", lambda *_args, **_kwargs: FakeProcess())
    monkeypatch.setattr("src.ontop.endpoint.os.getpgid", lambda pid: pid)
    monkeypatch.setattr(
        "src.ontop.endpoint.os.killpg",
        lambda pgid, sig: signals.append((pgid, sig)),
    )
    monkeypatch.setattr(
        OntopEndpoint,
        "_wait_until_ready",
        lambda _self, **_kwargs: (_ for _ in ()).throw(TimeoutError("not ready")),
    )

    with pytest.raises(TimeoutError, match="not ready"):
        OntopEndpoint(vkg_dir, port=18123, ontop_cli=str(ontop_cli)).__enter__()

    assert signals
