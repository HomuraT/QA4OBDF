"""SQL runner for dataset-ready evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
import re
from pathlib import Path
from urllib.parse import quote_plus, urlparse

import jaydebeapi
from loguru import logger
from sqlalchemy import Connection, text

from configs.vkg_import import ONTOP_CLI as _DEFAULT_ONTOP_CLI
from src.database.db_session import mysql_compatible_connection


@dataclass(frozen=True)
class JdbcConnectionSpec:
    """Connection information parsed from an Ontop ``vkg.properties`` file."""

    driver: str
    url: str
    user: str = ""
    password: str = ""
    jdbc_driver: str = ""
    jar_paths: tuple[str, ...] = ()
    connection_properties: tuple[tuple[str, str], ...] = ()

    def __str__(self) -> str:
        return self.url


def _read_properties(properties_path: str | Path) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in Path(properties_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            props[key.strip()] = value.strip()
    return props


def _parse_mysql_properties(props: dict[str, str]) -> str:
    jdbc_url = props.get("jdbc.url", "")
    user = props.get("jdbc.user", "")
    password = props.get("jdbc.password", "")

    m = re.match(r"jdbc:mysql://([^/:]+)(?::(\d+))?/([^?]+)", jdbc_url)
    if not m:
        raise ValueError(f"无法解析 JDBC URL: {jdbc_url}")

    host = m.group(1)
    port = m.group(2) or "3306"
    db = m.group(3)

    encoded_password = quote_plus(password)
    encoded_user = quote_plus(user)
    return f"mysql+pymysql://{encoded_user}:{encoded_password}@{host}:{port}/{db}"


def _parse_teiid_properties(props: dict[str, str]) -> JdbcConnectionSpec:
    return JdbcConnectionSpec(
        driver="teiid",
        url=props.get("jdbc.url", ""),
        user=props.get("jdbc.user", ""),
        password=props.get("jdbc.password", ""),
        jdbc_driver=props.get("jdbc.driver", "org.teiid.jdbc.TeiidDriver"),
        jar_paths=_parse_jdbc_jars(props.get("jdbc.jars", ""), base_dir=None),
    )


def _resolve_duckdb_jdbc_url(raw_url: str, base_dir: Path | None) -> str:
    if base_dir is None or not raw_url.startswith("jdbc:duckdb:"):
        return raw_url

    prefix = "jdbc:duckdb:"
    suffix = raw_url[len(prefix) :]
    separator = ""
    options = ""
    for candidate in (";", "?"):
        if candidate in suffix:
            path_text, options = suffix.split(candidate, 1)
            separator = candidate
            break
    else:
        path_text = suffix

    if not path_text or path_text == ":memory:":
        return raw_url

    path = Path(path_text)
    if path.is_absolute():
        return raw_url

    resolved = base_dir / path
    return f"{prefix}{resolved}{separator}{options}" if separator else f"{prefix}{resolved}"


def _parse_jdbc_jars(raw_jars: str, base_dir: Path | None) -> tuple[str, ...]:
    jar_paths: list[str] = []
    for item in raw_jars.split(","):
        item = item.strip()
        if not item:
            continue
        path = Path(item)
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        jar_paths.append(str(path))
    return tuple(jar_paths)


def _parse_duckdb_properties(props: dict[str, str], *, base_dir: Path | None = None) -> JdbcConnectionSpec:
    raw_url = props.get("jdbc.url", "")
    raw_url = _resolve_duckdb_jdbc_url(raw_url, base_dir)
    parsed = urlparse(raw_url)
    url = raw_url
    connection_properties: dict[str, str] = {
        key: value
        for key, value in props.items()
        if key.startswith("duckdb.") or key == "access_mode"
    }
    if parsed.scheme == "jdbc" and parsed.path and parsed.query:
        # DuckDB JDBC expects read-only flags as connection properties. Ontop
        # accepts them in jdbc.url, but JayDeBeApi must receive the clean path.
        url = raw_url.split("?", 1)[0]
        for item in parsed.query.split("&"):
            if not item or "=" not in item:
                continue
            key, value = item.split("=", 1)
            connection_properties[key] = value
    elif raw_url.startswith("jdbc:duckdb:") and ";" in raw_url:
        url, raw_options = raw_url.split(";", 1)
        for item in raw_options.split(";"):
            if not item or "=" not in item:
                continue
            key, value = item.split("=", 1)
            connection_properties[key] = value
    return JdbcConnectionSpec(
        driver="duckdb",
        url=url,
        jdbc_driver=props.get("jdbc.driver", "org.duckdb.DuckDBDriver"),
        jar_paths=_parse_jdbc_jars(props.get("jdbc.jars", ""), base_dir=base_dir),
        connection_properties=tuple(sorted(connection_properties.items())),
    )


def parse_vkg_properties(properties_path: str | Path) -> str | JdbcConnectionSpec:
    """Parse an Ontop vkg.properties file and return a connection spec.

    Converts JDBC URL:
        jdbc:mysql://host:port/db?params  ->  mysql+pymysql://user:pass@host:port/db
    """
    path = Path(properties_path)
    props = _read_properties(path)
    jdbc_url = props.get("jdbc.url", "")
    if jdbc_url.startswith("jdbc:mysql://"):
        return _parse_mysql_properties(props)
    if jdbc_url.startswith("jdbc:teiid:"):
        return _parse_teiid_properties(props)
    if jdbc_url.startswith("jdbc:duckdb:"):
        return _parse_duckdb_properties(props, base_dir=path.parent)

    raise ValueError(f"无法解析 JDBC URL: {jdbc_url}")


def _run_sql_on_dbapi_conn(conn, sql: str) -> list[dict[str, str]]:
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description or []]
        rows = [
            {col: str(val) if val is not None else "" for col, val in zip(columns, row)}
            for row in cursor.fetchall()
        ]
    finally:
        cursor.close()
    logger.debug(f"SQL 返回 {len(rows)} 行")
    return rows


def run_sql_on_conn(conn, sql: str) -> list[dict[str, str]]:
    """Execute SQL on an already-open SQLAlchemy connection."""
    if not isinstance(conn, Connection) and hasattr(conn, "cursor"):
        return _run_sql_on_dbapi_conn(conn, sql)

    result = conn.execute(text(sql))
    columns = list(result.keys())
    rows: list[dict[str, str]] = [
        {col: str(val) if val is not None else "" for col, val in zip(columns, row)}
        for row in result.fetchall()
    ]
    logger.debug(f"SQL 返回 {len(rows)} 行")
    return rows


def run_sql(db_url: str | JdbcConnectionSpec, sql: str) -> list[dict[str, str]]:
    """Execute a SQL SELECT statement (opens and closes its own connection)."""
    with open_sql_connection(db_url) as conn:
        return run_sql_on_conn(conn, sql)


@contextmanager
def _open_teiid_connection(spec: JdbcConnectionSpec):
    jars = list(spec.jar_paths)
    env_jars = os.environ.get("TEIID_JDBC_JARS", "")
    if not jars and env_jars:
        jars = [path for path in env_jars.split(os.pathsep) if path]
    if not jars:
        ontop_jdbc_dir = Path(_DEFAULT_ONTOP_CLI).resolve().parent / "jdbc"
        jars = [str(path) for path in sorted(ontop_jdbc_dir.glob("teiid-*.jar"))]
    conn = jaydebeapi.connect(
        spec.jdbc_driver or "org.teiid.jdbc.TeiidDriver",
        spec.url,
        [spec.user, spec.password],
        jars,
    )
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _open_duckdb_connection(spec: JdbcConnectionSpec):
    jars = list(spec.jar_paths)
    if not jars:
        ontop_jdbc_dir = Path(_DEFAULT_ONTOP_CLI).resolve().parent / "jdbc"
        jars = [str(path) for path in sorted(ontop_jdbc_dir.glob("duckdb*.jar"))]
    properties = dict(spec.connection_properties)
    conn = jaydebeapi.connect(
        spec.jdbc_driver or "org.duckdb.DuckDBDriver",
        spec.url,
        properties,
        jars,
    )
    try:
        yield conn
    finally:
        conn.close()


def open_sql_connection(db_url: str | JdbcConnectionSpec):
    """Return a context manager for the SQL connection described by ``db_url``."""
    if isinstance(db_url, JdbcConnectionSpec):
        if db_url.driver == "teiid":
            return _open_teiid_connection(db_url)
        if db_url.driver == "duckdb":
            return _open_duckdb_connection(db_url)
        return mysql_compatible_connection(db_url.url)
    return mysql_compatible_connection(db_url)


def open_mysql_connection(db_url: str | JdbcConnectionSpec):
    """Backward-compatible alias for callers that use the historical name."""
    return open_sql_connection(db_url)
