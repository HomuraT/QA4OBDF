"""Local SPARQL execution over materialized RDF graphs."""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from threading import RLock
from typing import Any

from rdflib import Graph

from baselines.common.execution import summarize_query_result

try:
    from pyoxigraph import Literal, NamedNode, QueryBoolean, QuerySolutions, RdfFormat, Store
except ImportError:  # pragma: no cover - optional dependency fallback
    Literal = None  # type: ignore[assignment]
    NamedNode = None  # type: ignore[assignment]
    QueryBoolean = None  # type: ignore[assignment]
    QuerySolutions = None  # type: ignore[assignment]
    RdfFormat = None  # type: ignore[assignment]
    Store = None  # type: ignore[assignment]

SUPPORTED_MATERIALIZED_ENGINES = {"rdflib", "oxigraph"}
SUPPORTED_CUSTOM_FUNCTION_PROFILES = {"none", "graphdb_compat"}
XSD_PREFIX = "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
OFN_DAYS_BETWEEN = "http://www.ontotext.com/sparql/functions/daysBetween"
XSD_INTEGER = "http://www.w3.org/2001/XMLSchema#integer"


class MaterializedSparqlBackend:
    """Load materialized RDF graphs once and execute SPARQL queries locally."""

    def __init__(self, *, engine: str = "rdflib", custom_function_profile: str = "none") -> None:
        if engine not in SUPPORTED_MATERIALIZED_ENGINES:
            raise ValueError(f"unsupported materialized SPARQL engine: {engine}")
        if custom_function_profile not in SUPPORTED_CUSTOM_FUNCTION_PROFILES:
            raise ValueError(f"unsupported materialized custom function profile: {custom_function_profile}")
        if custom_function_profile != "none" and engine != "oxigraph":
            raise ValueError("materialized custom function profiles are only supported for Oxigraph")
        if engine == "oxigraph" and Store is None:
            raise ImportError("pyoxigraph is required for materialized engine 'oxigraph'")
        self.engine = engine
        self.custom_function_profile = custom_function_profile
        self._graphs: dict[Path, Graph] = {}
        self._stores: dict[Path, Any] = {}
        self._locks: dict[Path, RLock] = {}

    def graph_for(self, graph_path: Path) -> Graph:
        graph_path = graph_path.resolve()
        graph = self._graphs.get(graph_path)
        if graph is None:
            graph = Graph()
            graph.parse(graph_path, format=_guess_rdflib_format(graph_path))
            self._graphs[graph_path] = graph
        return graph

    def store_for(self, graph_path: Path) -> Any:
        if Store is None:
            raise ImportError("pyoxigraph is required for materialized engine 'oxigraph'")
        graph_path = graph_path.resolve()
        store = self._stores.get(graph_path)
        if store is None:
            store = Store()
            with graph_path.open("rb") as handle:
                store.load(handle, _guess_oxigraph_format(graph_path))
            self._stores[graph_path] = store
        return store

    def lock_for(self, graph_path: Path) -> RLock:
        graph_path = graph_path.resolve()
        lock = self._locks.get(graph_path)
        if lock is None:
            lock = RLock()
            self._locks[graph_path] = lock
        return lock


def _guess_rdflib_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in {".nt", ".ntriples"}:
        return "nt"
    if suffix in {".ttl", ".turtle"}:
        return "turtle"
    if suffix == ".nq":
        return "nquads"
    if suffix == ".trig":
        return "trig"
    if suffix == ".jsonld":
        return "json-ld"
    return None


def _guess_oxigraph_format(path: Path) -> Any:
    if RdfFormat is None:
        raise ImportError("pyoxigraph is required for materialized engine 'oxigraph'")
    suffix = path.suffix.lower()
    if suffix in {".nt", ".ntriples"}:
        return RdfFormat.N_TRIPLES
    if suffix in {".ttl", ".turtle"}:
        return RdfFormat.TURTLE
    if suffix == ".nq":
        return RdfFormat.N_QUADS
    if suffix == ".trig":
        return RdfFormat.TRIG
    if suffix == ".jsonld":
        return RdfFormat.JSON_LD
    raise ValueError(f"unsupported RDF graph suffix for Oxigraph: {path.suffix}")


def _query_result_rows(result: Any, *, max_rows: int) -> list[dict[str, str]]:
    if result.type == "ASK":
        return [{"ASK": "true" if bool(result.askAnswer) else "false"}]

    rows: list[dict[str, str]] = []
    for row in result:
        if len(rows) >= max_rows:
            break
        item: dict[str, str] = {}
        for key, value in row.asdict().items():
            item[str(key)] = "" if value is None else str(value)
        rows.append(item)
    return rows


def _oxigraph_term_to_string(value: Any) -> str:
    if value is None:
        return ""
    text_value = getattr(value, "value", None)
    if text_value is not None:
        return str(text_value)
    return str(value)


def _oxigraph_query_result_rows(result: Any, *, max_rows: int) -> list[dict[str, str]]:
    if QueryBoolean is not None and isinstance(result, QueryBoolean):
        return [{"ASK": "true" if bool(result) else "false"}]

    rows: list[dict[str, str]] = []
    variables = getattr(result, "variables", [])
    for solution in result:
        if len(rows) >= max_rows:
            break
        item: dict[str, str] = {}
        for variable in variables:
            name = str(getattr(variable, "value", str(variable).lstrip("?")))
            item[name] = _oxigraph_term_to_string(solution[variable])
        rows.append(item)
    return rows


def _has_prefix(sparql: str, prefix: str) -> bool:
    return re.search(rf"(?im)^\s*PREFIX\s+{re.escape(prefix)}\s*:", sparql) is not None


def _normalize_sparql_for_graphdb_compat(sparql: str) -> str:
    normalized = sparql
    if re.search(r"\bxsd:[A-Za-z_][\w-]*\s*\(", normalized) and not _has_prefix(normalized, "xsd"):
        normalized = XSD_PREFIX + normalized
    normalized = normalized.replace("?__unbound_sum", "(1 / 0)")
    return normalized


def _term_lexical_value(term: Any) -> str:
    value = getattr(term, "value", None)
    if value is not None:
        return str(value)
    return str(term)


def _parse_graphdb_date(term: Any) -> date:
    text = _term_lexical_value(term)
    if len(text) >= 10:
        text = text[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()


def _graphdb_days_between(start: Any, end: Any) -> Any:
    if Literal is None or NamedNode is None:
        raise ImportError("pyoxigraph is required for GraphDB custom functions")
    delta_days = (_parse_graphdb_date(end) - _parse_graphdb_date(start)).days
    return Literal(str(delta_days), datatype=NamedNode(XSD_INTEGER))


def _custom_functions_for_profile(profile: str) -> dict[Any, Any] | None:
    if profile == "none":
        return None
    if NamedNode is None:
        raise ImportError("pyoxigraph is required for materialized custom functions")
    return {NamedNode(OFN_DAYS_BETWEEN): _graphdb_days_between}


def execute_materialized_sparql(
    sparql: str,
    *,
    graph_path: Path,
    backend: MaterializedSparqlBackend,
    max_rows: int = 1001,
) -> dict[str, Any]:
    try:
        if backend.engine == "oxigraph":
            store = backend.store_for(graph_path)
            query_text = (
                _normalize_sparql_for_graphdb_compat(sparql)
                if backend.custom_function_profile == "graphdb_compat"
                else sparql
            )
            rows = _oxigraph_query_result_rows(
                store.query(
                    query_text,
                    custom_functions=_custom_functions_for_profile(backend.custom_function_profile),
                ),
                max_rows=max_rows,
            )
        else:
            graph = backend.graph_for(graph_path)
            with backend.lock_for(graph_path):
                rows = _query_result_rows(graph.query(sparql), max_rows=max_rows)
    except Exception as exc:
        return summarize_query_result(status="error", error=str(exc))
    return summarize_query_result(
        status="ok",
        rows=rows,
        result_truncated=len(rows) >= max_rows,
    )
