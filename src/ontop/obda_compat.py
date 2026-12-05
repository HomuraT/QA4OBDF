"""OBDA compatibility rewrites for DuckDB-backed Ontop endpoints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import duckdb


@dataclass(frozen=True)
class SqlToken:
    kind: str
    text: str


@dataclass(frozen=True)
class DuckdbTables:
    qualified: dict[tuple[str, str], tuple[str, str]]
    unqualified: dict[str, str]


ACADEMIC_BASE = "http://example.org/academic_paper_fusion"
INCOMPLETE_ACADEMIC_TARGET_REWRITES = {
    f"<{ACADEMIC_BASE}#recordFor> <{ACADEMIC_BASE}/paper/{{paper_key}}> .": (
        f"<{ACADEMIC_BASE}/paper-record/{{record_source}}/{{source_paper_id}}> "
        f"<{ACADEMIC_BASE}#recordFor> <{ACADEMIC_BASE}/paper/{{paper_key}}> ."
    ),
    f"<{ACADEMIC_BASE}#hasVenue> <{ACADEMIC_BASE}/venue/{{venue_key}}> .": (
        f"<{ACADEMIC_BASE}/paper/{{paper_key}}> "
        f"<{ACADEMIC_BASE}#hasVenue> <{ACADEMIC_BASE}/venue/{{venue_key}}> ."
    ),
    f"<{ACADEMIC_BASE}#cites> <{ACADEMIC_BASE}/paper/{{cited_paper_key}}> .": (
        f"<{ACADEMIC_BASE}/paper/{{citing_paper_key}}> "
        f"<{ACADEMIC_BASE}#cites> <{ACADEMIC_BASE}/paper/{{cited_paper_key}}> ."
    ),
    f"<{ACADEMIC_BASE}#isCitedBy> <{ACADEMIC_BASE}/paper/{{citing_paper_key}}> .": (
        f"<{ACADEMIC_BASE}/paper/{{cited_paper_key}}> "
        f"<{ACADEMIC_BASE}#isCitedBy> <{ACADEMIC_BASE}/paper/{{citing_paper_key}}> ."
    ),
}


def quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def identifier_name(token: SqlToken) -> str | None:
    if token.kind == "word":
        return token.text
    if token.kind == "quoted_identifier":
        return token.text[1:-1].replace('""', '"')
    return None


def tokenize_sql(sql: str) -> list[SqlToken]:
    tokens: list[SqlToken] = []
    index = 0
    while index < len(sql):
        char = sql[index]
        if char.isspace():
            start = index
            while index < len(sql) and sql[index].isspace():
                index += 1
            tokens.append(SqlToken("space", sql[start:index]))
        elif char == "'":
            start = index
            index += 1
            while index < len(sql):
                if sql[index] == "'" and index + 1 < len(sql) and sql[index + 1] == "'":
                    index += 2
                    continue
                if sql[index] == "'":
                    index += 1
                    break
                index += 1
            tokens.append(SqlToken("string", sql[start:index]))
        elif char == '"':
            start = index
            index += 1
            while index < len(sql):
                if sql[index] == '"' and index + 1 < len(sql) and sql[index + 1] == '"':
                    index += 2
                    continue
                if sql[index] == '"':
                    index += 1
                    break
                index += 1
            tokens.append(SqlToken("quoted_identifier", sql[start:index]))
        elif char.isalpha() or char == "_":
            start = index
            index += 1
            while index < len(sql) and (sql[index].isalnum() or sql[index] == "_"):
                index += 1
            tokens.append(SqlToken("word", sql[start:index]))
        else:
            tokens.append(SqlToken("punctuation", char))
            index += 1
    return tokens


def next_non_space(tokens: list[SqlToken], index: int) -> int | None:
    cursor = index
    while cursor < len(tokens):
        if tokens[cursor].kind != "space":
            return cursor
        cursor += 1
    return None


def load_duckdb_tables(db_path: Path) -> DuckdbTables:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute(
            "SELECT table_schema, table_name "
            "FROM information_schema.tables "
            "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') "
            "AND table_type IN ('BASE TABLE', 'VIEW')"
        ).fetchall()
    finally:
        con.close()

    qualified: dict[tuple[str, str], tuple[str, str]] = {}
    table_counts: dict[str, int] = {}
    table_actual: dict[str, str] = {}
    for schema, table in rows:
        schema_text = str(schema)
        table_text = str(table)
        qualified[(schema_text.lower(), table_text.lower())] = (schema_text, table_text)
        table_key = table_text.lower()
        table_counts[table_key] = table_counts.get(table_key, 0) + 1
        table_actual[table_key] = table_text
    unqualified = {name: table_actual[name] for name, count in table_counts.items() if count == 1}
    return DuckdbTables(qualified=qualified, unqualified=unqualified)


def resolve_table_reference(schema: str | None, table: str, tables: DuckdbTables) -> str | None:
    if schema is not None:
        actual = tables.qualified.get((schema.lower(), table.lower()))
        if actual is None:
            return None
        actual_schema, actual_table = actual
        return f"{quote_identifier(actual_schema)}.{quote_identifier(actual_table)}"
    actual_table = tables.unqualified.get(table.lower())
    if actual_table is None:
        return None
    return quote_identifier(actual_table)


def rewrite_source_sql_table_case(sql: str, tables: DuckdbTables) -> str:
    tokens = tokenize_sql(sql)
    rewritten: list[str] = []
    index = 0
    in_from_list = False
    expect_table = False
    terminators = {"WHERE", "GROUP", "ORDER", "LIMIT", "HAVING", "UNION", "EXCEPT", "INTERSECT"}
    while index < len(tokens):
        token = tokens[index]
        upper_text = token.text.upper() if token.kind == "word" else ""
        if token.kind == "word" and upper_text in terminators:
            in_from_list = False
            expect_table = False

        if expect_table:
            if token.kind == "space":
                rewritten.append(token.text)
                index += 1
                continue
            if token.text == "(":
                rewritten.append(token.text)
                expect_table = False
                index += 1
                continue
            table_name = identifier_name(token)
            if table_name is not None:
                dot_index = next_non_space(tokens, index + 1)
                table_index = (
                    next_non_space(tokens, dot_index + 1)
                    if dot_index is not None and tokens[dot_index].text == "."
                    else None
                )
                if dot_index is not None and table_index is not None and tokens[dot_index].text == ".":
                    qualified_table = identifier_name(tokens[table_index])
                    if qualified_table is not None:
                        replacement = resolve_table_reference(table_name, qualified_table, tables)
                        if replacement is not None:
                            rewritten.append(replacement)
                            index = table_index + 1
                            expect_table = False
                            continue
                replacement = resolve_table_reference(None, table_name, tables)
                if replacement is not None:
                    rewritten.append(replacement)
                    index += 1
                    expect_table = False
                    continue
            expect_table = False

        lhs_name = identifier_name(token)
        dot_index = next_non_space(tokens, index + 1) if lhs_name is not None else None
        rhs_index = (
            next_non_space(tokens, dot_index + 1)
            if dot_index is not None and tokens[dot_index].text == "."
            else None
        )
        if lhs_name is not None and dot_index is not None and rhs_index is not None and tokens[dot_index].text == ".":
            rhs_name = identifier_name(tokens[rhs_index])
            if rhs_name is not None:
                qualified = resolve_table_reference(lhs_name, rhs_name, tables)
                if qualified is not None:
                    rewritten.append(qualified)
                    index = rhs_index + 1
                    continue
                qualifier = resolve_table_reference(None, lhs_name, tables)
                if qualifier is not None:
                    rewritten.append(qualifier)
                    index += 1
                    continue

        rewritten.append(token.text)
        if token.kind == "word" and upper_text in {"FROM", "JOIN"}:
            in_from_list = True
            expect_table = True
        elif token.text == "," and in_from_list:
            expect_table = True
        index += 1
    return "".join(rewritten)


def source_prefix_and_sql(line: str) -> tuple[str, str] | None:
    match = re.match(r"^(\s*source\s+)(.*)$", line, flags=re.IGNORECASE)
    if match is None:
        return None
    return match.group(1), match.group(2)


def collapse_multiline_obda_sources(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    source_prefix: str | None = None
    source_parts: list[str] = []

    def flush_source() -> None:
        nonlocal source_prefix, source_parts
        if source_prefix is not None:
            output.append(source_prefix + " ".join(part.strip() for part in source_parts if part.strip()))
            source_prefix = None
            source_parts = []

    for line in lines:
        parsed_source = source_prefix_and_sql(line)
        stripped = line.strip()
        starts_new_field = bool(re.match(r"^(mappingId|target|source)\s+", stripped, flags=re.IGNORECASE))
        starts_section = stripped.startswith("[") or stripped == "]]"
        if source_prefix is not None and (not stripped or starts_new_field or starts_section):
            flush_source()
            output.append(line)
            continue
        if source_prefix is not None:
            source_parts.append(line)
            continue
        if parsed_source is not None:
            source_prefix, sql = parsed_source
            source_parts = [sql]
        else:
            output.append(line)
    flush_source()
    return "\n".join(output) + ("\n" if text.endswith("\n") else "")


def rewrite_target_for_ontop(line: str) -> str:
    match = re.match(r"^(\s*target\s+)(.*)$", line, flags=re.IGNORECASE)
    if match is None:
        return line
    prefix = match.group(1)
    target = match.group(2).strip()
    return prefix + INCOMPLETE_ACADEMIC_TARGET_REWRITES.get(target, target)


def rewrite_obda_for_ontop_duckdb(text: str, *, db_path: Path | None) -> str:
    tables = load_duckdb_tables(db_path) if db_path is not None else None
    collapsed = collapse_multiline_obda_sources(text)
    output: list[str] = []
    for line in collapsed.splitlines():
        parsed = source_prefix_and_sql(line)
        if parsed is None:
            output.append(rewrite_target_for_ontop(line))
            continue
        prefix, sql = parsed
        if tables is not None:
            sql = rewrite_source_sql_table_case(sql, tables)
        output.append(prefix + sql)
    return "\n".join(output) + ("\n" if collapsed.endswith("\n") else "")
