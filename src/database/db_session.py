"""MySQL session helpers for probe-time compatibility."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from loguru import logger
from sqlalchemy import Connection, Engine, create_engine, text


def create_mysql_compatible_engine(db_url: str) -> Engine:
    """Create a SQLAlchemy engine for VKG database operations."""
    return create_engine(db_url)


def configure_mysql_session(conn: Connection) -> None:
    """Remove ONLY_FULL_GROUP_BY from the current MySQL session when present."""
    if conn.dialect.name != "mysql":
        return

    current_sql_mode = conn.execute(text("SELECT @@SESSION.sql_mode")).scalar_one() or ""
    sql_mode_items = [item.strip() for item in current_sql_mode.split(",") if item.strip()]
    compatible_items = [item for item in sql_mode_items if item.upper() != "ONLY_FULL_GROUP_BY"]
    if compatible_items == sql_mode_items:
        return

    compatible_sql_mode = ",".join(compatible_items)
    conn.execute(
        text("SET SESSION sql_mode = :sql_mode"),
        {"sql_mode": compatible_sql_mode},
    )
    logger.info("当前 MySQL 会话已移除 ONLY_FULL_GROUP_BY")


@contextmanager
def mysql_compatible_connection(db_url: str) -> Iterator[Connection]:
    """Open a connection and apply MySQL compatibility session settings."""
    engine = create_mysql_compatible_engine(db_url)
    try:
        with engine.connect() as conn:
            configure_mysql_session(conn)
            yield conn
    finally:
        engine.dispose()
