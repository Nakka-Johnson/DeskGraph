"""Test helper: a throwaway Postgres schema with the migrations applied."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from deskgraph.api.postgres import apply_migrations


@contextmanager
def temporary_schema(database_url: str, name: str) -> Iterator[str]:
    """Create schema ``name``, migrate it, yield a conninfo that uses it, then drop it."""
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        raise ValueError(f"unsafe schema name {name!r}")
    schema = sql.Identifier(name)
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    conninfo = make_conninfo(database_url, options=f"-c search_path={name}")
    try:
        apply_migrations(conninfo)
        yield conninfo
    finally:
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))
