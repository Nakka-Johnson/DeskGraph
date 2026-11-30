"""Postgres specifics: ordered SQL migrations (D-33) and the append-only audit log.

Skipped unless ``DESKGRAPH_TEST_DATABASE_URL`` is set; the migration file
discovery test runs everywhere.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

from deskgraph.api.postgres import MIGRATIONS_DIR, migration_files

DATABASE_URL = os.environ.get("DESKGRAPH_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(
    DATABASE_URL is None, reason="set DESKGRAPH_TEST_DATABASE_URL to run Postgres tests"
)


def test_migration_files_are_numbered_and_ordered() -> None:
    files = migration_files(MIGRATIONS_DIR)
    assert files, "no migrations found"
    assert files[0].name == "001_quotes.sql"
    versions = [f.name.split("_", 1)[0] for f in files]
    assert versions == sorted(versions)
    assert all(v.isdigit() and len(v) == 3 for v in versions)


@pytest.fixture
def conninfo() -> Iterator[str]:
    assert DATABASE_URL is not None
    from tests.api.pg import temporary_schema

    with temporary_schema(DATABASE_URL, f"test_{uuid.uuid4().hex[:12]}") as info:
        yield info


@needs_db
def test_migrations_apply_once(conninfo: str) -> None:
    import psycopg

    from deskgraph.api.postgres import apply_migrations

    assert apply_migrations(conninfo) == []  # temporary_schema already applied them
    with psycopg.connect(conninfo) as conn:
        rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
    assert [r[0] for r in rows] == [f.name for f in migration_files(MIGRATIONS_DIR)]


@needs_db
@pytest.mark.parametrize("statement", ["UPDATE audit_log SET actor = 'x'", "DELETE FROM audit_log"])
def test_audit_log_is_append_only(conninfo: str, statement: str) -> None:
    import psycopg

    with psycopg.connect(conninfo) as conn:
        conn.execute(
            "INSERT INTO audit_log (at, actor, action, entity, payload, request_id) "
            "VALUES (now(), 'a', 'x.y', 'quote:1', '{}', 'r')"
        )
        conn.commit()
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute(statement)
