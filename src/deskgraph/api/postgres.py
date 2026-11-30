"""``QuoteStore`` on Postgres, and plain ordered SQL migrations (decision D-33).

Migrations are the files ``sql/NNN_name.sql``, applied in order, each once, in
its own transaction; ``schema_migrations`` records which have run. An advisory
lock stops two processes migrating at the same time.

Each store method opens a connection and runs one transaction, so a quote, its
approval and its audit event are written together or not at all. Quotes keep
the request, result and lineage as JSONB (Pydantic's JSON form, which
round-trips floats exactly) next to the columns that are queried.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb

from deskgraph.api.quotes import (
    Approval,
    AuditEvent,
    Quote,
    QuoteNotFoundError,
    QuoteStateError,
    QuoteStatus,
    not_pending_message,
)

MIGRATIONS_DIR = Path(__file__).parent / "sql"
_MIGRATION_LOCK = 0x6465736B  # arbitrary advisory-lock id ("desk")

_QUOTE_COLUMNS = (
    "q.id, q.status, q.idempotency_key, q.request_sha256, q.request, q.result, q.lineage, "
    "q.created_by, q.created_role, q.created_at, q.expires_at, "
    "a.approver, a.role AS approval_role, a.decision, a.comment, a.decided_at"
)


def migration_files(directory: Path) -> list[Path]:
    """``NNN_*.sql`` files in version order."""
    return sorted(p for p in directory.glob("[0-9][0-9][0-9]_*.sql"))


def apply_migrations(conninfo: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply the migrations not yet recorded; return the names applied now."""
    applied_now: list[str] = []
    # Autocommit: each migration below gets its own explicit transaction.
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK,))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
            for path in migration_files(directory):
                if path.name in done:
                    continue
                with conn.transaction():
                    conn.execute(path.read_bytes())  # bytes: a whole file, no parameters
                    conn.execute(
                        "INSERT INTO schema_migrations (version) VALUES (%s)", (path.name,)
                    )
                applied_now.append(path.name)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_LOCK,))
    return applied_now


class PostgresQuoteStore:
    """``QuoteStore`` backed by the tables in ``sql/001_quotes.sql``."""

    def __init__(self, conninfo: str) -> None:
        self._conninfo = conninfo

    @classmethod
    def connect(cls, conninfo: str) -> PostgresQuoteStore:
        """A store on a database brought up to date with the migrations."""
        apply_migrations(conninfo)
        return cls(conninfo)

    def _connection(self) -> psycopg.Connection[DictRow]:
        return psycopg.connect(self._conninfo, row_factory=dict_row)

    def add(self, quote: Quote, event: AuditEvent) -> tuple[Quote, bool]:
        with self._connection() as conn:
            row = conn.execute(
                "INSERT INTO quotes (id, idempotency_key, request_sha256, status, underlying, "
                "notional, price, request, result, lineage, created_by, created_role, "
                "created_at, expires_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (idempotency_key) DO NOTHING RETURNING id",
                (
                    quote.id,
                    quote.idempotency_key,
                    quote.request_sha256,
                    quote.status.value,
                    quote.request.underlying,
                    quote.request.notional,
                    quote.result.price,
                    Jsonb(quote.request.model_dump(mode="json")),
                    Jsonb(quote.result.model_dump(mode="json")),
                    Jsonb(quote.lineage.model_dump(mode="json")),
                    quote.created_by,
                    quote.created_role.value,
                    quote.created_at,
                    quote.expires_at,
                ),
            ).fetchone()
            if row is None:
                existing = self._select(conn, "q.idempotency_key = %s", quote.idempotency_key)
                if existing is None:  # pragma: no cover - the conflicting row exists
                    raise RuntimeError("idempotency conflict without a stored quote")
                return existing, False
            _insert_event(conn, event)
        return quote, True

    def get(self, quote_id: str) -> Quote | None:
        if not _is_uuid(quote_id):
            return None
        with self._connection() as conn:
            return self._select(conn, "q.id = %s", quote_id)

    def get_by_idempotency_key(self, key: str) -> Quote | None:
        with self._connection() as conn:
            return self._select(conn, "q.idempotency_key = %s", key)

    def transition(
        self, quote_id: str, status: QuoteStatus, approval: Approval | None, event: AuditEvent
    ) -> Quote:
        if not _is_uuid(quote_id):
            raise QuoteNotFoundError(f"no quote {quote_id}")
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE quotes SET status = %s WHERE id = %s AND status = %s RETURNING id",
                (status.value, quote_id, QuoteStatus.PENDING_APPROVAL.value),
            ).fetchone()
            if updated is None:
                current = conn.execute(
                    "SELECT status FROM quotes WHERE id = %s", (quote_id,)
                ).fetchone()
                if current is None:
                    raise QuoteNotFoundError(f"no quote {quote_id}")
                raise QuoteStateError(not_pending_message(quote_id, QuoteStatus(current["status"])))
            if approval is not None:
                conn.execute(
                    "INSERT INTO approvals (quote_id, approver, role, decision, comment, "
                    "decided_at) VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        quote_id,
                        approval.approver,
                        approval.role.value,
                        approval.decision,
                        approval.comment,
                        approval.decided_at,
                    ),
                )
            _insert_event(conn, event)
            quote = self._select(conn, "q.id = %s", quote_id)
        if quote is None:  # pragma: no cover - updated in this transaction
            raise QuoteNotFoundError(f"no quote {quote_id}")
        return quote

    def audit_log(self, entity: str | None = None) -> list[AuditEvent]:
        with self._connection() as conn:
            if entity is None:
                rows = conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_log WHERE entity = %s ORDER BY id", (entity,)
                ).fetchall()
        return [
            AuditEvent(
                at=r["at"],
                actor=r["actor"],
                role=r["role"],
                action=r["action"],
                entity=r["entity"],
                payload=r["payload"],
                request_id=r["request_id"],
                trace_id=r["trace_id"],
            )
            for r in rows
        ]

    @staticmethod
    def _select(conn: psycopg.Connection[DictRow], where: str, value: str) -> Quote | None:
        # ``where`` is one of the fixed conditions above, never user input.
        query = (
            f"SELECT {_QUOTE_COLUMNS} FROM quotes q "
            f"LEFT JOIN approvals a ON a.quote_id = q.id WHERE {where}"
        )
        row = conn.execute(query.encode(), (value,)).fetchone()
        return None if row is None else _quote(row)


def _quote(row: dict[str, Any]) -> Quote:
    approval = None
    if row["decision"] is not None:
        approval = {
            "approver": row["approver"],
            "role": row["approval_role"],
            "decision": row["decision"],
            "comment": row["comment"],
            "decided_at": row["decided_at"],
        }
    return Quote.model_validate(
        {
            "id": str(row["id"]),
            "status": row["status"],
            "idempotency_key": row["idempotency_key"],
            "request_sha256": row["request_sha256"],
            "request": row["request"],
            "result": row["result"],
            "lineage": row["lineage"],
            "created_by": row["created_by"],
            "created_role": row["created_role"],
            "created_at": row["created_at"],
            "expires_at": row["expires_at"],
            "approval": approval,
        }
    )


def _insert_event(conn: psycopg.Connection[DictRow], event: AuditEvent) -> None:
    conn.execute(
        "INSERT INTO audit_log (at, actor, role, action, entity, payload, request_id, trace_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (
            event.at,
            event.actor,
            None if event.role is None else event.role.value,
            event.action,
            event.entity,
            Jsonb(event.payload),
            event.request_id,
            event.trace_id,
        ),
    )


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True
