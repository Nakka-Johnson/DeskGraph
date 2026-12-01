"""Quote lifecycle, roles, idempotency and the audit trail (decisions D-04, D-31).

States::

    PENDING_APPROVAL ──approve (trader, desk_head)──► APPROVED
           │        ──reject  (trader, desk_head)──► REJECTED
           └──────── end of the UTC day ───────────► EXPIRED

Only a pending quote changes state, so every quote gets at most one decision.
Every transition writes an audit event in the same transaction as the change.
Expiry is applied when a pending quote past ``expires_at`` is next read or
decided; the event is recorded by ``system`` at ``expires_at``, whoever read it.

The server prices every quote from its request, so no caller (and no model)
ever supplies the number (D-03). A repeated ``POST /quotes`` with the same
``Idempotency-Key`` returns the original quote; the same key with a different
request is a conflict, never a second quote.

Roles are demo-level (ARCHITECTURE §9): sales and structurers create quotes;
traders and desk heads decide them. User ids starting with ``agent:`` belong to
the AI agent, which may create a pending quote but can never decide one.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from deskgraph.api.lineage import Clock, EngineInfo, Lineage
from deskgraph.api.pricing import lineage_for, price
from deskgraph.api.schemas import PositiveNumber, PriceRequest, PriceResult

AGENT_USER_PREFIX = "agent:"
SYSTEM_ACTOR = "system"


class Role(StrEnum):
    SALES = "sales"
    STRUCTURER = "structurer"
    TRADER = "trader"
    DESK_HEAD = "desk_head"


CREATE_ROLES = frozenset({Role.SALES, Role.STRUCTURER})
DECIDE_ROLES = frozenset({Role.TRADER, Role.DESK_HEAD})


@dataclass(frozen=True, slots=True)
class Actor:
    """Who is calling, from the ``X-Desk-User`` and ``X-Desk-Role`` headers."""

    user: str
    role: Role

    @property
    def is_agent(self) -> bool:
        return self.user.startswith(AGENT_USER_PREFIX)


class QuoteStatus(StrEnum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


Decision = Literal["approved", "rejected"]
Ticker = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9.]{0,9}$", description="e.g. SPY")]


class QuoteRequest(PriceRequest):
    """A pricing request plus the trade details; there is no price field."""

    underlying: Ticker
    notional: PositiveNumber = Field(description="Currency units")
    rfq: dict[str, JsonValue] | None = Field(
        default=None, description="The client request this quote answers, kept for the record"
    )


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approver: str
    role: Role
    decision: Decision
    comment: str | None
    decided_at: datetime


class Quote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    status: QuoteStatus
    idempotency_key: str
    request_sha256: str
    request: QuoteRequest
    result: PriceResult
    lineage: Lineage
    created_by: str
    created_role: Role
    created_at: datetime
    expires_at: datetime
    approval: Approval | None


class AuditEvent(BaseModel):
    """One append-only audit record. ``role`` is None for ``system`` events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    at: datetime
    actor: str
    role: Role | None
    action: str
    entity: str
    payload: dict[str, JsonValue]
    request_id: str
    trace_id: str | None = None


class DecisionRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: Decision
    comment: str | None = Field(default=None, max_length=1000)


class QuoteNotFoundError(LookupError):
    pass


class QuotePermissionError(PermissionError):
    pass


class QuoteStateError(RuntimeError):
    """The quote is no longer pending, so it can't change state."""


class IdempotencyConflictError(RuntimeError):
    pass


def end_of_day(at: datetime) -> datetime:
    """Midnight UTC after ``at``: when a quote created at ``at`` expires."""
    day = at.astimezone(UTC).date() + timedelta(days=1)
    return datetime.combine(day, time(), tzinfo=UTC)


def request_sha256(request: QuoteRequest) -> str:
    """Hash of the request's canonical JSON; tells a retry from a different request."""
    canonical = json.dumps(request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class QuoteStore(Protocol):
    """Persistence for quotes and the audit log; each method is one transaction."""

    def add(self, quote: Quote, event: AuditEvent) -> tuple[Quote, bool]:
        """Store ``quote`` and its event, or return the quote already stored under
        its idempotency key (and store nothing). The flag is True when added."""
        ...

    def get(self, quote_id: str) -> Quote | None: ...

    def get_by_idempotency_key(self, key: str) -> Quote | None: ...

    def transition(
        self, quote_id: str, status: QuoteStatus, approval: Approval | None, event: AuditEvent
    ) -> Quote:
        """Move a pending quote to ``status`` with its event; raise ``QuoteStateError``
        if it isn't pending and ``QuoteNotFoundError`` if it doesn't exist."""
        ...

    def audit_log(self, entity: str | None = None) -> list[AuditEvent]:
        """Events in the order they were written, optionally for one entity."""
        ...


class InMemoryQuoteStore:
    """``QuoteStore`` in process memory, for tests and running without Postgres."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._quotes: dict[str, Quote] = {}
        self._by_key: dict[str, str] = {}
        self._events: list[AuditEvent] = []

    def add(self, quote: Quote, event: AuditEvent) -> tuple[Quote, bool]:
        with self._lock:
            existing = self._by_key.get(quote.idempotency_key)
            if existing is not None:
                return self._quotes[existing], False
            self._quotes[quote.id] = quote
            self._by_key[quote.idempotency_key] = quote.id
            self._events.append(event)
            return quote, True

    def get(self, quote_id: str) -> Quote | None:
        with self._lock:
            return self._quotes.get(quote_id)

    def get_by_idempotency_key(self, key: str) -> Quote | None:
        with self._lock:
            quote_id = self._by_key.get(key)
            return None if quote_id is None else self._quotes[quote_id]

    def transition(
        self, quote_id: str, status: QuoteStatus, approval: Approval | None, event: AuditEvent
    ) -> Quote:
        with self._lock:
            quote = self._quotes.get(quote_id)
            if quote is None:
                raise QuoteNotFoundError(f"no quote {quote_id}")
            if quote.status is not QuoteStatus.PENDING_APPROVAL:
                raise QuoteStateError(not_pending_message(quote_id, quote.status))
            updated = quote.model_copy(update={"status": status, "approval": approval})
            self._quotes[quote_id] = updated
            self._events.append(event)
            return updated

    def audit_log(self, entity: str | None = None) -> list[AuditEvent]:
        with self._lock:
            return [e for e in self._events if entity is None or e.entity == entity]


def not_pending_message(quote_id: str, status: QuoteStatus) -> str:
    return f"quote {quote_id} is {status.value}; only a pending_approval quote can change state"


class QuoteService:
    """The lifecycle rules on top of a ``QuoteStore``."""

    def __init__(
        self,
        store: QuoteStore,
        engine: EngineInfo,
        clock: Clock,
        new_id: Callable[[], str] = lambda: str(uuid.uuid4()),
    ) -> None:
        self._store = store
        self._engine = engine
        self._clock = clock
        self._new_id = new_id

    def create(
        self, request: QuoteRequest, actor: Actor, idempotency_key: str, request_id: str
    ) -> tuple[Quote, bool]:
        """Price and store a pending quote; on a retry, the original. True if created."""
        if actor.role not in CREATE_ROLES:
            raise QuotePermissionError(f"role {actor.role.value} can't create quotes")
        digest = request_sha256(request)
        existing = self._store.get_by_idempotency_key(idempotency_key)
        if existing is not None:
            return self._replay(existing, digest), False

        now = self._clock()
        priced = price(request)
        quote = Quote(
            id=self._new_id(),
            status=QuoteStatus.PENDING_APPROVAL,
            idempotency_key=idempotency_key,
            request_sha256=digest,
            request=request,
            result=priced.result,
            lineage=lineage_for(priced, request, self._engine, request_id=request_id, at=now),
            created_by=actor.user,
            created_role=actor.role,
            created_at=now,
            expires_at=end_of_day(now),
            approval=None,
        )
        payload: dict[str, JsonValue] = {
            "idempotency_key": idempotency_key,
            "underlying": request.underlying,
            "notional": request.notional,
            "method": priced.result.method,
            "price": priced.result.price,
            "snapshot_id": quote.lineage.snapshot_id,
        }
        event = self._event(
            now, actor.user, actor.role, "quote.created", quote.id, payload, request_id
        )
        stored, created = self._store.add(quote, event)
        if not created:  # another request with this key won the race
            return self._replay(stored, digest), False
        return stored, True

    def get(self, quote_id: str, request_id: str) -> Quote:
        """The quote, expired first if it is pending past its expiry."""
        quote = self._store.get(quote_id)
        if quote is None:
            raise QuoteNotFoundError(f"no quote {quote_id}")
        if quote.status is QuoteStatus.PENDING_APPROVAL and self._clock() >= quote.expires_at:
            event = self._event(
                quote.expires_at, SYSTEM_ACTOR, None, "quote.expired", quote_id,
                {"expires_at": quote.expires_at.isoformat()}, request_id,
            )  # fmt: skip
            try:
                return self._store.transition(quote_id, QuoteStatus.EXPIRED, None, event)
            except QuoteStateError:  # decided or expired by a concurrent request
                return self._store.get(quote_id) or quote
        return quote

    def decide(
        self, quote_id: str, decision: DecisionRequest, actor: Actor, request_id: str
    ) -> Quote:
        """Approve or reject a pending quote: humans with a deciding role only."""
        if actor.is_agent:
            raise QuotePermissionError("the AI agent can't approve or reject quotes")
        if actor.role not in DECIDE_ROLES:
            raise QuotePermissionError(f"role {actor.role.value} can't approve or reject quotes")
        quote = self.get(quote_id, request_id)
        if quote.status is not QuoteStatus.PENDING_APPROVAL:
            raise QuoteStateError(not_pending_message(quote_id, quote.status))
        now = self._clock()
        approval = Approval(
            approver=actor.user,
            role=actor.role,
            decision=decision.decision,
            comment=decision.comment,
            decided_at=now,
        )
        status = QuoteStatus(decision.decision)
        event = self._event(
            now, actor.user, actor.role, f"quote.{decision.decision}", quote_id,
            {"decision": decision.decision, "comment": decision.comment}, request_id,
        )  # fmt: skip
        return self._store.transition(quote_id, status, approval, event)

    @staticmethod
    def _replay(quote: Quote, digest: str) -> Quote:
        if quote.request_sha256 != digest:
            raise IdempotencyConflictError(
                f"Idempotency-Key {quote.idempotency_key!r} was already used for a "
                f"different request (quote {quote.id})"
            )
        return quote

    @staticmethod
    def _event(
        at: datetime,
        actor: str,
        role: Role | None,
        action: str,
        quote_id: str,
        payload: dict[str, JsonValue],
        request_id: str,
    ) -> AuditEvent:
        return AuditEvent(
            at=at,
            actor=actor,
            role=role,
            action=action,
            entity=f"quote:{quote_id}",
            payload=payload,
            request_id=request_id,
        )
