"""QuoteStore contract: the in-memory and Postgres stores behave the same (D-32).

The Postgres cases run only when ``DESKGRAPH_TEST_DATABASE_URL`` points at a
database (CI starts one; locally ``docker compose up -d postgres``); the
``store`` fixture in ``conftest.py`` runs each test on both stores.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest

from deskgraph.api.lineage import Lineage
from deskgraph.api.quotes import (
    Approval,
    AuditEvent,
    Quote,
    QuoteRequest,
    QuoteStateError,
    QuoteStatus,
    QuoteStore,
    Role,
    end_of_day,
)
from deskgraph.api.schemas import PriceResult
from tests.api.conftest import EUROPEAN, MARKET, START


def make_quote(key: str = "key-1", price: float = 1.2345678901234567) -> Quote:
    request = QuoteRequest.model_validate(
        {"instrument": EUROPEAN, "market": MARKET, "underlying": "SPY", "notional": 1e6}
    )
    return Quote(
        id=str(uuid.uuid4()),
        status=QuoteStatus.PENDING_APPROVAL,
        idempotency_key=key,
        request_sha256="sha256:" + "0" * 64,
        request=request,
        result=PriceResult(method="black_scholes", price=price, std_error=None),
        lineage=Lineage(
            snapshot_id=request.market.to_core().snapshot_id,
            engine_version="0.1.0",
            git_sha="abc",
            method="black_scholes",
            seed=None,
            n_paths=None,
            created_at=START,
            request_id="r1",
        ),
        created_by="sales-1",
        created_role=Role.SALES,
        created_at=START,
        expires_at=end_of_day(START),
        approval=None,
    )


def event(
    quote: Quote, action: str, actor: str = "sales-1", role: Role | None = Role.SALES
) -> AuditEvent:
    return AuditEvent(
        at=START,
        actor=actor,
        role=role,
        action=action,
        entity=f"quote:{quote.id}",
        payload={"note": action, "nested": {"x": [1, 2.5]}},
        request_id="r1",
    )


def test_add_then_get_round_trips_exactly(store: QuoteStore) -> None:
    quote = make_quote()
    stored, created = store.add(quote, event(quote, "quote.created"))
    assert created
    assert stored == quote
    assert store.get(quote.id) == quote
    assert store.get_by_idempotency_key("key-1") == quote


def test_unknown_ids_return_none(store: QuoteStore) -> None:
    assert store.get(str(uuid.uuid4())) is None
    assert store.get("not-a-uuid") is None
    assert store.get_by_idempotency_key("nope") is None


def test_a_used_idempotency_key_returns_the_first_quote(store: QuoteStore) -> None:
    first = make_quote()
    store.add(first, event(first, "quote.created"))
    second = make_quote(price=9.0)
    stored, created = store.add(second, event(second, "quote.created"))
    assert not created
    assert stored == first
    assert store.get(second.id) is None
    assert len(store.audit_log()) == 1


def test_transition_records_the_decision_and_its_event(store: QuoteStore) -> None:
    quote = make_quote()
    store.add(quote, event(quote, "quote.created"))
    approval = Approval(
        approver="trader-1",
        role=Role.TRADER,
        decision="approved",
        comment=None,
        decided_at=START + timedelta(minutes=1),
    )
    updated = store.transition(
        quote.id, QuoteStatus.APPROVED, approval, event(quote, "quote.approved", "trader-1")
    )
    assert updated.status is QuoteStatus.APPROVED
    assert updated.approval == approval
    assert store.get(quote.id) == updated


def test_only_a_pending_quote_can_change_state(store: QuoteStore) -> None:
    quote = make_quote()
    store.add(quote, event(quote, "quote.created"))
    store.transition(quote.id, QuoteStatus.EXPIRED, None, event(quote, "quote.expired"))
    with pytest.raises(QuoteStateError, match="expired"):
        store.transition(quote.id, QuoteStatus.REJECTED, None, event(quote, "quote.rejected"))
    assert [e.action for e in store.audit_log()] == ["quote.created", "quote.expired"]


def test_audit_log_keeps_order_and_filters_by_entity(store: QuoteStore) -> None:
    a, b = make_quote("a"), make_quote("b")
    store.add(a, event(a, "quote.created"))
    store.add(b, event(b, "quote.created"))
    store.transition(a.id, QuoteStatus.EXPIRED, None, event(a, "quote.expired", "system", None))
    log = store.audit_log()
    assert [(e.entity, e.action) for e in log] == [
        (f"quote:{a.id}", "quote.created"),
        (f"quote:{b.id}", "quote.created"),
        (f"quote:{a.id}", "quote.expired"),
    ]
    assert log[0].payload == {"note": "quote.created", "nested": {"x": [1, 2.5]}}
    assert log[2].role is None
    assert [e.action for e in store.audit_log(entity=f"quote:{b.id}")] == ["quote.created"]
