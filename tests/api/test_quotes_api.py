"""Quotes over HTTP: lifecycle (D-31), roles, idempotency, human approval and audit."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

from deskgraph.api.quotes import QuoteStore
from tests.api.conftest import AUTOCALLABLE, FAST_MC, MARKET, START, FakeClock

QUOTE = {
    "instrument": AUTOCALLABLE,
    "market": MARKET,
    "mc": FAST_MC,
    "underlying": "SPY",
    "notional": 5_000_000.0,
    "rfq": {"text": "1y autocall on SPY, 60% KI, quarterly, 8% p.a."},
}


def desk(role: str, user: str | None = None, **extra: str) -> dict[str, str]:
    return {"X-Desk-Role": role, "X-Desk-User": user or f"{role}-1", **extra}


def create(
    client: TestClient, key: str = "key-1", body: dict[str, Any] = QUOTE, role: str = "sales"
) -> Any:
    return client.post("/quotes", json=body, headers=desk(role, **{"Idempotency-Key": key}))


def created_id(client: TestClient) -> str:
    response = create(client)
    assert response.status_code == 201, response.text
    quote_id: str = response.json()["id"]
    return quote_id


def decide(
    client: TestClient, quote_id: str, decision: str = "approved", role: str = "trader", **kw: str
) -> Any:
    body: dict[str, Any] = {"decision": decision} | kw
    return client.post(f"/quotes/{quote_id}/approve", json=body, headers=desk(role))


# --- creating ---------------------------------------------------------------------


def test_sales_creates_a_pending_quote_priced_by_the_server(client: TestClient) -> None:
    response = create(client)
    assert response.status_code == 201, response.text
    quote = response.json()
    assert quote["status"] == "pending_approval"
    assert quote["approval"] is None
    assert (quote["created_by"], quote["created_role"]) == ("sales-1", "sales")
    assert quote["request"]["underlying"] == "SPY"

    priced = client.post("/price", json={k: QUOTE[k] for k in ("instrument", "market", "mc")})
    assert quote["result"] == {k: v for k, v in priced.json().items() if k != "lineage"}
    assert quote["lineage"]["snapshot_id"] == priced.json()["lineage"]["snapshot_id"]
    assert quote["lineage"]["seed"] == 7


def test_a_price_in_the_request_is_refused(client: TestClient) -> None:
    """The caller (or the AI) never supplies the number; the server prices every quote."""
    assert create(client, body=QUOTE | {"price": 0.97}).status_code == 422


def test_quote_expires_at_the_end_of_the_utc_day(client: TestClient) -> None:
    quote = create(client).json()
    assert quote["created_at"] == "2026-12-10T15:45:00Z"
    assert quote["expires_at"] == "2026-12-11T00:00:00Z"


@pytest.mark.parametrize("role", ["sales", "structurer"])
def test_creating_roles(client: TestClient, role: str) -> None:
    assert create(client, role=role).status_code == 201


@pytest.mark.parametrize("role", ["trader", "desk_head"])
def test_approving_roles_cannot_create(client: TestClient, role: str) -> None:
    assert create(client, role=role).status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Desk-User": "s1", "Idempotency-Key": "k"},  # no role
        {"X-Desk-Role": "sales", "Idempotency-Key": "k"},  # no user
        {"X-Desk-Role": "sales", "X-Desk-User": "s1"},  # no idempotency key
        {"X-Desk-Role": "intern", "X-Desk-User": "s1", "Idempotency-Key": "k"},
    ],
)
def test_identity_and_idempotency_headers_are_required(
    client: TestClient, headers: dict[str, str]
) -> None:
    assert client.post("/quotes", json=QUOTE, headers=headers).status_code == 422


# --- idempotency ------------------------------------------------------------------


def test_repeating_a_request_returns_the_original_quote(
    client: TestClient, store: QuoteStore
) -> None:
    first = create(client)
    again = create(client)
    assert again.status_code == 200
    assert again.headers["Idempotent-Replayed"] == "true"
    assert again.json() == first.json()
    assert [e.action for e in store.audit_log()] == ["quote.created"]


def test_reusing_a_key_for_a_different_request_is_a_conflict(client: TestClient) -> None:
    create(client)
    response = create(client, body=QUOTE | {"notional": 1_000_000.0})
    assert response.status_code == 409
    assert "Idempotency-Key" in response.json()["detail"]


def test_different_keys_give_different_quotes(client: TestClient) -> None:
    assert create(client, key="a").json()["id"] != create(client, key="b").json()["id"]


# --- reading ----------------------------------------------------------------------


def test_get_quote(client: TestClient) -> None:
    quote_id = created_id(client)
    response = client.get(f"/quotes/{quote_id}", headers=desk("trader"))
    assert response.status_code == 200
    assert response.json()["id"] == quote_id
    assert client.get("/quotes/no-such-quote", headers=desk("trader")).status_code == 404


# --- approval ---------------------------------------------------------------------


@pytest.mark.parametrize("role", ["trader", "desk_head"])
def test_a_human_trader_or_desk_head_approves(
    client: TestClient, store: QuoteStore, clock: FakeClock, role: str
) -> None:
    quote_id = created_id(client)
    clock.advance(timedelta(minutes=5))
    response = decide(client, quote_id, role=role, comment="ok at this level")
    assert response.status_code == 200, response.text
    quote = response.json()
    assert quote["status"] == "approved"
    assert quote["approval"] == {
        "approver": f"{role}-1",
        "role": role,
        "decision": "approved",
        "comment": "ok at this level",
        "decided_at": "2026-12-10T15:50:00Z",
    }
    assert [e.action for e in store.audit_log()] == ["quote.created", "quote.approved"]


def test_reject(client: TestClient) -> None:
    quote_id = created_id(client)
    response = decide(client, quote_id, decision="rejected", role="desk_head", comment="too wide")
    assert response.json()["status"] == "rejected"
    assert response.json()["approval"]["decision"] == "rejected"


@pytest.mark.parametrize("role", ["sales", "structurer"])
def test_creating_roles_cannot_approve(client: TestClient, role: str) -> None:
    assert decide(client, created_id(client), role=role).status_code == 403


def test_the_agent_can_never_approve(client: TestClient, store: QuoteStore) -> None:
    """D-04: approver ids reserved for the AI agent are refused even with an approving role."""
    quote_id = created_id(client)
    response = client.post(
        f"/quotes/{quote_id}/approve",
        json={"decision": "approved"},
        headers=desk("trader", user="agent:trader"),
    )
    assert response.status_code == 403
    assert client.get(f"/quotes/{quote_id}", headers=desk("trader")).json()["status"] == (
        "pending_approval"
    )
    assert [e.action for e in store.audit_log()] == ["quote.created"]


def test_the_agent_may_create_a_pending_quote(client: TestClient) -> None:
    response = client.post(
        "/quotes",
        json=QUOTE,
        headers=desk("sales", user="agent:sales", **{"Idempotency-Key": "k"}),
    )
    assert response.status_code == 201
    assert response.json()["status"] == "pending_approval"


def test_one_decision_per_quote(client: TestClient) -> None:
    quote_id = created_id(client)
    assert decide(client, quote_id).status_code == 200
    second = decide(client, quote_id, decision="rejected", role="desk_head")
    assert second.status_code == 409
    assert "approved" in second.json()["detail"]


def test_deciding_an_unknown_quote_is_404(client: TestClient) -> None:
    assert decide(client, "no-such-quote").status_code == 404


@pytest.mark.parametrize(
    "body", [{"decision": "maybe"}, {}, {"decision": "approved", "comment": "x" * 1001}]
)
def test_invalid_decisions_get_422(client: TestClient, body: dict[str, object]) -> None:
    quote_id = created_id(client)
    response = client.post(f"/quotes/{quote_id}/approve", json=body, headers=desk("trader"))
    assert response.status_code == 422


# --- expiry -----------------------------------------------------------------------


def test_an_unapproved_quote_expires_at_the_end_of_the_day(
    client: TestClient, store: QuoteStore, clock: FakeClock
) -> None:
    quote_id = created_id(client)
    clock.now = datetime(2026, 12, 10, 23, 59, 59, tzinfo=UTC)
    assert client.get(f"/quotes/{quote_id}", headers=desk("trader")).json()["status"] == (
        "pending_approval"
    )
    clock.now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    assert client.get(f"/quotes/{quote_id}", headers=desk("trader")).json()["status"] == "expired"
    response = decide(client, quote_id)
    assert response.status_code == 409
    assert "expired" in response.json()["detail"]
    # The transition is recorded once, by the system, not by whoever read it.
    events = store.audit_log()
    assert [e.action for e in events] == ["quote.created", "quote.expired"]
    assert (events[1].actor, events[1].role) == ("system", None)
    assert events[1].at == datetime(2026, 12, 11, tzinfo=UTC)


# --- audit ------------------------------------------------------------------------


def test_audit_events_carry_actor_entity_payload_and_request_id(
    client: TestClient, store: QuoteStore
) -> None:
    response = client.post(
        "/quotes",
        json=QUOTE,
        headers=desk("sales", **{"Idempotency-Key": "k", "X-Request-ID": "req-7"}),
    )
    quote = response.json()
    (event,) = store.audit_log(entity=f"quote:{quote['id']}")
    assert (event.actor, event.role, event.action) == ("sales-1", "sales", "quote.created")
    assert event.request_id == "req-7"
    assert event.at == START
    assert event.payload["price"] == quote["result"]["price"]
    assert event.payload["idempotency_key"] == "k"
    assert quote["lineage"]["request_id"] == "req-7"


def test_quote_ids_can_come_from_a_given_generator(store: QuoteStore, clock: FakeClock) -> None:
    """Evals make ids deterministic so recorded answers replay against the same quotes."""
    from deskgraph.api.app import create_app
    from tests.api.conftest import ENGINE

    ids = iter(["00000000-0000-4000-8000-000000000001", "00000000-0000-4000-8000-000000000002"])
    app = create_app(store=store, clock=clock, engine=ENGINE, new_id=lambda: next(ids))
    with TestClient(app) as client:
        first = create(client, key="a").json()["id"]
        second = create(client, key="b").json()["id"]
    assert (first, second) == (
        "00000000-0000-4000-8000-000000000001",
        "00000000-0000-4000-8000-000000000002",
    )
