"""POST /price: the API returns exactly what core computes, with lineage on every response."""

from __future__ import annotations

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient

from deskgraph.api.quotes import InMemoryQuoteStore
from deskgraph.core import black_scholes as bs
from deskgraph.core import monte_carlo as mc
from deskgraph.core.greeks import bump_greeks
from deskgraph.core.instruments import (
    Autocallable,
    Barrier,
    BarrierType,
    European,
    Monitoring,
    OptionType,
)
from deskgraph.core.market import MarketInputs
from deskgraph.core.monte_carlo import MCConfig
from tests.api.conftest import (
    AUTOCALLABLE,
    BARRIER,
    ENGINE,
    EUROPEAN,
    FAST_MC,
    MARKET,
    START,
)

CORE_MARKET = MarketInputs(100.0, 0.05, 0.01, 0.2)
CORE_EUROPEAN = European(OptionType.CALL, 105.0, 1.0)
CORE_BARRIER = Barrier(OptionType.PUT, 100.0, 0.5, 80.0, BarrierType.DOWN_IN)
CORE_AUTOCALLABLE = Autocallable(1.0, (0.25, 0.5, 0.75, 1.0), 1.0, 0.02, 0.6, Monitoring.DAILY)
CORE_MC = MCConfig(n_paths=2_000, seed=7)


@pytest.fixture
def store() -> InMemoryQuoteStore:
    """Pricing doesn't touch the quote store; one store is enough here."""
    return InMemoryQuoteStore()


def post_price(client: TestClient, **body: Any) -> dict[str, Any]:
    response = client.post("/price", json={"market": MARKET, **body})
    assert response.status_code == 200, response.text
    out: dict[str, Any] = response.json()
    return out


def test_european_defaults_to_black_scholes(client: TestClient) -> None:
    out = post_price(client, instrument=EUROPEAN)
    assert out["method"] == "black_scholes"
    assert out["price"] == bs.price(CORE_EUROPEAN, CORE_MARKET)
    assert out["std_error"] is None
    assert out["greeks"] is None


def test_lineage_on_a_closed_form_price(client: TestClient) -> None:
    lineage = post_price(client, instrument=EUROPEAN)["lineage"]
    assert lineage == {
        "snapshot_id": CORE_MARKET.snapshot_id,
        "engine_version": ENGINE.engine_version,
        "git_sha": ENGINE.git_sha,
        "method": "black_scholes",
        "seed": None,
        "n_paths": None,
        "created_at": START.isoformat().replace("+00:00", "Z"),
        "request_id": lineage["request_id"],
    }
    assert re.fullmatch(r"[0-9a-f]{32}", lineage["request_id"])


def test_request_id_from_the_caller_is_kept_and_echoed(client: TestClient) -> None:
    response = client.post(
        "/price",
        json={"instrument": EUROPEAN, "market": MARKET},
        headers={"X-Request-ID": "req-42"},
    )
    assert response.json()["lineage"]["request_id"] == "req-42"
    assert response.headers["X-Request-ID"] == "req-42"


@pytest.mark.parametrize(
    ("payload", "instrument"),
    [(EUROPEAN, CORE_EUROPEAN), (BARRIER, CORE_BARRIER), (AUTOCALLABLE, CORE_AUTOCALLABLE)],
)
def test_monte_carlo_matches_core_exactly(
    client: TestClient, payload: dict[str, object], instrument: Any
) -> None:
    out = post_price(client, instrument=payload, method="monte_carlo", mc=FAST_MC)
    expected = mc.price(instrument, CORE_MARKET, CORE_MC)
    assert (out["price"], out["std_error"]) == (expected.price, expected.std_error)
    assert out["method"] == "monte_carlo"
    assert (out["lineage"]["seed"], out["lineage"]["n_paths"]) == (7, 2_000)


@pytest.mark.parametrize("payload", [BARRIER, AUTOCALLABLE])
def test_path_dependent_products_default_to_monte_carlo(
    client: TestClient, payload: dict[str, object]
) -> None:
    assert post_price(client, instrument=payload, mc=FAST_MC)["method"] == "monte_carlo"


def test_black_scholes_greeks_match_core(client: TestClient) -> None:
    out = post_price(client, instrument=EUROPEAN, greeks=True)
    g = bs.greeks(CORE_EUROPEAN, CORE_MARKET)
    assert out["greeks"] == {
        "delta": g.delta,
        "gamma": g.gamma,
        "vega": g.vega,
        "theta": g.theta,
        "rho": g.rho,
    }
    assert out["greeks_std_error"] is None


def test_bump_greeks_come_with_standard_errors_and_leave_the_price_unchanged(
    client: TestClient,
) -> None:
    plain = post_price(client, instrument=AUTOCALLABLE, mc=FAST_MC)
    out = post_price(client, instrument=AUTOCALLABLE, mc=FAST_MC, greeks=True)
    expected = bump_greeks(CORE_AUTOCALLABLE, CORE_MARKET, CORE_MC)
    assert out["greeks"]["delta"] == expected.value.delta
    assert out["greeks_std_error"]["gamma"] == expected.std_error.gamma
    assert (out["price"], out["std_error"]) == (plain["price"], plain["std_error"])


def test_a_response_is_reproduced_from_its_lineage(client: TestClient) -> None:
    """SPEC component 6: re-running with the lineage's seed and paths gives the same number."""
    first = post_price(client, instrument=BARRIER, mc=FAST_MC)
    lineage = first["lineage"]
    assert lineage["snapshot_id"] == CORE_MARKET.snapshot_id  # the inputs it names
    again = post_price(
        client,
        instrument=BARRIER,
        method=lineage["method"],
        mc={"n_paths": lineage["n_paths"], "seed": lineage["seed"]},
    )
    assert (again["price"], again["std_error"]) == (first["price"], first["std_error"])


@pytest.mark.parametrize(
    "body",
    [
        {"instrument": EUROPEAN},  # no market
        {"instrument": EUROPEAN | {"strike": 0}, "market": MARKET},
        {"instrument": BARRIER, "market": MARKET, "method": "black_scholes"},
        {"instrument": EUROPEAN, "market": MARKET, "mc": {"n_paths": 3}},
    ],
)
def test_invalid_requests_get_422(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/price", json=body).status_code == 422


def test_openapi_docs_are_generated(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/price", "/quotes", "/quotes/{quote_id}", "/quotes/{quote_id}/approve"} <= set(paths)
