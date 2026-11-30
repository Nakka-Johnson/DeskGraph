"""Shared API fixtures: a settable clock, fixed engine info, and an app on an in-memory store."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import deskgraph
from deskgraph.api.app import create_app
from deskgraph.api.lineage import EngineInfo
from deskgraph.api.quotes import InMemoryQuoteStore, QuoteStore

ENGINE = EngineInfo(engine_version=deskgraph.__version__, git_sha="0123456789abcdef")
START = datetime(2026, 12, 10, 15, 45, tzinfo=UTC)

MARKET = {"spot": 100.0, "rate": 0.05, "div_yield": 0.01, "vol": 0.2}
EUROPEAN = {"product": "european", "option_type": "call", "strike": 105.0, "expiry": 1.0}
BARRIER = {
    "product": "barrier",
    "option_type": "put",
    "strike": 100.0,
    "expiry": 0.5,
    "barrier": 80.0,
    "barrier_type": "down_in",
}
AUTOCALLABLE = {
    "product": "autocallable",
    "expiry": 1.0,
    "observation_times": [0.25, 0.5, 0.75, 1.0],
    "autocall_level": 1.0,
    "coupon": 0.02,
    "knock_in_level": 0.6,
    "knock_in_monitoring": "daily",
}
FAST_MC = {"n_paths": 2_000, "seed": 7}


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self, now: datetime = START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[QuoteStore]:
    """Each store in turn; Postgres only when ``DESKGRAPH_TEST_DATABASE_URL`` is set.

    Each Postgres test gets its own schema, dropped afterwards (D-32).
    """
    if request.param == "memory":
        yield InMemoryQuoteStore()
        return
    url = os.environ.get("DESKGRAPH_TEST_DATABASE_URL")
    if url is None:
        pytest.skip("set DESKGRAPH_TEST_DATABASE_URL to run the Postgres store tests")
    from deskgraph.api.postgres import PostgresQuoteStore
    from tests.api.pg import temporary_schema

    with temporary_schema(url, f"test_{uuid.uuid4().hex[:12]}") as conninfo:
        yield PostgresQuoteStore(conninfo)


@pytest.fixture
def client(store: QuoteStore, clock: FakeClock) -> Iterator[TestClient]:
    with TestClient(create_app(store=store, clock=clock, engine=ENGINE)) as test_client:
        yield test_client
