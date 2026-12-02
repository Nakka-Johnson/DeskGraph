"""Shared fixtures for the risk tests: the 25 Nov SPY fixture snapshot and a small book."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.core.vol.svi import VolSurface, fit_surface
from deskgraph.data.snapshots import SnapshotStore, build_snapshot
from deskgraph.risk import Book, BookConfig, RiskConfig, RiskEngine, synthetic_book

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DAY = date(2026, 11, 25)
SMALL = BookConfig(seed=11, n_vanilla=40, n_barrier=3, n_autocall=2)
FAST = RiskConfig(n_paths=2_000, seed=5)

_surfaces: dict[str, VolSurface] = {}


def cached_fit(snapshot: MarketSnapshot) -> VolSurface:
    """Fit each snapshot once per test session (a fit takes about a second)."""
    key = snapshot.snapshot_id
    if key not in _surfaces:
        _surfaces[key] = fit_surface(snapshot).surface
    return _surfaces[key]


@pytest.fixture(scope="session")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> MarketSnapshot:
    return build_snapshot(
        "SPY",
        DAY,
        chains_root=FIXTURES / "chains",
        rates_root=FIXTURES / "rates",
        store=SnapshotStore(tmp_path_factory.mktemp("snapshots")),
        fetch_rates=False,
    )


@pytest.fixture(scope="session")
def small_book(snapshot: MarketSnapshot) -> Book:
    return synthetic_book(snapshot, SMALL)


def make_engine(snapshot: MarketSnapshot, book: Book) -> RiskEngine:
    return RiskEngine(book, {snapshot.ticker: snapshot}, FAST, fit=cached_fit)


@pytest.fixture
def engine(snapshot: MarketSnapshot, small_book: Book) -> RiskEngine:
    return make_engine(snapshot, small_book)
