"""Spot x vol scenario grids as nested graph scenarios (SPEC 5, D-71, D-75)."""

from __future__ import annotations

from datetime import date

import pytest

from deskgraph.core.instruments import OptionType
from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.risk import (
    SPOT_SHOCKS,
    VOL_SHIFTS,
    Book,
    Position,
    RiskEngine,
    VanillaTerms,
    spot_vol_grid,
)
from tests.risk.conftest import make_engine


@pytest.fixture(scope="module")
def engine(snapshot: MarketSnapshot, small_book: Book) -> RiskEngine:
    return make_engine(snapshot, small_book)


def test_default_shocks_are_the_agreed_ones() -> None:
    assert SPOT_SHOCKS == (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
    assert VOL_SHIFTS == (-0.10, -0.05, 0.0, 0.05, 0.10)


def test_the_grid_has_one_cell_per_shock_pair_and_zero_at_the_centre(engine: RiskEngine) -> None:
    base = engine.total()
    grid = spot_vol_grid(engine)
    assert grid.base_value == base
    assert len(grid.pnl) == len(SPOT_SHOCKS)
    assert {len(row) for row in grid.pnl} == {len(VOL_SHIFTS)}
    assert grid.cell(0.0, 0.0) == 0.0
    assert engine.total() == base  # scenarios never change the base
    assert all(engine.graph.computes(engine.nodes.samples(p.id)) == 1 for p in engine.book)


@pytest.mark.parametrize(("spot", "vol"), [(-0.10, 0.05), (0.15, -0.10), (0.05, 0.0)])
def test_each_cell_equals_a_fresh_revaluation_at_the_shocked_inputs(
    engine: RiskEngine, snapshot: MarketSnapshot, small_book: Book, spot: float, vol: float
) -> None:
    """An independent check of the nested scenarios: set the inputs on a new engine."""
    grid = spot_vol_grid(engine, (spot,), (vol,))
    fresh = make_engine(snapshot, small_book)
    fresh.graph.set(fresh.nodes.spot("SPY"), snapshot.spot + spot * snapshot.spot)
    fresh.graph.set(fresh.nodes.vol_shift("SPY"), vol)
    assert grid.cell(spot, vol) == pytest.approx(fresh.total() - engine.total(), rel=1e-12)


def test_long_calls_gain_with_spot_and_with_vol(snapshot: MarketSnapshot) -> None:
    expiry = snapshot.slices[2].expiry
    strikes = (700.0, 720.0, 740.0)
    book = Book(
        tuple(
            Position(f"C{i}", "SPY", VanillaTerms(OptionType.CALL, k, expiry), 100.0)
            for i, k in enumerate(strikes)
        )
    )
    grid = spot_vol_grid(make_engine(snapshot, book))
    for row in grid.pnl:
        assert list(row) == sorted(row)
    for j in range(len(VOL_SHIFTS)):
        column = [row[j] for row in grid.pnl]
        assert column == sorted(column)


def test_grid_shocks_are_validated(engine: RiskEngine) -> None:
    with pytest.raises(ValueError, match="spot"):
        spot_vol_grid(engine, (-1.0,), (0.0,))
    with pytest.raises(ValueError, match="empty"):
        spot_vol_grid(engine, (), (0.0,))
    with pytest.raises(KeyError, match=r"0\.3"):
        spot_vol_grid(engine, (0.0,), (0.0,)).cell(0.3, 0.0)


def test_an_unlisted_expiry_reads_the_interpolated_term_structure(
    snapshot: MarketSnapshot,
) -> None:
    terms = VanillaTerms(OptionType.PUT, 700.0, date(2027, 6, 18))
    engine = make_engine(snapshot, Book((Position("P", "SPY", terms, -100.0),)))
    t = engine.instrument("P").expiry
    mkt = engine.market("P")
    assert mkt.forward(t) == pytest.approx(snapshot.forward_at(t), rel=1e-12)
    assert mkt.rate == pytest.approx(snapshot.rate_at(t), rel=1e-12)
