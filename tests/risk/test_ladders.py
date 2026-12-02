"""Greeks ladders by expiry and by strike (SPEC 5, D-75)."""

from __future__ import annotations

import math
from dataclasses import fields

import pytest

from deskgraph.core.results import Greeks
from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.risk import (
    EXPIRY_BUCKETS,
    STRIKE_BUCKETS,
    Book,
    BookRisk,
    Bucket,
    PositionRisk,
    book_risk,
    ladder,
)
from tests.risk.conftest import make_engine

ZERO = Greeks(0.0, 0.0, 0.0, 0.0, 0.0)


def position(pid: str, expiry: float, moneyness: float, **greeks: float) -> PositionRisk:
    values = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0} | greeks
    return PositionRisk(pid, 1.0, Greeks(**values), ZERO, expiry, moneyness)


def risk_of(*positions: PositionRisk) -> BookRisk:
    return BookRisk.of(positions)


@pytest.fixture(scope="module")
def risk(snapshot: MarketSnapshot, small_book: Book) -> BookRisk:
    return book_risk(make_engine(snapshot, small_book))


@pytest.mark.parametrize("by", ["expiry", "strike"])
def test_ladder_rows_sum_to_the_book_totals(risk: BookRisk, by: str) -> None:
    """SPEC test: ladder sums."""
    lad = ladder(risk, by)  # type: ignore[arg-type]
    assert sum(r.positions for r in lad.rows) == len(risk.positions)
    assert lad.total.value == pytest.approx(risk.value)
    assert lad.total.delta == pytest.approx(risk.greeks.delta)
    assert lad.total.gamma == pytest.approx(risk.greeks.gamma)
    assert lad.total.vega_per_point == pytest.approx(0.01 * risk.greeks.vega)
    assert lad.total.theta_per_day == pytest.approx(risk.greeks.theta / 365)
    assert lad.total.rho_per_bp == pytest.approx(1e-4 * risk.greeks.rho)
    for f in fields(lad.total):
        if f.name in ("bucket", "positions"):
            continue
        assert sum(getattr(r, f.name) for r in lad.rows) == pytest.approx(
            getattr(lad.total, f.name)
        ), f.name


def test_default_buckets_are_the_agreed_ones() -> None:
    assert [b.label for b in EXPIRY_BUCKETS] == ["≤1M", "1M-3M", "3M-6M", "6M-1Y", "1Y-2Y", ">2Y"]
    assert [b.label for b in STRIKE_BUCKETS] == [
        "<80%",
        "80-90%",
        "90-97.5%",
        "97.5-102.5%",
        "102.5-110%",
        "110-120%",
        ">120%",
    ]


def test_a_bucket_holds_low_exclusive_high_inclusive() -> None:
    one_month = 1 / 12
    lad = ladder(
        risk_of(
            position("a", one_month, 1.0, vega=1.0),
            position("b", math.nextafter(one_month, 1.0), 1.0, vega=10.0),
        ),
        "expiry",
    )
    rows = {r.bucket: r for r in lad.rows}
    assert rows["≤1M"].vega_per_point == pytest.approx(0.01)
    assert rows["1M-3M"].vega_per_point == pytest.approx(0.10)
    assert rows["3M-6M"].positions == 0  # empty buckets are kept, with zeros


def test_strike_ladders_bucket_by_moneyness() -> None:
    lad = ladder(
        risk_of(position("otm-put", 0.5, 0.85, delta=-3.0), position("atm", 0.5, 1.0, delta=5.0)),
        "strike",
    )
    rows = {r.bucket: r for r in lad.rows}
    assert rows["80-90%"].delta == -3.0
    assert rows["97.5-102.5%"].delta == 5.0


def test_custom_buckets_must_be_ordered_and_cover_every_position() -> None:
    buckets = (Bucket("near", 0.0, 0.5), Bucket("far", 0.5, 2.0))
    lad = ladder(risk_of(position("a", 0.3, 1.0), position("b", 1.5, 1.0)), "expiry", buckets)
    assert [r.positions for r in lad.rows] == [1, 1]
    with pytest.raises(ValueError, match="no bucket"):
        ladder(risk_of(position("c", 3.0, 1.0)), "expiry", buckets)
    with pytest.raises(ValueError, match="ordered"):
        ladder(risk_of(), "expiry", (Bucket("x", 0.0, 1.0), Bucket("y", 0.5, 2.0)))
    with pytest.raises(ValueError, match="low"):
        Bucket("bad", 1.0, 1.0)
    with pytest.raises(ValueError, match="by"):
        ladder(risk_of(), "underlying")  # type: ignore[arg-type]
