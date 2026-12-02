"""Per-position greeks through graph bumps (SPEC 5, D-73)."""

from __future__ import annotations

import math
from dataclasses import fields, replace

import pytest

from deskgraph.core import black_scholes as bs
from deskgraph.core.greeks import bump_greeks
from deskgraph.core.instruments import European
from deskgraph.core.market import MarketInputs
from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.risk import Book, BookRisk, RiskEngine, book_risk, reference_strike
from tests.risk.conftest import make_engine

GREEKS = ("delta", "gamma", "vega", "theta", "rho")


@pytest.fixture(scope="module")
def engine(snapshot: MarketSnapshot, small_book: Book) -> RiskEngine:
    return make_engine(snapshot, small_book)


@pytest.fixture(scope="module")
def risk(engine: RiskEngine) -> BookRisk:
    return book_risk(engine)


def test_vanilla_greeks_are_the_documented_bumps_of_black_scholes(
    engine: RiskEngine, risk: BookRisk
) -> None:
    """Spot ±1%, vol ±1 point, rate ±1 bp, one day forward: recomputed here by hand."""
    for p in engine.book:
        inst, mkt = engine.instrument(p.id), engine.market(p.id)
        if not isinstance(inst, European):
            continue

        def v(m: MarketInputs = mkt, i: European = inst, q: float = p.quantity) -> float:
            return q * bs.price(i, m)

        h = 0.01 * mkt.spot
        up, down = replace(mkt, spot=mkt.spot + h), replace(mkt, spot=mkt.spot - h)
        vol_up, vol_down = replace(mkt, vol=mkt.vol + 0.01), replace(mkt, vol=mkt.vol - 0.01)
        tau = min(1 / 365, inst.expiry / 2)
        expected = {
            "delta": (v(up) - v(down)) / (2 * h),
            "gamma": (v(up) - 2 * v() + v(down)) / (h * h),
            "vega": (v(vol_up) - v(vol_down)) / (vol_up.vol - vol_down.vol),
            "theta": (v(i=replace(inst, expiry=inst.expiry - tau)) - v()) / tau,
            "rho": (v(replace(mkt, rate=mkt.rate + 1e-4)) - v(replace(mkt, rate=mkt.rate - 1e-4)))
            / 2e-4,
        }
        got = risk.get(p.id)
        assert got.value == pytest.approx(v(), rel=1e-12)
        for name in GREEKS:
            assert getattr(got.greeks, name) == pytest.approx(
                expected[name], rel=1e-7, abs=1e-9 * abs(p.quantity)
            ), (p.id, name)
            assert getattr(got.std_error, name) == 0.0


def test_vanilla_greeks_are_close_to_the_closed_forms(engine: RiskEngine, risk: BookRisk) -> None:
    """An independent check: the bumps agree with Black-Scholes greeks (longer expiries).

    The bumps carry an O(h^2) truncation error, so each greek gets a relative tolerance
    and an absolute floor per unit of underlying.
    """
    tolerance = {"delta": 2e-3, "gamma": 2e-2, "vega": 2e-3, "theta": 2e-2, "rho": 2e-3}
    per_unit = {"delta": 1e-3, "gamma": 1e-5, "vega": 0.05, "theta": 0.5, "rho": 0.05}
    checked = 0
    for p in engine.book:
        inst, mkt = engine.instrument(p.id), engine.market(p.id)
        if not isinstance(inst, European) or inst.expiry < 0.25:
            continue
        exact = bs.greeks(inst, mkt)
        got = risk.get(p.id).greeks
        for name in GREEKS:
            assert getattr(got, name) == pytest.approx(
                p.quantity * getattr(exact, name),
                rel=tolerance[name],
                abs=per_unit[name] * abs(p.quantity),
            ), (p.id, name)
        checked += 1
    assert checked >= 10


def test_exotic_greeks_equal_core_bump_greeks(engine: RiskEngine, risk: BookRisk) -> None:
    """Same bumps and the same seed as core.greeks.bump_greeks, so the same numbers."""
    checked = 0
    for p in engine.book:
        inst, mkt = engine.instrument(p.id), engine.market(p.id)
        if isinstance(inst, European):
            continue
        core = bump_greeks(inst, mkt, engine.config.mc_config(p.id))
        got = risk.get(p.id)
        assert got.value == pytest.approx(p.quantity * core.price.price, rel=1e-12)
        for name in GREEKS:
            assert getattr(got.greeks, name) == pytest.approx(
                p.quantity * getattr(core.value, name), rel=1e-9, abs=1e-9 * abs(p.quantity)
            ), (p.id, name)
            assert getattr(got.std_error, name) == pytest.approx(
                abs(p.quantity) * getattr(core.std_error, name), rel=1e-9, abs=1e-12
            ), (p.id, name)
        checked += 1
    assert checked == 5


def test_book_totals_add_up_and_errors_add_in_quadrature(risk: BookRisk) -> None:
    """Positions use independent seeds, so their standard errors add in quadrature."""
    assert risk.value == pytest.approx(sum(r.value for r in risk.positions))
    for f in fields(risk.greeks):
        name = f.name
        assert getattr(risk.greeks, name) == pytest.approx(
            sum(getattr(r.greeks, name) for r in risk.positions)
        )
        assert getattr(risk.std_error, name) == pytest.approx(
            math.sqrt(sum(getattr(r.std_error, name) ** 2 for r in risk.positions))
        )


def test_each_position_records_its_expiry_and_moneyness(engine: RiskEngine, risk: BookRisk) -> None:
    for p in engine.book:
        r = risk.get(p.id)
        assert r.expiry_years == engine.instrument(p.id).expiry
        assert r.moneyness == pytest.approx(reference_strike(p.terms) / engine.market(p.id).spot)
    with pytest.raises(KeyError, match="nope"):
        risk.get("nope")


def test_greeks_in_a_scenario_use_the_shocked_market_and_leave_the_base(
    engine: RiskEngine, risk: BookRisk
) -> None:
    with engine.scenario(vol=-0.05):
        shocked = book_risk(engine)
    assert shocked.greeks.vega != risk.greeks.vega
    assert shocked.value != risk.value
    assert book_risk(engine) == risk
    assert all(engine.graph.computes(engine.nodes.samples(p.id)) == 1 for p in engine.book)
