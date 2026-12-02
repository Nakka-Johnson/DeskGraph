"""The book on the graph: market per position, prices, shocks (SPEC 5, D-73, D-74)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from deskgraph.core import black_scholes as bs
from deskgraph.core import monte_carlo as mc
from deskgraph.core.instruments import European, OptionType
from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.risk import (
    VOL_FLOOR,
    Book,
    Position,
    RiskConfig,
    RiskEngine,
    VanillaTerms,
    reference_strike,
)
from tests.risk.conftest import FAST, cached_fit


def first(engine: RiskEngine, kind: type) -> Position:
    return next(p for p in engine.book if isinstance(engine.instrument(p.id), kind))


def exotics(engine: RiskEngine) -> list[Position]:
    return [p for p in engine.book if not isinstance(engine.instrument(p.id), European)]


def test_a_vanilla_is_black_scholes_on_the_snapshot(
    engine: RiskEngine, snapshot: MarketSnapshot
) -> None:
    """Spot from the snapshot, the parity forward, and the SVI vol at the strike (sticky strike)."""
    surface = cached_fit(snapshot)
    for p in engine.book:
        inst = engine.instrument(p.id)
        if not isinstance(inst, European):
            continue
        mkt = engine.market(p.id)
        t = inst.expiry
        assert mkt.spot == snapshot.spot
        listed = next(s for s in snapshot.slices if abs(s.expiry_years - t) < 1e-12)
        assert mkt.forward(t) == pytest.approx(listed.forward, rel=1e-12)
        assert mkt.discount_factor(t) == pytest.approx(listed.discount_factor, rel=1e-12)
        k = math.log(inst.strike / listed.forward)
        assert mkt.vol == pytest.approx(surface.implied_vol(k, t), rel=1e-12)
        assert engine.value(p.id) == pytest.approx(p.quantity * bs.price(inst, mkt), rel=1e-12)


def test_exotics_are_seeded_monte_carlo_one_seed_per_position(engine: RiskEngine) -> None:
    seeds = set()
    for p in exotics(engine):
        cfg = engine.config.mc_config(p.id)
        assert cfg.n_paths == FAST.n_paths
        assert cfg == RiskConfig(n_paths=FAST.n_paths, seed=FAST.seed).mc_config(p.id)
        seeds.add(cfg.seed)
        expected = mc.price(engine.instrument(p.id), engine.market(p.id), cfg).price
        assert engine.value(p.id) == pytest.approx(p.quantity * expected, rel=1e-12)
    assert len(seeds) == len(exotics(engine)) == 5
    assert RiskConfig(seed=6).mc_config("B0000").seed != RiskConfig(seed=5).mc_config("B0000").seed


def test_the_total_is_the_sum_of_position_values(engine: RiskEngine) -> None:
    assert engine.total() == pytest.approx(sum(engine.value(p.id) for p in engine.book))


def test_a_spot_shock_moves_spot_but_not_vols(engine: RiskEngine, snapshot: MarketSnapshot) -> None:
    """Sticky strike (D-74): each strike keeps its vol when spot moves."""
    p = first(engine, European)
    base = engine.market(p.id)
    base_total = engine.total()
    with engine.scenario(spot=0.05):
        shocked = engine.market(p.id)
        assert shocked.spot == pytest.approx(snapshot.spot * 1.05)
        assert shocked.vol == base.vol
        assert shocked.div_yield == base.div_yield
        assert engine.total() != base_total
    assert engine.market(p.id) == base
    assert engine.total() == base_total


def test_vol_shifts_are_parallel_in_points_with_a_floor(engine: RiskEngine) -> None:
    base = {p.id: engine.market(p.id).vol for p in engine.book}
    with engine.scenario(vol=-0.05):
        for p in engine.book:
            assert engine.market(p.id).vol == pytest.approx(max(base[p.id] - 0.05, VOL_FLOOR))
    with engine.scenario(vol=-5.0):
        assert {engine.market(p.id).vol for p in engine.book} == {VOL_FLOOR}


def test_rate_shifts_keep_dividend_yields_and_elapsed_time_ages_contracts(
    engine: RiskEngine,
) -> None:
    p = first(engine, European)
    base_mkt, base_inst = engine.market(p.id), engine.instrument(p.id)
    assert isinstance(base_inst, European)
    with engine.scenario(rate=0.0001):
        mkt = engine.market(p.id)
        assert mkt.rate == pytest.approx(base_mkt.rate + 0.0001, abs=1e-15)
        assert mkt.div_yield == base_mkt.div_yield
    with engine.scenario(elapsed=1 / 365):
        aged = engine.instrument(p.id)
        assert isinstance(aged, European)
        assert aged.expiry == pytest.approx(base_inst.expiry - 1 / 365)
        assert engine.market(p.id) == base_mkt  # the market is unchanged as time passes


def test_zero_shocks_override_nothing_and_bad_shocks_are_refused(engine: RiskEngine) -> None:
    assert engine.shocks() == {}
    assert engine.shocks(spot=0.0, vol=0.0, rate=0.0, elapsed=0.0) == {}
    assert len(engine.shocks(spot=0.01, vol=0.01)) == 2
    with pytest.raises(ValueError, match="spot"):
        engine.shocks(spot=-1.0)
    with pytest.raises(ValueError, match="elapsed"):
        engine.shocks(elapsed=-0.1)
    with pytest.raises(ValueError, match="QQQ"):
        engine.shocks(spot=0.01, tickers=["QQQ"])


def test_a_scenario_prices_each_position_once_then_serves_its_cache(engine: RiskEngine) -> None:
    engine.total()
    with engine.scenario(spot=0.05) as layer:
        engine.total()
        engine.total()
        counts = [layer.computes(engine.nodes.samples(p.id)) for p in engine.book]
        assert counts == [1] * len(engine.book)


def test_every_ticker_needs_a_snapshot(snapshot: MarketSnapshot) -> None:
    terms = VanillaTerms(OptionType.CALL, 700.0, date(2026, 12, 24))
    book = Book((Position("Q1", "QQQ", terms, 100.0),))
    with pytest.raises(ValueError, match="QQQ"):
        RiskEngine(book, {"SPY": snapshot}, FAST, fit=cached_fit)


def test_reference_strike_feeds_the_vol_of_an_autocallable(
    engine: RiskEngine, snapshot: MarketSnapshot
) -> None:
    """Autocallables read the vol at S0 and maturity (a flat-vol GBM model, D-74)."""
    surface = cached_fit(snapshot)
    for p in exotics(engine):
        inst = engine.instrument(p.id)
        k = reference_strike(p.terms)
        f = snapshot.forward_at(inst.expiry)
        assert engine.market(p.id).vol == pytest.approx(
            surface.implied_vol(math.log(k / f), inst.expiry), rel=1e-12
        )
