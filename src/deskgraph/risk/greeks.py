r"""Per-position greeks through graph bumps (SPEC 5, D-73).

Every greek is a finite difference of revaluations, each revaluation a graph scenario
opened on the active layer (so greeks inside a scenario are greeks of the shocked
market). The bumps are those of ``core.greeks.bump_greeks``:

    delta = [V(S + h) − V(S − h)] / 2h                 h = 1% · S
    gamma = [V(S + h) − 2·V(S) + V(S − h)] / h²
    vega  = [V(σ⁺) − V(σ⁻)] / (σ⁺ − σ⁻)                σ± = σ ± 1 vol point (floored)
    rho   = [V(r + b) − V(r − b)] / 2b                 b = 1 bp
    theta = [V(dates − τ) − V(dates)] / τ              τ = min(1 day, t₁/2)

Units are core units (``core.results.Greeks``), times the position quantity: delta in
units of underlying, vega per 1.00 of vol, theta per year, rho per 1.00 of rate.

Each greek is computed sample by sample and then averaged. Europeans have one exact
sample, so a zero standard error. A Monte Carlo position reuses its seed in every
revaluation (common random numbers), so its greeks and standard errors equal
``bump_greeks`` on the same instrument, market and config. Positions have independent
seeds, so book standard errors add in quadrature.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from deskgraph.core import monte_carlo as mc
from deskgraph.core.greeks import RATE_BUMP, SPOT_BUMP, TIME_BUMP, VOL_BUMP
from deskgraph.core.instruments import Instrument
from deskgraph.core.market import MarketInputs
from deskgraph.core.monte_carlo import FloatArray
from deskgraph.core.results import Greeks
from deskgraph.risk.book import reference_strike
from deskgraph.risk.engine import RiskEngine

_NAMES = ("delta", "gamma", "vega", "theta", "rho")


@dataclass(frozen=True, slots=True)
class PositionRisk:
    """A position's value and greeks, with what the ladders bucket it by.

    Attributes:
        position_id: the position.
        value: quantity x price, currency.
        greeks: quantity x per-unit greeks, core units (module docstring).
        std_error: standard error of each greek, same units (zero in closed form).
        expiry_years: years to expiry, ACT/365.
        moneyness: reference strike / spot (``book.reference_strike``).
    """

    position_id: str
    value: float
    greeks: Greeks
    std_error: Greeks
    expiry_years: float
    moneyness: float


@dataclass(frozen=True, slots=True)
class BookRisk:
    """Every position's risk and the book totals (errors in quadrature)."""

    positions: tuple[PositionRisk, ...]
    value: float
    greeks: Greeks
    std_error: Greeks
    _index: dict[str, int] = field(repr=False, compare=False)

    @classmethod
    def of(cls, positions: Iterable[PositionRisk]) -> BookRisk:
        rows = tuple(positions)

        def total(name: str) -> float:
            return math.fsum(getattr(r.greeks, name) for r in rows)

        def quadrature(name: str) -> float:
            return math.sqrt(math.fsum(getattr(r.std_error, name) ** 2 for r in rows))

        return cls(
            positions=rows,
            value=math.fsum(r.value for r in rows),
            greeks=Greeks(**{n: total(n) for n in _NAMES}),
            std_error=Greeks(**{n: quadrature(n) for n in _NAMES}),
            _index={r.position_id: i for i, r in enumerate(rows)},
        )

    def get(self, position_id: str) -> PositionRisk:
        try:
            return self.positions[self._index[position_id]]
        except KeyError:
            raise KeyError(f"no position {position_id!r} in this risk") from None


@dataclass(frozen=True, slots=True)
class _Revaluation:
    samples: dict[str, FloatArray]
    markets: dict[str, MarketInputs]
    instruments: dict[str, Instrument]


def _revalue(
    engine: RiskEngine,
    *,
    spot: float = 0.0,
    vol: float = 0.0,
    rate: float = 0.0,
    elapsed: float = 0.0,
) -> _Revaluation:
    ids = list(engine.positions)
    with engine.scenario(spot=spot, vol=vol, rate=rate, elapsed=elapsed):
        return _Revaluation(
            samples={i: engine.samples(i) for i in ids},
            markets={i: engine.market(i) for i in ids},
            instruments={i: engine.instrument(i) for i in ids},
        )


def book_risk(engine: RiskEngine) -> BookRisk:
    """Value and greeks of every position, in the engine's active layer."""
    base = _revalue(engine)
    spot_up, spot_down = _revalue(engine, spot=SPOT_BUMP), _revalue(engine, spot=-SPOT_BUMP)
    vol_up, vol_down = _revalue(engine, vol=VOL_BUMP), _revalue(engine, vol=-VOL_BUMP)
    rate_up, rate_down = _revalue(engine, rate=RATE_BUMP), _revalue(engine, rate=-RATE_BUMP)
    aged = _revalue(engine, elapsed=TIME_BUMP)

    rows = []
    for pid, p in engine.positions.items():
        mkt, inst = base.markets[pid], base.instruments[pid]
        v = base.samples[pid]
        h = SPOT_BUMP * mkt.spot
        up, down = spot_up.samples[pid], spot_down.samples[pid]
        dvol = vol_up.markets[pid].vol - vol_down.markets[pid].vol
        tau = inst.expiry - aged.instruments[pid].expiry
        per_sample = {
            "delta": (up - down) / (2 * h),
            "gamma": (up - 2 * v + down) / (h * h),
            "vega": (vol_up.samples[pid] - vol_down.samples[pid]) / dvol,
            "theta": (aged.samples[pid] - v) / tau,
            "rho": (rate_up.samples[pid] - rate_down.samples[pid]) / (2 * RATE_BUMP),
        }
        means, errors = {}, {}
        for name, x in per_sample.items():
            mean, error = _summary(x, engine, pid)
            means[name], errors[name] = p.quantity * mean, abs(p.quantity) * error
        rows.append(
            PositionRisk(
                position_id=pid,
                value=p.quantity * _summary(v, engine, pid)[0],
                greeks=Greeks(**means),
                std_error=Greeks(**errors),
                expiry_years=inst.expiry,
                moneyness=reference_strike(p.terms) / mkt.spot,
            )
        )
    return BookRisk.of(rows)


def _summary(x: FloatArray, engine: RiskEngine, position_id: str) -> tuple[float, float]:
    """Mean and standard error; one sample is a closed form, exact."""
    if x.size == 1:
        return float(x[0]), 0.0
    result = mc.summarise(x, engine.config.mc_config(position_id))
    return result.price, result.std_error
