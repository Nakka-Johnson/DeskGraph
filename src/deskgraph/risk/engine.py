r"""The book on the dependency graph: market per position, prices, shocks (SPEC 5).

Graph layout (D-73, D-74):

    inputs    spot(ticker)  vol_shift(ticker)  rate_shift()  elapsed()  snapshot(ticker)
    derived   surface(ticker)      SVI surface fitted to the snapshot
              instrument(id)       terms -> core instrument at the snapshot time,
                                   aged by ``elapsed`` (theta)
              market(id)           MarketInputs for the position (below)
              samples(id)          price samples per unit (closed form: one sample)
              value(id)            quantity x mean of the samples
              total()              sum of the values

Market for a position with reference strike K (``book.reference_strike``) and expiry T:

    S  = spot(ticker)                         shocked by spot scenarios
    r  = r_snap(T) + rate_shift               zero rate from the snapshot's DFs
    q  = q_snap(T)                            from the parity forward at snapshot spot
    σ  = max(σ_SVI(ln(K / F_snap(T)), T) + vol_shift, VOL_FLOOR)

σ reads the surface at the snapshot forward, not at the shocked spot, so a strike keeps
its vol when spot moves: sticky strike. The vol shift is parallel, in decimal vol
(−0.05 = five points down), floored at one vol point. Market lookups use the unaged
expiry, so theta lets time pass with the market unchanged, as core bump greeks do.
Barriers read the vol at their strike and autocallables at S0, both at maturity: the
model is GBM with one flat vol per position (local vol is a stretch goal).

Europeans are priced in closed form; barriers and autocallables by Monte Carlo, each
with its own seed derived from the config seed and the position id, so bumps reuse the
same draws (common random numbers) and positions are independent of each other.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from deskgraph.core import black_scholes as bs
from deskgraph.core import monte_carlo as mc
from deskgraph.core._validation import as_float
from deskgraph.core.greeks import age, first_date
from deskgraph.core.instruments import European, Instrument
from deskgraph.core.market import MarketInputs
from deskgraph.core.monte_carlo import FloatArray, MCConfig
from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.core.vol.svi import VolSurface, fit_surface
from deskgraph.data.chains import year_fraction
from deskgraph.graph import Graph, InputFamily, NodeFamily, NodeKey, Scenario
from deskgraph.risk.book import Book, Position, instrument, reference_strike

VOL_FLOOR = 0.01
"""Lowest vol a shifted position can have: one vol point (decimal per year)."""


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Monte Carlo settings for the book's barriers and autocallables.

    Attributes:
        n_paths: paths per Monte Carlo valuation (antithetic, so even).
        seed: base seed; each position's seed is derived from it and the position id.
        steps_per_year: monitoring steps for daily barriers and knock-ins.
    """

    n_paths: int = 10_000
    seed: int = 0
    steps_per_year: int = 252

    def mc_config(self, position_id: str) -> MCConfig:
        """The position's MC config: seed = first 63 bits of BLAKE2b("<seed>:<id>")."""
        digest = hashlib.blake2b(f"{self.seed}:{position_id}".encode(), digest_size=8).digest()
        seed = int.from_bytes(digest, "big") >> 1
        return MCConfig(self.n_paths, seed, steps_per_year=self.steps_per_year)


def fit_snapshot(snapshot: MarketSnapshot) -> VolSurface:
    """The default surface: SVI per expiry, linear in total variance (D-64)."""
    return fit_surface(snapshot).surface


@dataclass(frozen=True, slots=True)
class Nodes:
    """The engine's node families, for scenarios and recompute counts."""

    spot: InputFamily[float]
    vol_shift: InputFamily[float]
    rate_shift: InputFamily[float]
    elapsed: InputFamily[float]
    snapshot: InputFamily[MarketSnapshot]
    surface: NodeFamily[VolSurface]
    instrument: NodeFamily[Instrument]
    market: NodeFamily[MarketInputs]
    samples: NodeFamily[FloatArray]
    value: NodeFamily[float]
    total: NodeFamily[float]


class RiskEngine:
    """A book priced on the graph from one snapshot per ticker (module docstring)."""

    def __init__(
        self,
        book: Book,
        snapshots: Mapping[str, MarketSnapshot],
        config: RiskConfig | None = None,
        *,
        fit: Callable[[MarketSnapshot], VolSurface] = fit_snapshot,
    ) -> None:
        if missing := sorted(book.tickers - set(snapshots)):
            raise ValueError(f"no snapshot for {missing}")
        self.book = book
        self.config = config or RiskConfig()
        self.positions: dict[str, Position] = {p.id: p for p in book}
        self.graph = g = Graph()
        cfg = self.config

        spot: InputFamily[float] = g.input("spot")
        vol_shift: InputFamily[float] = g.input("vol_shift")
        rate_shift: InputFamily[float] = g.input("rate_shift")
        elapsed: InputFamily[float] = g.input("elapsed")
        snapshot: InputFamily[MarketSnapshot] = g.input("snapshot")
        positions = self.positions

        @g.node
        def surface(ticker: str) -> VolSurface:
            return fit(g.get(snapshot(ticker)))

        @g.node
        def instrument_(position_id: str) -> Instrument:
            p = positions[position_id]
            inst = instrument(p.terms, g.get(snapshot(p.ticker)).as_of)
            tau = g.get(elapsed())
            # As in core bump greeks: never age past half the time to the first date.
            return age(inst, min(tau, 0.5 * first_date(inst))) if tau else inst

        @g.node
        def market(position_id: str) -> MarketInputs:
            p = positions[position_id]
            snap = g.get(snapshot(p.ticker))
            t = year_fraction(snap.as_of, _expiry(p))
            k = math.log(reference_strike(p.terms) / snap.forward_at(t))
            vol = g.get(surface(p.ticker)).implied_vol(k, t) + g.get(vol_shift(p.ticker))
            return MarketInputs(
                spot=g.get(spot(p.ticker)),
                rate=snap.rate_at(t) + g.get(rate_shift()),
                div_yield=snap.dividend_yield_at(t),
                vol=max(vol, VOL_FLOOR),
            )

        @g.node
        def samples(position_id: str) -> FloatArray:
            inst, mkt = g.get(instrument_(position_id)), g.get(market(position_id))
            if isinstance(inst, European):
                return np.array([bs.price(inst, mkt)])
            return mc.price_samples(inst, mkt, cfg.mc_config(position_id))

        @g.node
        def value(position_id: str) -> float:
            return positions[position_id].quantity * float(np.mean(g.get(samples(position_id))))

        @g.node
        def total() -> float:
            return math.fsum(g.get(value(pid)) for pid in positions)

        self.nodes = Nodes(
            spot, vol_shift, rate_shift, elapsed, snapshot,
            surface, instrument_, market, samples, value, total,
        )  # fmt: skip
        for ticker in sorted(book.tickers):
            g.set(snapshot(ticker), snapshots[ticker])
            g.set(spot(ticker), snapshots[ticker].spot)
            g.set(vol_shift(ticker), 0.0)
        g.set(rate_shift(), 0.0)
        g.set(elapsed(), 0.0)

    # --- reads in the active layer ---------------------------------------------------------

    def value(self, position_id: str) -> float:
        """Position value in currency (quantity x price)."""
        return self.graph.get(self.nodes.value(self._known(position_id)))

    def total(self) -> float:
        """Book value in currency."""
        return self.graph.get(self.nodes.total())

    def samples(self, position_id: str) -> FloatArray:
        """Price samples per unit; their mean is the unit price."""
        return self.graph.get(self.nodes.samples(self._known(position_id)))

    def market(self, position_id: str) -> MarketInputs:
        return self.graph.get(self.nodes.market(self._known(position_id)))

    def instrument(self, position_id: str) -> Instrument:
        return self.graph.get(self.nodes.instrument(self._known(position_id)))

    # --- scenarios ------------------------------------------------------------------------

    def shocks(
        self,
        *,
        spot: float = 0.0,
        vol: float = 0.0,
        rate: float = 0.0,
        elapsed: float = 0.0,
        tickers: Iterable[str] | None = None,
    ) -> dict[NodeKey[Any], Any]:
        """Scenario overrides; zero shocks override nothing.

        Args:
            spot: relative spot move, S -> S + spot·S (0.05 = up 5%), > -1.
            vol: parallel vol shift added to every position's vol, decimal (-0.05 = 5 points).
            rate: parallel rate shift, decimal (0.0001 = 1 bp).
            elapsed: calendar time passed with the market unchanged, years, >= 0.
            tickers: the underlyings to shock (spot and vol); default all in the book.
        """
        spot, vol = as_float("spot", spot), as_float("vol", vol)
        rate, elapsed = as_float("rate", rate), as_float("elapsed", elapsed)
        if spot <= -1.0:
            raise ValueError(f"spot shock must be > -1 (a move to zero or below), got {spot}")
        if elapsed < 0.0:
            raise ValueError(f"elapsed must be >= 0, got {elapsed}")
        names = sorted(self.book.tickers if tickers is None else set(tickers))
        if unknown := sorted(set(names) - self.book.tickers):
            raise ValueError(f"tickers not in the book: {unknown}")
        out: dict[NodeKey[Any], Any] = {}
        for t in names:
            if spot:
                out[self.nodes.spot(t)] = _relative(spot)
            if vol:
                out[self.nodes.vol_shift(t)] = _plus(vol)
        if rate:
            out[self.nodes.rate_shift()] = _plus(rate)
        if elapsed:
            out[self.nodes.elapsed()] = _plus(elapsed)
        return out

    @contextmanager
    def scenario(
        self,
        *,
        spot: float = 0.0,
        vol: float = 0.0,
        rate: float = 0.0,
        elapsed: float = 0.0,
        tickers: Iterable[str] | None = None,
    ) -> Iterator[Scenario]:
        """A graph scenario with ``shocks(...)``, relative to the active layer (D-71)."""
        overrides = self.shocks(spot=spot, vol=vol, rate=rate, elapsed=elapsed, tickers=tickers)
        with self.graph.scenario(overrides) as layer:
            yield layer

    def _known(self, position_id: str) -> str:
        if position_id not in self.positions:
            raise KeyError(f"no position {position_id!r} in the book")
        return position_id


def _expiry(p: Position) -> date:
    return p.terms.expiry


def _relative(x: float) -> Callable[[float], float]:
    # S + x·S, written exactly as core bump greeks write S + h with h = x·S.
    return lambda s: s + x * s


def _plus(x: float) -> Callable[[float], float]:
    return lambda v: v + x
