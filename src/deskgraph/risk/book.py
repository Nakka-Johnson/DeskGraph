"""Positions, books and the synthetic test book (SPEC 5, D-72).

Contract terms carry calendar dates, not year fractions, so the same position can be
valued on any snapshot: ``instrument(terms, as_of)`` turns them into a core instrument
with ACT/365 year fractions to 16:00 New York (D-62).

Quantities:

- vanillas and barriers: signed units of the underlying (100 per listed contract);
  value = quantity x price per unit.
- autocallables: signed notional in currency; value = quantity x price per unit
  notional. A negative quantity is a note the desk has sold.

The synthetic book (``synthetic_book``) is generated from one snapshot with a seeded
generator, so the same snapshot and seed always give the same book:

- vanillas on listed expiries at least ``min_days`` out, strikes drawn around the
  forward (log-moneyness ~ N(0, 0.12·√T), sd kept within 2% to 25%) and snapped to a
  quoted strike; mostly out of the money (80%); 1 to 50 contracts, long or short;
- barriers on listed expiries at least 30 days out, strike within 5% of the forward:
  down-and-in puts (barrier 75-90% of strike), up-and-out calls (110-130%) and
  down-and-out calls (80-95%); 1 to 20 contracts, long or short;
- autocallables struck at the snapshot's spot, 1 to 3 years, quarterly observations,
  autocall at 100%, coupon 1.5-2.5% a quarter, knock-in 60-70% (daily 80% of the
  time, otherwise at maturity), notional 1 to 10 million, all sold.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise
from typing import assert_never

import numpy as np

from deskgraph.core._validation import as_float, as_int, non_negative, positive, require_enum
from deskgraph.core.instruments import (
    Autocallable,
    Barrier,
    BarrierType,
    European,
    Instrument,
    Monitoring,
    OptionType,
)
from deskgraph.core.snapshot import ExpirySlice, MarketSnapshot
from deskgraph.data.chains import NEW_YORK, year_fraction


@dataclass(frozen=True, slots=True)
class VanillaTerms:
    """A European call or put: strike in currency, expiry date (16:00 New York)."""

    option_type: OptionType
    strike: float
    expiry: date

    def __post_init__(self) -> None:
        require_enum("option_type", self.option_type, OptionType)
        object.__setattr__(self, "strike", positive("strike", self.strike))


@dataclass(frozen=True, slots=True)
class BarrierTerms:
    """A single-barrier option monitored daily: strike and barrier in currency."""

    option_type: OptionType
    strike: float
    expiry: date
    barrier: float
    barrier_type: BarrierType

    def __post_init__(self) -> None:
        require_enum("option_type", self.option_type, OptionType)
        object.__setattr__(self, "strike", positive("strike", self.strike))
        object.__setattr__(self, "barrier", positive("barrier", self.barrier))
        require_enum("barrier_type", self.barrier_type, BarrierType)


@dataclass(frozen=True, slots=True)
class AutocallTerms:
    """An autocallable note with dated observations; levels are fractions of ``initial_spot``.

    See ``core.instruments.Autocallable`` for the payoff (D-10). ``coupon`` is per
    observation period. ``initial_spot`` is the fixing S0 in currency, always set: a
    booked note has been struck.
    """

    expiry: date
    observation_dates: tuple[date, ...]
    autocall_level: float
    coupon: float
    knock_in_level: float
    knock_in_monitoring: Monitoring
    initial_spot: float

    def __post_init__(self) -> None:
        dates = tuple(self.observation_dates)
        if not dates or dates[-1] != self.expiry:
            raise ValueError("the last observation date must be the expiry")
        if any(b <= a for a, b in pairwise(dates)):
            raise ValueError("observation dates must be strictly increasing")
        object.__setattr__(self, "observation_dates", dates)
        autocall = non_negative("autocall_level", self.autocall_level)
        knock_in = non_negative("knock_in_level", self.knock_in_level)
        if knock_in > autocall:
            raise ValueError(f"knock_in_level ({knock_in}) must not exceed autocall_level")
        object.__setattr__(self, "autocall_level", autocall)
        object.__setattr__(self, "knock_in_level", knock_in)
        object.__setattr__(self, "coupon", non_negative("coupon", self.coupon))
        require_enum("knock_in_monitoring", self.knock_in_monitoring, Monitoring)
        object.__setattr__(self, "initial_spot", positive("initial_spot", self.initial_spot))


Terms = VanillaTerms | BarrierTerms | AutocallTerms
"""The contract terms of any position."""


@dataclass(frozen=True, slots=True)
class Position:
    """One trade: an id, the underlying, the terms and a signed quantity (module docstring)."""

    id: str
    ticker: str
    terms: Terms
    quantity: float

    def __post_init__(self) -> None:
        quantity = as_float("quantity", self.quantity)
        if quantity == 0.0:
            raise ValueError(f"quantity must be non-zero, got {quantity}")
        object.__setattr__(self, "quantity", quantity)


@dataclass(frozen=True, slots=True)
class Book:
    """Positions with unique ids, in a fixed order."""

    positions: tuple[Position, ...]

    def __post_init__(self) -> None:
        positions = tuple(self.positions)
        ids = [p.id for p in positions]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate position ids: {dupes}")
        object.__setattr__(self, "positions", positions)

    def __iter__(self) -> Iterator[Position]:
        return iter(self.positions)

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def tickers(self) -> frozenset[str]:
        return frozenset(p.ticker for p in self.positions)


def instrument(terms: Terms, as_of: datetime) -> Instrument:
    """The core instrument for ``terms`` valued at ``as_of``: dates become ACT/365 years.

    Raises ValueError if the expiry (or any observation date) is not after ``as_of``.
    """
    match terms:
        case VanillaTerms():
            return European(terms.option_type, terms.strike, year_fraction(as_of, terms.expiry))
        case BarrierTerms():
            return Barrier(
                terms.option_type,
                terms.strike,
                year_fraction(as_of, terms.expiry),
                terms.barrier,
                terms.barrier_type,
            )
        case AutocallTerms():
            return Autocallable(
                expiry=year_fraction(as_of, terms.expiry),
                observation_times=tuple(year_fraction(as_of, d) for d in terms.observation_dates),
                autocall_level=terms.autocall_level,
                coupon=terms.coupon,
                knock_in_level=terms.knock_in_level,
                knock_in_monitoring=terms.knock_in_monitoring,
                initial_spot=terms.initial_spot,
            )
        case _:
            assert_never(terms)


def reference_strike(terms: Terms) -> float:
    """The strike a position's vol is read at and its strike-ladder bucket is set by.

    The strike for vanillas and barriers; S0 for an autocallable, whose knocked-in
    payoff S_T/S0 is a put struck at S0.
    """
    match terms:
        case VanillaTerms() | BarrierTerms():
            return terms.strike
        case AutocallTerms():
            return terms.initial_spot
        case _:
            assert_never(terms)


# --- the synthetic book ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BookConfig:
    """How many of each product, the seed and the shortest vanilla expiry (days)."""

    seed: int = 2026
    n_vanilla: int = 950
    n_barrier: int = 35
    n_autocall: int = 15
    min_days: int = 7

    def __post_init__(self) -> None:
        for name in ("seed", "n_vanilla", "n_barrier", "n_autocall", "min_days"):
            value = as_int(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
            object.__setattr__(self, name, value)


_BARRIER_KINDS = (
    (OptionType.PUT, BarrierType.DOWN_IN, 0.75, 0.90),
    (OptionType.CALL, BarrierType.UP_OUT, 1.10, 1.30),
    (OptionType.CALL, BarrierType.DOWN_OUT, 0.80, 0.95),
)


def synthetic_book(snapshot: MarketSnapshot, config: BookConfig | None = None) -> Book:
    """A reproducible test book on ``snapshot`` (the mix is in the module docstring)."""
    cfg = config or BookConfig()
    rng = np.random.default_rng(cfg.seed)
    ticker = snapshot.ticker
    positions: list[Position] = []

    listed = [s for s in snapshot.slices if s.expiry_years * 365 >= cfg.min_days]
    if not listed and cfg.n_vanilla:
        raise ValueError(f"no listed expiry at least {cfg.min_days} days out")
    for i in range(cfg.n_vanilla):
        s = listed[int(rng.integers(len(listed)))]
        strike = _quoted_strike(s, rng)
        otm = OptionType.PUT if strike < s.forward else OptionType.CALL
        other = OptionType.CALL if otm is OptionType.PUT else OptionType.PUT
        kind = otm if rng.random() < 0.8 else other
        quantity = 100.0 * int(rng.integers(1, 51)) * _sign(rng)
        positions.append(
            Position(f"V{i:04d}", ticker, VanillaTerms(kind, strike, s.expiry), quantity)
        )

    longer = [s for s in snapshot.slices if s.expiry_years * 365 >= 30]
    if not longer and cfg.n_barrier:
        raise ValueError("no listed expiry at least 30 days out for the barriers")
    for i in range(cfg.n_barrier):
        s = longer[int(rng.integers(len(longer)))]
        option_type, barrier_type, low, high = _BARRIER_KINDS[int(rng.integers(3))]
        strike = float(round(s.forward * rng.uniform(0.95, 1.05)))
        barrier = float(round(strike * rng.uniform(low, high)))
        barrier_terms = BarrierTerms(option_type, strike, s.expiry, barrier, barrier_type)
        quantity = 100.0 * int(rng.integers(1, 21)) * _sign(rng)
        positions.append(Position(f"B{i:04d}", ticker, barrier_terms, quantity))

    trade_date = snapshot.as_of.astimezone(NEW_YORK).date()
    for i in range(cfg.n_autocall):
        years = int(rng.integers(1, 4))
        dates = tuple(_add_months(trade_date, 3 * n) for n in range(1, 4 * years + 1))
        terms = AutocallTerms(
            expiry=dates[-1],
            observation_dates=dates,
            autocall_level=1.0,
            coupon=float(rng.choice([0.015, 0.02, 0.025])),
            knock_in_level=float(rng.choice([0.6, 0.65, 0.7])),
            knock_in_monitoring=Monitoring.DAILY if rng.random() < 0.8 else Monitoring.AT_MATURITY,
            initial_spot=snapshot.spot,
        )
        notional = -1_000_000.0 * int(rng.integers(1, 11))
        positions.append(Position(f"A{i:04d}", ticker, terms, notional))
    return Book(tuple(positions))


def _quoted_strike(s: ExpirySlice, rng: np.random.Generator) -> float:
    sd = min(max(0.12 * math.sqrt(s.expiry_years), 0.02), 0.25)
    target = s.forward * math.exp(rng.normal(0.0, sd))
    strikes = np.asarray(s.strikes)
    return float(strikes[int(np.argmin(np.abs(strikes - target)))])


def _sign(rng: np.random.Generator) -> float:
    return 1.0 if rng.random() < 0.5 else -1.0


def _add_months(d: date, months: int) -> date:
    years, month0 = divmod(d.month - 1 + months, 12)
    year, month = d.year + years, month0 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))
