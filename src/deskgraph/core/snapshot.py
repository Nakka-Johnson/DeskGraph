"""MarketSnapshot: one moment's cleaned option market for an underlying (D-11, D-60).

A snapshot holds, per expiry, the forward and discount factor implied by put-call
parity and the implied volatility of every cleaned out-of-the-money quote. It is
the input the SVI fit (M3 step 2) and later the pricers use, replacing the flat
``MarketInputs`` of M1.

Like ``MarketInputs``, a snapshot is immutable and identified by ``snapshot_id``,
a SHA-256 of a canonical JSON form (sorted keys, floats written with ``repr``, the
shortest exact round trip): equal content gives the same id on any machine, and
any change to any number gives a new one. Snapshots are never edited, only
superseded (WHEN_IN_DOUBT rule 6).

Units: spot, forward and strikes in currency; ``expiry_years`` ACT/365; vols
decimal per year; the discount factor is the price today of 1 paid at expiry.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise

from deskgraph.core._validation import positive

_SNAPSHOT_KIND = "MarketSnapshot"
_SNAPSHOT_VERSION = 1  # bump if the canonical form below ever changes
_OPTION_TYPES = frozenset({"call", "put"})


@dataclass(frozen=True, slots=True)
class ExpirySlice:
    """Cleaned quotes for one expiry, strikes strictly increasing.

    Attributes:
        expiry: expiry date (options expire at 16:00 New York).
        expiry_years: time to expiry from the snapshot time, ACT/365, > 0.
        forward: parity-implied forward F, > 0.
        discount_factor: parity-implied DF, > 0.
        strikes: strike per quote, strictly increasing.
        implied_vols: Black-76 implied vol per quote, > 0.
        option_types: "call" or "put" per quote (out of the money: puts below F).
    """

    expiry: date
    expiry_years: float
    forward: float
    discount_factor: float
    strikes: tuple[float, ...]
    implied_vols: tuple[float, ...]
    option_types: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "expiry_years", positive("expiry_years", self.expiry_years))
        object.__setattr__(self, "forward", positive("forward", self.forward))
        object.__setattr__(
            self, "discount_factor", positive("discount_factor", self.discount_factor)
        )
        strikes = tuple(positive(f"strikes[{i}]", k) for i, k in enumerate(self.strikes))
        vols = tuple(positive(f"implied_vols[{i}]", v) for i, v in enumerate(self.implied_vols))
        types = tuple(self.option_types)
        if not len(strikes) == len(vols) == len(types):
            raise ValueError("strikes, implied_vols and option_types must have the same length")
        if any(b <= a for a, b in pairwise(strikes)):
            raise ValueError("strikes must be strictly increasing")
        if bad := [t for t in types if t not in _OPTION_TYPES]:
            raise ValueError(f"option_types must be 'call' or 'put', got {bad}")
        object.__setattr__(self, "strikes", strikes)
        object.__setattr__(self, "implied_vols", vols)
        object.__setattr__(self, "option_types", types)

    @property
    def rate(self) -> float:
        """Continuously compounded rate to expiry, r = −ln(DF)/T, decimal per year."""
        return -math.log(self.discount_factor) / self.expiry_years

    def dividend_yield(self, spot: float) -> float:
        """Implied continuous dividend yield q from F = S·e^{(r−q)T}: q = r − ln(F/S)/T."""
        return self.rate - math.log(self.forward / positive("spot", spot)) / self.expiry_years


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """The cleaned option market for one underlying at one moment.

    Attributes:
        ticker: underlying, e.g. "SPY".
        as_of: when the chain was captured, timezone-aware.
        spot: underlying price read with the chain, > 0.
        slices: one per expiry, expiries strictly increasing.
    """

    ticker: str
    as_of: datetime
    spot: float
    slices: tuple[ExpirySlice, ...]

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        object.__setattr__(self, "spot", positive("spot", self.spot))
        slices = tuple(self.slices)
        if any(b.expiry <= a.expiry for a, b in pairwise(slices)):
            raise ValueError("slice expiries must be strictly increasing")
        object.__setattr__(self, "slices", slices)

    def rate_at(self, t: float) -> float:
        r"""Zero rate to time t (years), continuously compounded, decimal per year.

        Interpolated from the slices' discount factors with −ln DF(t) = r(t)·t linear
        in t between expiries, which keeps the forward rate flat between them; before
        the first expiry and after the last the end slice's zero rate is kept flat.
        """
        return self._total(t, [s.rate * s.expiry_years for s in self._slices()]) / t

    def forward_at(self, t: float) -> float:
        r"""Forward for delivery at time t: F(t) = S·exp(c(t)), with c = ln(F/S).

        The total carry c(t) is interpolated like −ln DF in ``rate_at``: linear in t
        between expiries, flat carry rate c/t outside them. At an expiry it gives
        that slice's parity forward exactly.
        """
        carry = self._total(t, [math.log(s.forward / self.spot) for s in self._slices()])
        return self.spot * math.exp(carry)

    def dividend_yield_at(self, t: float) -> float:
        r"""Implied dividend yield to time t: q(t) = r(t) − ln(F(t)/S)/t, decimal per year."""
        return self.rate_at(t) - math.log(self.forward_at(t) / self.spot) / t

    def _slices(self) -> tuple[ExpirySlice, ...]:
        if not self.slices:
            raise ValueError("a snapshot with no slices has no term structure")
        return self.slices

    def _total(self, t: float, totals: list[float]) -> float:
        """A quantity proportional to t, y(t) = rate·t, interpolated as described above."""
        t = positive("t", t)
        times = [s.expiry_years for s in self.slices]
        if t <= times[0]:
            return totals[0] * t / times[0]
        if t >= times[-1]:
            return totals[-1] * t / times[-1]
        i = next(i for i, ti in enumerate(times) if ti >= t)
        t1, t2, y1, y2 = times[i - 1], times[i], totals[i - 1], totals[i]
        return y1 + (y2 - y1) * (t - t1) / (t2 - t1)

    @property
    def snapshot_id(self) -> str:
        """``"sha256:<64 hex chars>"`` of the canonical JSON form (see the module docstring)."""
        canonical = json.dumps(
            {
                "kind": _SNAPSHOT_KIND,
                "version": _SNAPSHOT_VERSION,
                "ticker": self.ticker,
                "as_of": self.as_of.isoformat(),
                "spot": repr(self.spot),
                "slices": [
                    {
                        "expiry": s.expiry.isoformat(),
                        "expiry_years": repr(s.expiry_years),
                        "forward": repr(s.forward),
                        "discount_factor": repr(s.discount_factor),
                        "strikes": [repr(k) for k in s.strikes],
                        "implied_vols": [repr(v) for v in s.implied_vols],
                        "option_types": list(s.option_types),
                    }
                    for s in self.slices
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
