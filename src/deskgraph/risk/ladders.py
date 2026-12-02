"""Greeks ladders by expiry and by strike (SPEC 5, D-75).

A ladder sums position risk into buckets. A bucket holds low < x <= high, where x is
years to expiry (``by="expiry"``) or reference strike over spot (``by="strike"``).
Buckets must be ordered and must not overlap; a position outside every bucket is an
error, not a silent drop, so the rows always sum to the book.

Rows are in desk units: delta in units of underlying, gamma per 1.00 of spot, vega per
vol point, theta per calendar day, rho per basis point. Empty buckets are kept, with
zeros, so ladders from different days line up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from deskgraph.risk.greeks import BookRisk, PositionRisk

type LadderBy = Literal["expiry", "strike"]

_INF = math.inf
_MONTH = 1 / 12


@dataclass(frozen=True, slots=True)
class Bucket:
    """Holds low < x <= high (module docstring)."""

    label: str
    low: float
    high: float

    def __post_init__(self) -> None:
        low, high = float(self.low), float(self.high)  # infinite ends are allowed
        if math.isnan(low) or math.isnan(high) or not low < high:
            raise ValueError(f"bucket {self.label!r}: low ({low}) must be below high ({high})")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def holds(self, x: float) -> bool:
        return self.low < x <= self.high


EXPIRY_BUCKETS: tuple[Bucket, ...] = (
    Bucket("≤1M", -_INF, _MONTH),
    Bucket("1M-3M", _MONTH, 3 * _MONTH),
    Bucket("3M-6M", 3 * _MONTH, 6 * _MONTH),
    Bucket("6M-1Y", 6 * _MONTH, 1.0),
    Bucket("1Y-2Y", 1.0, 2.0),
    Bucket(">2Y", 2.0, _INF),
)
"""Years to expiry."""

STRIKE_BUCKETS: tuple[Bucket, ...] = (
    Bucket("<80%", -_INF, 0.80),
    Bucket("80-90%", 0.80, 0.90),
    Bucket("90-97.5%", 0.90, 0.975),
    Bucket("97.5-102.5%", 0.975, 1.025),
    Bucket("102.5-110%", 1.025, 1.10),
    Bucket("110-120%", 1.10, 1.20),
    Bucket(">120%", 1.20, _INF),
)
"""Reference strike over spot."""


@dataclass(frozen=True, slots=True)
class LadderRow:
    """One bucket's totals, desk units (module docstring)."""

    bucket: str
    positions: int
    value: float
    delta: float
    gamma: float
    vega_per_point: float
    theta_per_day: float
    rho_per_bp: float


@dataclass(frozen=True, slots=True)
class Ladder:
    """Rows in bucket order and their total."""

    by: LadderBy
    rows: tuple[LadderRow, ...]
    total: LadderRow


def ladder(risk: BookRisk, by: LadderBy, buckets: tuple[Bucket, ...] | None = None) -> Ladder:
    """Sum ``risk`` into buckets by expiry or by strike (module docstring)."""
    if by not in ("expiry", "strike"):
        raise ValueError(f"by must be 'expiry' or 'strike', got {by!r}")
    chosen = (
        buckets if buckets is not None else (EXPIRY_BUCKETS if by == "expiry" else STRIKE_BUCKETS)
    )
    if any(b.low < a.high for a, b in pairwise(chosen)):
        raise ValueError("buckets must be ordered and must not overlap")
    members: list[list[PositionRisk]] = [[] for _ in chosen]
    for r in risk.positions:
        x = r.expiry_years if by == "expiry" else r.moneyness
        i = next((i for i, b in enumerate(chosen) if b.holds(x)), None)
        if i is None:
            raise ValueError(f"no bucket holds position {r.position_id!r} ({by} {x:.6g})")
        members[i].append(r)
    rows = tuple(_row(b.label, m) for b, m in zip(chosen, members, strict=True))
    return Ladder(by, rows, _row("total", list(risk.positions)))


def _row(label: str, rows: list[PositionRisk]) -> LadderRow:
    def total(name: str) -> float:
        return math.fsum(getattr(r.greeks, name) for r in rows)

    return LadderRow(
        bucket=label,
        positions=len(rows),
        value=math.fsum(r.value for r in rows),
        delta=total("delta"),
        gamma=total("gamma"),
        vega_per_point=0.01 * total("vega"),
        theta_per_day=total("theta") / 365,
        rho_per_bp=1e-4 * total("rho"),
    )
