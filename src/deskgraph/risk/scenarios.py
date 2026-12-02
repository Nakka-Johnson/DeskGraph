"""Spot x vol scenario grids as nested graph scenarios (SPEC 5, D-71, D-75).

Each row is a spot scenario, S -> S + s·S, and each cell a vol scenario opened inside
it, σ -> σ + v (parallel, floored at ``VOL_FLOOR``). A cell holds the book's P&L in
currency against the value in the layer that was active when the grid started. Nodes
a shock doesn't reach are read from the parent layer, so a zero shock costs nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from deskgraph.risk.engine import RiskEngine

SPOT_SHOCKS: tuple[float, ...] = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
"""Relative spot moves."""

VOL_SHIFTS: tuple[float, ...] = (-0.10, -0.05, 0.0, 0.05, 0.10)
"""Parallel vol shifts, decimal (0.05 = five vol points)."""


@dataclass(frozen=True, slots=True)
class SpotVolGrid:
    """Book P&L per (spot shock, vol shift); ``pnl[i][j]`` is spot i, vol j."""

    spot_shocks: tuple[float, ...]
    vol_shifts: tuple[float, ...]
    base_value: float
    pnl: tuple[tuple[float, ...], ...]

    def cell(self, spot: float, vol: float) -> float:
        """The P&L at one shock pair, matched to within 1e-12."""
        i = _find(self.spot_shocks, spot, "spot shock")
        j = _find(self.vol_shifts, vol, "vol shift")
        return self.pnl[i][j]


def spot_vol_grid(
    engine: RiskEngine,
    spot_shocks: Sequence[float] = SPOT_SHOCKS,
    vol_shifts: Sequence[float] = VOL_SHIFTS,
    tickers: Iterable[str] | None = None,
) -> SpotVolGrid:
    """Revalue the book on every (spot, vol) pair (module docstring)."""
    spots, vols = tuple(float(s) for s in spot_shocks), tuple(float(v) for v in vol_shifts)
    if not spots or not vols:
        raise ValueError("spot_shocks and vol_shifts must not be empty")
    names = None if tickers is None else list(tickers)
    for s in spots:
        engine.shocks(spot=s, tickers=names)  # validates before any revaluation
    base = engine.total()
    rows = []
    for s in spots:
        with engine.scenario(spot=s, tickers=names):
            row = []
            for v in vols:
                with engine.scenario(vol=v, tickers=names):
                    row.append(engine.total() - base)
            rows.append(tuple(row))
    return SpotVolGrid(spots, vols, base, tuple(rows))


def _find(values: tuple[float, ...], x: float, what: str) -> int:
    for i, v in enumerate(values):
        if abs(v - x) <= 1e-12:
            return i
    raise KeyError(f"{what} {x} is not on the grid {values}")
