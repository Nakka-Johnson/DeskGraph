"""Zero curve: continuously compounded zero rates by tenor (D-63).

    DF(t) = exp(−r(t)·t)

r(t) is linear in t between tenors and flat beyond the first and last. Units:
tenors in years (ACT/365), rates decimal per year, continuously compounded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from deskgraph.core._validation import as_float, positive


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Zero rates at increasing tenors; see the module docstring for interpolation."""

    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self) -> None:
        tenors = tuple(positive(f"tenors[{i}]", t) for i, t in enumerate(self.tenors))
        rates = tuple(as_float(f"rates[{i}]", r) for i, r in enumerate(self.rates))
        if len(tenors) != len(rates):
            raise ValueError("tenors and rates must have the same length")
        if not tenors:
            raise ValueError("a curve needs at least one tenor")
        if any(b <= a for a, b in pairwise(tenors)):
            raise ValueError("tenors must be strictly increasing")
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "rates", rates)

    def rate(self, t: float) -> float:
        """Zero rate to time t (years), decimal per year, continuous."""
        return float(np.interp(t, self.tenors, self.rates))

    def discount_factor(self, t: float) -> float:
        """Price today of 1 paid at time t (years): exp(−r(t)·t)."""
        return math.exp(-self.rate(t) * t)
