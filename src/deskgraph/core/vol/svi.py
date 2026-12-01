r"""SVI smiles per expiry, arbitrage checks and the interpolated surface (D-64 to D-66).

Raw SVI (Gatheral 2004) gives total implied variance w = σ_imp²·T as a function of
log-moneyness k = ln(K/F):

    w(k)  = a + b·[ρ(k − m) + √((k − m)² + σ²)]
    w'(k) = b·[ρ + (k − m)/√((k − m)² + σ²)]
    w''(k) = b·σ² / ((k − m)² + σ²)^{3/2}

Parameters: a level, b ≥ 0 wing slope, |ρ| < 1 skew, m shift, σ > 0 curvature at the
money. Units: k dimensionless; w in years·vol²; implied vol √(w/T) decimal per year.

Fit (D-64): least squares on implied-vol residuals, equal weights, from a fixed grid of
starting points (deterministic). Two constraints are built into the parameterisation:

- minimum total variance a + b·σ·√(1 − ρ²) ≥ 0, so w never goes negative;
- Roger Lee's moment bound b·(1 + |ρ|) ≤ 4/T, so the wings grow no faster than
  no-arbitrage allows.

Off-smile quotes (D-67): when fitting a snapshot, quotes more than 3 vol points from a
first fit are excluded and the smile refitted; each fit keeps both RMSEs and the
excluded points, and the snapshot itself still holds every cleaned quote.

Arbitrage checks (D-65), reported, never patched:

- butterfly: the risk-neutral density is non-negative where Gatheral's
  g(k) = (1 − k·w'/(2w))² − (w'²/4)·(1/w + 1/4) + w''/2 ≥ 0;
- calendar: at fixed k, total variance must not fall as T grows.

Surface (D-66): between expiries, total variance is linear in T at fixed k; before
the first and after the last expiry the implied vol is held constant.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from deskgraph.core._validation import as_float, positive
from deskgraph.core.monte_carlo import FloatArray
from deskgraph.core.snapshot import MarketSnapshot

_MIN_POINTS = 5
OFF_SMILE_VOL = 0.03  # 3 vol points: quotes further from a first fit are stale (D-67)
_W_FLOOR = 1e-12  # total variance floor inside the vol residual
_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class SVIParams:
    """Raw SVI parameters for one expiry (formulas in the module docstring)."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self) -> None:
        for name in ("a", "m"):
            object.__setattr__(self, name, as_float(name, getattr(self, name)))
        b = as_float("b", self.b)
        if b < 0:
            raise ValueError(f"b must be >= 0, got {b}")
        rho = as_float("rho", self.rho)
        if not -1 < rho < 1:
            raise ValueError(f"rho must be strictly between -1 and 1, got {rho}")
        sigma = positive("sigma", self.sigma)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "sigma", sigma)
        floor = self.a + b * sigma * math.sqrt(1 - rho * rho)
        if floor < -_TOL:
            raise ValueError(f"minimum total variance a + b·σ·√(1−ρ²) must be >= 0, got {floor}")

    def total_variance(self, k: npt.ArrayLike) -> FloatArray:
        x = np.asarray(k, dtype=float) - self.m
        out: FloatArray = self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))
        return out

    def slope(self, k: npt.ArrayLike) -> FloatArray:
        """dw/dk."""
        x = np.asarray(k, dtype=float) - self.m
        out: FloatArray = self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))
        return out

    def curvature(self, k: npt.ArrayLike) -> FloatArray:
        """d²w/dk²."""
        x = np.asarray(k, dtype=float) - self.m
        out: FloatArray = self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5
        return out

    def implied_vol(self, k: npt.ArrayLike, t: float) -> FloatArray:
        """√(w/T), decimal per year."""
        out: FloatArray = np.sqrt(np.maximum(self.total_variance(k), 0.0) / positive("t", t))
        return out


@dataclass(frozen=True, slots=True)
class SVIFit:
    """One expiry's fit; errors in vol, decimal (0.005 = 0.5 vol points).

    ``rmse`` and ``max_abs_error`` are over the ``n_points`` quotes kept. With the
    off-smile step (D-67), ``rmse_all`` is the first fit's RMSE over every quote,
    and ``off_smile_k`` lists the log-moneyness of the quotes excluded.
    """

    params: SVIParams
    expiry_years: float
    rmse: float
    max_abs_error: float
    n_points: int
    rmse_all: float
    n_off_smile: int = 0
    off_smile_k: tuple[float, ...] = ()


def _params(x: FloatArray, t: float) -> SVIParams:
    """Box-bounded search vector (e, u, ρ, m, σ) to raw SVI.

    e ≥ 0 is the minimum total variance and u ∈ [0, 1] the fraction of Lee's slope
    bound, so b = u·4/(T(1+|ρ|)) and a = e − b·σ·√(1 − ρ²) satisfy both constraints.
    """
    e, u, rho, m, sigma = (float(v) for v in x)
    b = u * 4.0 / (t * (1.0 + abs(rho)))
    a = e - b * sigma * math.sqrt(1.0 - rho * rho)
    return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)


def fit_svi(
    log_moneyness: npt.ArrayLike,
    implied_vols: npt.ArrayLike,
    expiry_years: float,
    *,
    off_smile: float | None = None,
) -> SVIFit:
    """Least-squares SVI fit in vol space; the best of a fixed grid of starts (D-64).

    With ``off_smile`` (a vol, decimal), quotes further than that from the first fit
    are excluded and the smile is refitted on the rest (D-67): stale quotes then
    can't bend it. Both RMSEs are kept, so the exclusion is visible.
    """
    k = np.asarray(log_moneyness, dtype=float)
    vols = np.asarray(implied_vols, dtype=float)
    t = positive("expiry_years", expiry_years)
    if k.size < _MIN_POINTS or k.size != vols.size:
        raise ValueError(f"need at least {_MIN_POINTS} (k, vol) pairs, got {k.size}")
    params, errors = _fit(k, vols, t)
    rmse_all = float(np.sqrt(np.mean(errors**2)))
    off = np.abs(errors) > off_smile if off_smile is not None else np.zeros(k.size, bool)
    if off.any() and (~off).sum() >= _MIN_POINTS:
        params, errors = _fit(k[~off], vols[~off], t)
    else:
        off[:] = False
    return SVIFit(
        params=params,
        expiry_years=t,
        rmse=float(np.sqrt(np.mean(errors**2))),
        max_abs_error=float(np.max(np.abs(errors))),
        n_points=int((~off).sum()),
        rmse_all=rmse_all,
        n_off_smile=int(off.sum()),
        off_smile_k=tuple(float(v) for v in k[off]),
    )


def _fit(k: FloatArray, vols: FloatArray, t: float) -> tuple[SVIParams, FloatArray]:
    """The solve itself: SVI parameters and the vol errors at each quote."""
    w_obs = vols * vols * t

    def residuals(x: FloatArray) -> FloatArray:
        p = _params(x, t)
        w = p.total_variance(k)
        out: FloatArray = np.sqrt(np.maximum(w, _W_FLOOR) / t) - vols
        return out

    span = float(k.max() - k.min()) or 0.1
    lower = np.array([0.0, 0.0, -0.999, float(k.min()) - span, 1e-3])
    upper = np.array([float(w_obs.max()), 1.0, 0.999, float(k.max()) + span, 2.0])
    slope = float(np.ptp(w_obs)) / span
    u0 = float(np.clip(slope * t * 1.5 / 4.0, 1e-3, 0.9))
    e0 = 0.5 * float(w_obs.min())
    k_min_vol = float(k[np.argmin(vols)])
    # Two phases: a rough solve from every start, then a full solve from the best one.
    # 1e-10 is far below a measurable vol error; tighter only burns iterations.
    rough = None
    for rho0 in (-0.9, -0.5, 0.0):
        for m0 in (0.0, k_min_vol):
            for sigma0 in (0.05, 0.3):
                x0 = np.clip(np.array([e0, u0, rho0, m0, sigma0]), lower + 1e-9, upper - 1e-9)
                result = least_squares(
                    residuals, x0, bounds=(lower, upper), method="trf",
                    xtol=1e-6, ftol=1e-6, gtol=1e-6, max_nfev=80,
                )  # fmt: skip
                if rough is None or result.cost < rough.cost:
                    rough = result
    assert rough is not None
    best = least_squares(
        residuals, rough.x, bounds=(lower, upper), method="trf",
        xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=2000,
    )  # fmt: skip
    return _params(best.x, t), residuals(best.x)


def butterfly_density(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Gatheral's g(k); the risk-neutral density is non-negative where g ≥ 0."""
    kk = np.asarray(k, dtype=float)
    w = params.total_variance(kk)
    w1 = params.slope(kk)
    w2 = params.curvature(kk)
    with np.errstate(divide="ignore", invalid="ignore"):
        out: FloatArray = (1 - kk * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2
    return out


def butterfly_violations(params: SVIParams, k_grid: npt.ArrayLike) -> list[float]:
    """Grid points where the slice implies a negative density (or w ≤ 0)."""
    kk = np.asarray(k_grid, dtype=float)
    g = butterfly_density(params, kk)
    bad = (params.total_variance(kk) <= 0) | ~np.isfinite(g) | (g < -_TOL)
    return [float(v) for v in kk[bad]]


@dataclass(frozen=True, slots=True)
class CalendarViolation:
    """At log-moneyness ``k``, total variance falls from ``earlier_years`` to ``later_years``."""

    earlier_years: float
    later_years: float
    k: float


def calendar_violations(
    slices: Sequence[tuple[float, SVIParams]], k_grid: npt.ArrayLike
) -> list[CalendarViolation]:
    """Grid points where w(k, T) falls between consecutive expiries."""
    kk = np.asarray(k_grid, dtype=float)
    out = []
    for (t1, p1), (t2, p2) in pairwise(sorted(slices, key=lambda s: s[0])):
        falls = p2.total_variance(kk) < p1.total_variance(kk) - _TOL
        out += [CalendarViolation(t1, t2, float(v)) for v in kk[falls]]
    return out


@dataclass(frozen=True, slots=True)
class VolSurface:
    """SVI slices by expiry, interpolated linearly in total variance (module docstring)."""

    expiries_years: tuple[float, ...]
    params: tuple[SVIParams, ...]

    def __post_init__(self) -> None:
        times = tuple(
            positive(f"expiries_years[{i}]", t) for i, t in enumerate(self.expiries_years)
        )
        if len(times) != len(self.params) or not times:
            raise ValueError("need one SVI slice per expiry, at least one")
        if any(b <= a for a, b in pairwise(times)):
            raise ValueError("expiries must be strictly increasing")
        object.__setattr__(self, "expiries_years", times)
        object.__setattr__(self, "params", tuple(self.params))

    def total_variance(self, k: float, t: float) -> float:
        times, params = self.expiries_years, self.params
        t = positive("t", t)
        if t <= times[0]:
            return float(params[0].total_variance(k)) * t / times[0]
        if t >= times[-1]:
            return float(params[-1].total_variance(k)) * t / times[-1]
        i = int(np.searchsorted(times, t))
        t1, t2 = times[i - 1], times[i]
        w1, w2 = float(params[i - 1].total_variance(k)), float(params[i].total_variance(k))
        return w1 + (w2 - w1) * (t - t1) / (t2 - t1)

    def implied_vol(self, k: float, t: float) -> float:
        """Implied vol at log-moneyness k = ln(K/F(t)) and time t (years), decimal."""
        return math.sqrt(max(self.total_variance(k, t), 0.0) / t)


@dataclass(frozen=True, slots=True)
class SurfaceFit:
    """A snapshot's SVI fits, the surface, and the arbitrage found on the check grid."""

    snapshot_id: str
    expiries: tuple[date, ...]
    fits: tuple[SVIFit, ...]
    surface: VolSurface
    butterfly: dict[date, list[float]]
    calendar: list[CalendarViolation]


def fit_surface(snapshot: MarketSnapshot, grid_points: int = 201) -> SurfaceFit:
    """Fit every slice of a snapshot, then check butterfly and calendar arbitrage.

    Checks cover only where the market quotes (D-65): butterfly over each expiry's
    own quoted log-moneyness, calendar over the range two consecutive expiries both
    quote. Outside those ranges a fit is extrapolation, and flags there say nothing
    about the market.
    """
    fits, ranges = [], []
    for s in snapshot.slices:
        k = np.log(np.asarray(s.strikes) / s.forward)
        ranges.append((float(k.min()), float(k.max())))
        fits.append(fit_svi(k, np.asarray(s.implied_vols), s.expiry_years, off_smile=OFF_SMILE_VOL))
    expiries = tuple(s.expiry for s in snapshot.slices)
    butterfly = {
        e: butterfly_violations(f.params, np.linspace(lo, hi, grid_points))
        for e, f, (lo, hi) in zip(expiries, fits, ranges, strict=True)
    }
    calendar: list[CalendarViolation] = []
    for (f1, r1), (f2, r2) in pairwise(zip(fits, ranges, strict=True)):
        lo, hi = max(r1[0], r2[0]), min(r1[1], r2[1])
        if lo < hi:
            pair = [(f1.expiry_years, f1.params), (f2.expiry_years, f2.params)]
            calendar += calendar_violations(pair, np.linspace(lo, hi, grid_points))
    surface = VolSurface(tuple(f.expiry_years for f in fits), tuple(f.params for f in fits))
    return SurfaceFit(
        snapshot_id=snapshot.snapshot_id,
        expiries=expiries,
        fits=tuple(fits),
        surface=surface,
        butterfly=butterfly,
        calendar=calendar,
    )
