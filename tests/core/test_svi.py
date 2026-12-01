"""SVI per expiry, arbitrage checks and the vol surface (M3 step 2; D-64 to D-66)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from deskgraph.core.vol.svi import (
    SVIParams,
    VolSurface,
    butterfly_violations,
    calendar_violations,
    fit_surface,
    fit_svi,
)

# A typical equity skew, one year.
SKEW = SVIParams(a=0.01, b=0.08, rho=-0.6, m=0.05, sigma=0.15)
# Gatheral & Jacquier (2014), "Arbitrage-free SVI volatility surfaces", eq. (5.1): a raw SVI
# slice with butterfly arbitrage.
GJ_ARBITRAGE = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)


def test_total_variance_and_derivatives_match_finite_differences() -> None:
    k = np.linspace(-0.8, 0.6, 15)
    h = 1e-5
    w = SKEW.total_variance(k)
    d1 = (SKEW.total_variance(k + h) - SKEW.total_variance(k - h)) / (2 * h)
    d2 = (SKEW.total_variance(k + h) - 2 * w + SKEW.total_variance(k - h)) / h**2
    assert np.allclose(SKEW.slope(k), d1, atol=1e-8)
    assert np.allclose(SKEW.curvature(k), d2, atol=1e-4)
    assert np.allclose(SKEW.implied_vol(k, 2.0), np.sqrt(w / 2.0))


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"b": -0.1}, "b"),
        ({"rho": 1.0}, "rho"),
        ({"sigma": 0.0}, "sigma"),
        ({"a": -1.0}, "minimum total variance"),
    ],
)
def test_invalid_parameters_are_refused(kw: dict[str, float], message: str) -> None:
    fields = {"a": 0.01, "b": 0.08, "rho": -0.6, "m": 0.05, "sigma": 0.15} | kw
    with pytest.raises(ValueError, match=message):
        SVIParams(**fields)


# --- fitting ------------------------------------------------------------------------------------


def test_fit_recovers_known_parameters_from_exact_vols() -> None:
    k = np.linspace(-0.6, 0.4, 41)
    vols = SKEW.implied_vol(k, 1.0)
    fit = fit_svi(k, vols, 1.0)
    assert fit.rmse < 1e-6  # vol, decimal
    assert np.allclose(fit.params.implied_vol(k, 1.0), vols, atol=1e-6)
    assert fit.n_points == 41


def test_fit_on_noisy_vols_has_rmse_close_to_the_noise() -> None:
    rng = np.random.default_rng(11)
    k = np.linspace(-0.6, 0.4, 61)
    vols = SKEW.implied_vol(k, 1.0) + rng.normal(0, 0.002, k.size)  # 0.2 vol points
    fit = fit_svi(k, vols, 1.0)
    assert 0.0015 < fit.rmse < 0.0025


@pytest.mark.parametrize("t", [0.02, 0.25, 1.0, 3.0])
def test_fitted_parameters_respect_the_bounds(t: float) -> None:
    rng = np.random.default_rng(3)
    k = np.linspace(-0.3, 0.2, 25) * math.sqrt(t)
    vols = 0.2 - 0.3 * k + 0.5 * k**2 + rng.normal(0, 0.003, k.size)
    p = fit_svi(k, vols, t).params
    assert p.b * (1 + abs(p.rho)) <= 4 / t + 1e-12  # Roger Lee's moment bound
    assert p.a + p.b * p.sigma * math.sqrt(1 - p.rho**2) >= -1e-12  # w never negative


def test_fit_is_deterministic() -> None:
    k = np.linspace(-0.5, 0.3, 30)
    vols = 0.2 - 0.25 * k + 0.4 * k**2
    assert fit_svi(k, vols, 0.5) == fit_svi(k, vols, 0.5)


def test_off_smile_quotes_are_excluded_counted_and_reported_both_ways() -> None:
    """D-67: quotes more than 3 vol points off a first fit are dropped and the smile refitted."""
    k = np.linspace(-0.5, 0.3, 50)
    vols = SKEW.implied_vol(k, 1.0).copy()
    stale = [10, 25, 40]
    vols[stale] -= 0.06  # three stale quotes, 6 vol points low
    fit = fit_svi(k, vols, 1.0, off_smile=0.03)
    assert fit.n_off_smile == 3
    assert fit.off_smile_k == tuple(float(k[i]) for i in stale)
    assert fit.rmse < 1e-4  # the refit on the kept quotes is near exact
    assert fit.rmse_all > 0.01  # the first fit, on every quote, is not
    assert fit.n_points == 47
    clean = fit_svi(k, SKEW.implied_vol(k, 1.0), 1.0, off_smile=0.03)
    assert clean.n_off_smile == 0
    assert clean.rmse == clean.rmse_all


def test_too_few_points_are_refused() -> None:
    with pytest.raises(ValueError, match="at least 5"):
        fit_svi(np.array([-0.1, 0.0, 0.1]), np.array([0.2, 0.19, 0.18]), 0.5)


# --- arbitrage --------------------------------------------------------------------------------


GRID = np.linspace(-1.5, 1.5, 301)


def test_a_typical_skew_has_no_butterfly_arbitrage() -> None:
    assert butterfly_violations(SKEW, GRID) == []


def test_the_published_counterexample_has_butterfly_arbitrage() -> None:
    bad = butterfly_violations(GJ_ARBITRAGE, GRID)
    assert bad, "Gatheral-Jacquier's slice must show negative density"
    assert all(-1.5 <= k <= 1.5 for k in bad)


def test_calendar_arbitrage_is_flagged_when_total_variance_falls() -> None:
    short = SVIParams(a=0.02, b=0.05, rho=-0.5, m=0.0, sigma=0.1)
    long_ok = SVIParams(a=0.04, b=0.06, rho=-0.5, m=0.0, sigma=0.1)
    long_bad = SVIParams(a=0.005, b=0.05, rho=-0.5, m=0.0, sigma=0.1)
    assert calendar_violations([(0.25, short), (1.0, long_ok)], GRID) == []
    flagged = calendar_violations([(0.25, short), (1.0, long_bad)], GRID)
    assert flagged
    assert {(v.earlier_years, v.later_years) for v in flagged} == {(0.25, 1.0)}


# --- the surface ------------------------------------------------------------------------------


def test_surface_interpolates_total_variance_linearly_in_time() -> None:
    short = SVIParams(a=0.02, b=0.05, rho=-0.5, m=0.0, sigma=0.1)
    long = SVIParams(a=0.04, b=0.06, rho=-0.5, m=0.0, sigma=0.1)
    surface = VolSurface(expiries_years=(0.25, 1.0), params=(short, long))
    k = 0.1
    w1, w2 = float(short.total_variance(k)), float(long.total_variance(k))
    t = 0.625
    expected_w = w1 + (w2 - w1) * (t - 0.25) / 0.75
    assert surface.implied_vol(k, t) == pytest.approx(math.sqrt(expected_w / t))
    assert surface.implied_vol(k, 0.25) == pytest.approx(float(short.implied_vol(k, 0.25)))
    # Before the first expiry and after the last: constant implied vol.
    assert surface.implied_vol(k, 0.1) == pytest.approx(surface.implied_vol(k, 0.25))
    assert surface.implied_vol(k, 2.0) == pytest.approx(surface.implied_vol(k, 1.0))


# --- the real fixture -----------------------------------------------------------------------


def test_fit_surface_on_a_real_snapshot() -> None:
    from deskgraph.data.chains import clean_chain, load_raw_chain
    from deskgraph.data.rates import treasury_curve
    from deskgraph.data.snapshots import snapshot_from

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    day = __import__("datetime").date(2026, 11, 25)
    raw = load_raw_chain("SPY", day, root=fixtures / "chains")
    snap = snapshot_from(
        clean_chain(raw, treasury_curve(day, root=fixtures / "rates", fetch=False))
    )
    result = fit_surface(snap)
    assert len(result.fits) == len(snap.slices) == 4
    for fit in result.fits:
        assert fit.rmse < 0.02  # a sanity bound; the 0.5-point target is a reported metric
    assert result.surface.implied_vol(0.0, 0.5) > 0
