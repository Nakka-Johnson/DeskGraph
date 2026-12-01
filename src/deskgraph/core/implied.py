r"""Black-76 on the forward, implied volatility, and forwards implied by put-call parity.

Working on the forward means no separate rate or dividend input is needed once the
chain itself gives each expiry's forward F and discount factor DF (decision D-59):

    call = DF · [F·N(d1) − K·N(d2)]        put = DF · [K·N(−d2) − F·N(−d1)]
    d1 = [ln(F/K) + σ²T/2] / (σ√T)         d2 = d1 − σ√T

Units: F, K and prices in currency; T in years (ACT/365); σ decimal per year; DF is
the price today of 1 paid at expiry. With flat inputs F = S·e^{(r−q)T} and
DF = e^{−rT}, this is exactly Black-Scholes.

Implied vol: the σ that reproduces a price, found by Brent's method on [1e-4, 5].
A price at or outside the no-arbitrage bounds has none (``NoImpliedVolError``):

    call: DF·max(F − K, 0) < price < DF·F        put: DF·max(K − F, 0) < price < DF·K

Put-call parity per expiry: C − P = DF·(F − K), a straight line in K with slope −DF
and intercept DF·F. A least-squares fit over strikes quoted on both sides gives DF
and F straight from the chain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from deskgraph.core._validation import positive
from deskgraph.core.monte_carlo import FloatArray

VOL_LOWER = 1e-4
VOL_UPPER = 5.0
_MAX_DISCOUNT_FACTOR = 1.2  # allows negative rates, refuses nonsense fits


class NoImpliedVolError(ValueError):
    """The price is outside the no-arbitrage bounds, so no volatility reproduces it."""


def black_price(
    is_call: bool, forward: float, strike: float, expiry: float, discount_factor: float, vol: float
) -> float:
    """Black-76 price of a European option on the forward (formula in the module docstring)."""
    f = positive("forward", forward)
    k = positive("strike", strike)
    t = positive("expiry", expiry)
    df = positive("discount_factor", discount_factor)
    s = positive("vol", vol)
    root = s * math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * root * root) / root
    d2 = d1 - root
    if is_call:
        return df * (f * float(ndtr(d1)) - k * float(ndtr(d2)))
    return df * (k * float(ndtr(-d2)) - f * float(ndtr(-d1)))


def implied_vol(
    is_call: bool,
    price: float,
    forward: float,
    strike: float,
    expiry: float,
    discount_factor: float,
) -> float:
    """The Black-76 volatility (decimal per year) that reproduces ``price``.

    Raises ``NoImpliedVolError`` when the price is at or outside the no-arbitrage
    bounds, or would need a volatility outside [1e-4, 5].
    """
    f, k, df = forward, strike, discount_factor
    intrinsic = df * max((f - k) if is_call else (k - f), 0.0)
    upper = df * (f if is_call else k)
    if not (intrinsic < price < upper):
        raise NoImpliedVolError(
            f"price {price} outside the no-arbitrage bounds ({intrinsic}, {upper})"
        )

    def error(vol: float) -> float:
        return black_price(is_call, f, k, expiry, df, vol) - price

    low, high = error(VOL_LOWER), error(VOL_UPPER)
    if low > 0 or high < 0:
        raise NoImpliedVolError(f"price {price} needs a vol outside [{VOL_LOWER}, {VOL_UPPER}]")
    if low == 0:
        return VOL_LOWER
    root: float = brentq(error, VOL_LOWER, VOL_UPPER, xtol=1e-12, rtol=1e-12, maxiter=200)
    return root


@dataclass(frozen=True, slots=True)
class ForwardFit:
    """Forward and discount factor for one expiry from put-call parity.

    Attributes:
        forward: F, currency.
        discount_factor: DF, price today of 1 paid at expiry.
        n_strikes: strikes used in the fit.
        rmse: root-mean-square residual of C − P against the fitted line, currency.
    """

    forward: float
    discount_factor: float
    n_strikes: int
    rmse: float


def forward_given_discount_factor(
    strikes: FloatArray, call_mids: FloatArray, put_mids: FloatArray, discount_factor: float
) -> ForwardFit:
    """Forward from parity with the discount factor known: F = median of K + (C − P)/DF.

    Used for American-style options (D-63): early exercise bends parity for
    in-the-money pairs, which spoils the fitted slope, but the median of the
    per-strike forwards is unmoved by a few bent pairs. ``rmse`` is the residual of
    C − P against DF·(F − K), in currency.
    """
    k = np.asarray(strikes, dtype=float)
    y = np.asarray(call_mids, dtype=float) - np.asarray(put_mids, dtype=float)
    if k.size < 3:
        raise ValueError(f"need at least 3 strikes quoted on both sides, got {k.size}")
    df = positive("discount_factor", discount_factor)
    forward = float(np.median(k + y / df))
    rmse = float(np.sqrt(np.mean((y - df * (forward - k)) ** 2)))
    return ForwardFit(forward=forward, discount_factor=df, n_strikes=int(k.size), rmse=rmse)


def implied_forward(strikes: FloatArray, call_mids: FloatArray, put_mids: FloatArray) -> ForwardFit:
    """Least-squares fit of C − P = DF·F − DF·K over the given strikes."""
    k = np.asarray(strikes, dtype=float)
    y = np.asarray(call_mids, dtype=float) - np.asarray(put_mids, dtype=float)
    if k.size < 3:
        raise ValueError(f"need at least 3 strikes quoted on both sides, got {k.size}")
    slope, intercept = np.polyfit(k, y, 1)
    df = -float(slope)
    if not 0.0 < df <= _MAX_DISCOUNT_FACTOR:
        raise ValueError(f"parity fit gives an implausible discount factor {df}")
    forward = float(intercept) / df
    residuals = y - (intercept + slope * k)
    rmse = float(np.sqrt(np.mean(residuals**2)))
    return ForwardFit(forward=forward, discount_factor=df, n_strikes=int(k.size), rmse=rmse)
