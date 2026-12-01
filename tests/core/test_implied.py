"""Black-76 on the forward, implied vol, and parity-implied forwards (M3 step 1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from deskgraph.core import black_scholes as bs
from deskgraph.core.implied import (
    NoImpliedVolError,
    black_price,
    forward_given_discount_factor,
    implied_forward,
    implied_vol,
)
from deskgraph.core.instruments import European, OptionType
from deskgraph.core.market import MarketInputs


def test_black_price_equals_black_scholes_with_the_matching_forward() -> None:
    # Hull's example: S 42, K 40, r 10%, q 0, sigma 20%, T 0.5.
    mkt = MarketInputs(spot=42.0, rate=0.10, div_yield=0.0, vol=0.20)
    for option_type in (OptionType.CALL, OptionType.PUT):
        inst = European(option_type, 40.0, 0.5)
        expected = bs.price(inst, mkt)
        got = black_price(
            option_type is OptionType.CALL,
            forward=mkt.forward(0.5),
            strike=40.0,
            expiry=0.5,
            discount_factor=mkt.discount_factor(0.5),
            vol=0.20,
        )
        assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("moneyness", [0.6, 0.9, 1.0, 1.1, 1.5])
@pytest.mark.parametrize("expiry", [0.02, 0.25, 1.0, 3.0])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.6, 1.5])
def test_implied_vol_round_trips(
    is_call: bool, moneyness: float, expiry: float, vol: float
) -> None:
    forward, df = 700.0, 0.96
    strike = forward * moneyness
    price = black_price(is_call, forward, strike, expiry, df, vol)
    intrinsic = df * max((forward - strike) if is_call else (strike - forward), 0.0)
    if price - intrinsic < 1e-10 * forward:
        pytest.skip("no time value left at double precision: vol isn't identifiable")
    assert implied_vol(is_call, price, forward, strike, expiry, df) == pytest.approx(vol, abs=1e-7)


@given(
    is_call=st.booleans(),
    log_moneyness=st.floats(-1.0, 1.0),
    expiry=st.floats(0.02, 5.0),
    vol=st.floats(0.03, 2.0),
)
def test_implied_vol_round_trips_for_random_inputs(
    is_call: bool, log_moneyness: float, expiry: float, vol: float
) -> None:
    forward, df = 100.0, 0.97
    strike = forward * math.exp(log_moneyness)
    price = black_price(is_call, forward, strike, expiry, df, vol)
    intrinsic = df * max((forward - strike) if is_call else (strike - forward), 0.0)
    vega_floor = 1e-7 * forward  # below this the price barely moves with vol
    bumped = black_price(is_call, forward, strike, expiry, df, vol * 1.01)
    if bumped - price < vega_floor or price - intrinsic < vega_floor:
        return
    assert implied_vol(is_call, price, forward, strike, expiry, df) == pytest.approx(vol, rel=1e-6)


def test_call_and_put_at_one_strike_give_one_vol() -> None:
    """Parity-consistent prices imply the same vol for the call and the put."""
    forward, strike, expiry, df = 700.0, 720.0, 0.5, 0.98
    call = black_price(True, forward, strike, expiry, df, 0.17)
    put = call - df * (forward - strike)  # C - P = DF (F - K)
    assert implied_vol(False, put, forward, strike, expiry, df) == pytest.approx(
        implied_vol(True, call, forward, strike, expiry, df), abs=1e-9
    )


@pytest.mark.parametrize(
    ("is_call", "price"),
    [
        (True, 0.0),  # at or below intrinsic (OTM call: intrinsic 0)
        (True, -1.0),
        (True, 0.96 * 700.0),  # at the upper bound DF·F
        (False, 0.96 * 720.0 + 1),  # above the put's upper bound DF·K
        (False, 0.96 * 20.0 - 0.01),  # below the ITM put's intrinsic DF·(K − F)
    ],
)
def test_prices_outside_no_arbitrage_bounds_have_no_implied_vol(
    is_call: bool, price: float
) -> None:
    with pytest.raises(NoImpliedVolError):
        implied_vol(is_call, price, 700.0, 720.0, 0.5, 0.96)


def test_implied_forward_recovers_forward_and_discount_factor() -> None:
    forward, df, expiry = 712.3, 0.9781, 0.5
    strikes = np.arange(650.0, 775.0, 5.0)
    calls = np.array([black_price(True, forward, k, expiry, df, 0.18) for k in strikes])
    puts = np.array([black_price(False, forward, k, expiry, df, 0.18) for k in strikes])
    fit = implied_forward(strikes, calls, puts)
    assert fit.forward == pytest.approx(forward, rel=1e-10)
    assert fit.discount_factor == pytest.approx(df, rel=1e-10)
    assert fit.n_strikes == len(strikes)
    assert fit.rmse == pytest.approx(0.0, abs=1e-9)


def test_implied_forward_tolerates_quote_noise() -> None:
    forward, df = 712.3, 0.9781
    rng = np.random.default_rng(7)
    strikes = np.arange(650.0, 775.0, 5.0)
    calls = np.array([black_price(True, forward, k, 0.5, df, 0.18) for k in strikes])
    puts = np.array([black_price(False, forward, k, 0.5, df, 0.18) for k in strikes])
    calls += rng.normal(0, 0.05, strikes.size)  # half the typical half-spread
    fit = implied_forward(strikes, calls, puts)
    assert fit.forward == pytest.approx(forward, abs=0.1)
    assert fit.discount_factor == pytest.approx(df, abs=0.002)


def test_forward_with_a_known_discount_factor_is_robust_to_bent_quotes() -> None:
    """American early exercise bends deep in-the-money pairs; the median ignores them (D-63)."""
    forward, df = 712.3, 0.9781
    strikes = np.arange(650.0, 775.0, 5.0)
    calls = np.array([black_price(True, forward, k, 0.5, df, 0.18) for k in strikes])
    puts = np.array([black_price(False, forward, k, 0.5, df, 0.18) for k in strikes])
    puts[strikes > 750] += 3.0  # early-exercise premium on deep ITM puts
    fit = forward_given_discount_factor(strikes, calls, puts, df)
    assert fit.forward == pytest.approx(forward, abs=1e-9)
    assert fit.discount_factor == df
    with pytest.raises(ValueError, match="at least 3"):
        forward_given_discount_factor(strikes[:2], calls[:2], puts[:2], df)


@pytest.mark.parametrize(
    ("strikes", "calls", "puts", "message"),
    [
        ([700.0, 705.0], [10.0, 7.0], [5.0, 7.0], "at least 3"),
        ([700.0, 705.0, 710.0], [5.0, 7.0, 9.0], [5.0, 3.0, 1.0], "discount factor"),
    ],
)
def test_implied_forward_refuses_bad_fits(
    strikes: list[float], calls: list[float], puts: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        implied_forward(np.array(strikes), np.array(calls), np.array(puts))
