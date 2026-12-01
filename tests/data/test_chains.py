"""Loading and cleaning captured chains (M3 step 1; D-58 to D-61)."""

from __future__ import annotations

import json
import math
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest

from deskgraph.core.curve import ZeroCurve
from deskgraph.core.implied import black_price
from deskgraph.data.chains import (
    ChainIntegrityError,
    CleaningConfig,
    RawChain,
    clean_chain,
    load_raw_chain,
    year_fraction,
)
from deskgraph.data.rates import treasury_curve

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "chains"
RATES = Path(__file__).resolve().parents[1] / "fixtures" / "rates"
DAY = date(2026, 11, 25)
CURVE = treasury_curve(DAY, root=RATES, fetch=False)
SYNTHETIC_RATE = -math.log(0.99) / 0.25  # the synthetic chain's flat continuous rate
FLAT = ZeroCurve(tenors=(1.0,), rates=(SYNTHETIC_RATE,))


@pytest.fixture(scope="module")
def raw() -> RawChain:
    return load_raw_chain("SPY", DAY, root=FIXTURES)


# --- loading ---------------------------------------------------------------------------------


def test_load_reads_the_capture_and_its_metadata(raw: RawChain) -> None:
    assert raw.ticker == "SPY"
    assert raw.trade_date == DAY
    assert raw.spot == 716.7
    assert raw.captured_at == datetime(2026, 11, 26, 2, 17, 28, 493872, tzinfo=UTC)
    assert raw.frame.height == 1018
    assert (
        raw.sha256
        == json.loads((FIXTURES / "SPY" / "2026-11-25" / "meta.json").read_text())["chain_sha256"]
    )


def test_a_changed_file_fails_the_integrity_check(tmp_path: Path) -> None:
    copy = tmp_path / "SPY" / "2026-11-25"
    shutil.copytree(FIXTURES / "SPY" / "2026-11-25", copy)
    frame = pl.read_parquet(copy / "chain.parquet")
    frame.with_columns(pl.col("bid") * 1.01).write_parquet(copy / "chain.parquet")
    with pytest.raises(ChainIntegrityError, match="sha256"):
        load_raw_chain("SPY", DAY, root=tmp_path)


def test_a_missing_day_says_which() -> None:
    with pytest.raises(FileNotFoundError, match="2026-11-26"):
        load_raw_chain("SPY", date(2026, 11, 26), root=FIXTURES)


# --- time to expiry: ACT/365 to the minute, expiry at 16:00 New York ---------------------------


def test_year_fraction_uses_the_new_york_close_in_winter_and_summer() -> None:
    captured = datetime(2026, 11, 26, 2, 17, tzinfo=UTC)
    # 16:00 EST on 24 Dec 2026 is 21:00 UTC.
    winter = (datetime(2026, 12, 24, 21, 0, tzinfo=UTC) - captured).total_seconds()
    assert year_fraction(captured, date(2026, 12, 24)) == pytest.approx(winter / (365 * 86400))
    # 16:00 EDT on 18 June 2027 is 20:00 UTC.
    summer = (datetime(2027, 6, 18, 20, 0, tzinfo=UTC) - captured).total_seconds()
    assert year_fraction(captured, date(2027, 6, 18)) == pytest.approx(summer / (365 * 86400))


# --- cleaning a synthetic chain: exact answers known ---------------------------------------------


def synthetic(forward: float, df: float, vol: float) -> RawChain:
    """A two-expiry chain priced by Black-76 at one flat vol, quoted ±1% around the price."""
    captured = datetime(2026, 11, 26, 2, 17, tzinfo=UTC)
    rows = []
    for expiry in (date(2026, 12, 24), date(2027, 2, 26)):
        t = year_fraction(captured, expiry)
        fwd = forward * math.exp(0.03 * t)
        disc = df ** (t / 0.25)
        for strike in np.arange(560.0, 880.0, 5.0):
            for kind in ("C", "P"):
                price = black_price(kind == "C", fwd, float(strike), t, disc, vol)
                rows.append(
                    {"expiry": expiry, "option_type": kind, "strike": float(strike),
                     "bid": price * 0.99, "ask": price * 1.01, "volume": 10.0,
                     "openInterest": 100.0}
                )  # fmt: skip
    frame = pl.DataFrame(rows)
    return RawChain("SPY", DAY, captured, 716.7, frame, sha256="synthetic")


def test_cleaning_recovers_forward_discount_factor_and_flat_vol() -> None:
    raw = synthetic(forward=716.7, df=0.99, vol=0.2)
    clean = clean_chain(raw, FLAT)
    for expiry, fit in clean.forwards.items():
        t = year_fraction(raw.captured_at, expiry)
        assert fit.forward == pytest.approx(716.7 * math.exp(0.03 * t), rel=1e-9)
        assert fit.discount_factor == pytest.approx(0.99 ** (t / 0.25), rel=1e-9)
    vols = clean.frame["implied_vol"].to_numpy()
    assert vols.size > 50
    assert np.allclose(vols, 0.2, atol=1e-8)


def test_cleaning_keeps_only_out_of_the_money_options() -> None:
    clean = clean_chain(synthetic(716.7, 0.99, 0.2), FLAT)
    frame = clean.frame
    calls = frame.filter(pl.col("option_type") == "call")
    puts = frame.filter(pl.col("option_type") == "put")
    assert (calls["strike"] >= calls["forward"]).all()
    assert (puts["strike"] < puts["forward"]).all()
    assert clean.removed["in the money"] > 0


# --- cleaning the real fixture --------------------------------------------------


def test_every_removed_row_is_counted_by_reason(raw: RawChain) -> None:
    clean = clean_chain(raw, CURVE)
    assert sum(clean.removed.values()) + clean.frame.height == raw.frame.height
    assert set(clean.removed) <= {
        "expiry under 7 days", "one-sided quote", "wide spread", "mid below minimum",
        "no parity forward", "in the money", "no implied vol", "beyond 4 sd",
    }  # fmt: skip


def test_kept_quotes_meet_every_rule(raw: RawChain) -> None:
    config = CleaningConfig()
    f = clean_chain(raw, CURVE, config).frame
    assert (f["bid"] > 0).all()
    assert (f["ask"] > f["bid"]).all()
    assert ((f["ask"] - f["bid"]) <= config.max_spread_ratio * f["mid"]).all()
    assert (f["mid"] >= config.min_mid).all()
    assert (f["expiry_years"] * 365 >= config.min_days).all()
    assert ((f["implied_vol"] > 0) & (f["implied_vol"] < 5)).all()


def test_real_forwards_are_plausible_and_fit_parity(raw: RawChain) -> None:
    clean = clean_chain(raw, CURVE)
    assert len(clean.forwards) == 4  # every fixture expiry is at least 7 days out
    for expiry, fit in clean.forwards.items():
        t = year_fraction(raw.captured_at, expiry)
        assert fit.discount_factor == pytest.approx(CURVE.discount_factor(t))
        carry = math.log(fit.forward / raw.spot) / t  # r - q, decimal per year
        assert -0.02 < carry < 0.06, (expiry, carry)
        # Parity holds within the quotes' own noise: residual under two call+put spreads.
        quotes = raw.frame.filter(
            (pl.col("expiry") == expiry) & (pl.col("bid") > 0) & (pl.col("ask") > pl.col("bid"))
        ).with_columns((pl.col("strike") - raw.spot).abs().alias("distance"))
        near = quotes.sort("distance").head(40)
        pair_spread = 2 * cast(float, (near["ask"] - near["bid"]).median())
        assert fit.rmse < 2 * pair_spread, (expiry, fit.rmse, pair_spread)


def test_call_and_put_vols_meet_at_the_forward(raw: RawChain) -> None:
    """Either side of the forward the smile is continuous: no jump between puts and calls."""
    frame = clean_chain(raw, CURVE).frame
    for expiry in frame["expiry"].unique().to_list():
        s = frame.filter(pl.col("expiry") == expiry).sort("strike")
        last_put = s.filter(pl.col("option_type") == "put").tail(1)["implied_vol"][0]
        first_call = s.filter(pl.col("option_type") == "call").head(1)["implied_vol"][0]
        assert abs(last_put - first_call) < 0.03, (expiry, last_put, first_call)
