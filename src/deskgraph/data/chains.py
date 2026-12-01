"""Load captured option chains and clean them into implied vols (M3 step 1).

Raw captures live in ``data/raw/chains/<TICKER>/<DATE>/`` (``scripts/capture_chain.py``):
``chain.parquet`` with every expiry's calls and puts, and ``meta.json`` with spot,
capture time and the file's sha256, which loading checks.

Cleaning (D-61), in order; every removed row is counted by reason:

1. ``expiry under 7 days``: too close to expiry for a stable vol.
2. ``one-sided quote``: no bid, or ask not above bid.
3. ``wide spread``: ask − bid more than 50% of the mid.
4. ``mid below minimum``: mid under $0.05.
5. ``no parity forward``: fewer than 3 strikes near spot quoted for both a call and
   a put. The discount factor comes from the Treasury curve and the forward from
   parity with it fixed: the median of K + (C − P)/DF over the strikes nearest spot
   (D-63). SPY options are American, so a fitted parity slope is unreliable.
6. ``in the money``: only out-of-the-money options are kept, puts below the forward
   and calls at or above it, because they carry the vol information with less noise.
7. ``no implied vol``: the mid is outside the no-arbitrage bounds.
8. ``beyond 4 sd``: strike more than 4 standard deviations from the forward,
   |ln(K/F)| > 4·σ_ATM·√T, with σ_ATM the expiry's vol interpolated at the forward.

Time to expiry is ACT/365 to the minute from the capture time to 16:00 New York on
the expiry date (D-62). Prices are mids; vols are Black-76 on the parity forward.
Vols of American options computed with a European model carry a small
early-exercise bias; keeping only out-of-the-money options keeps it small.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from deskgraph.core.curve import ZeroCurve
from deskgraph.core.implied import (
    ForwardFit,
    NoImpliedVolError,
    forward_given_discount_factor,
    implied_vol,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = Path(os.environ.get("DESKGRAPH_DATA_DIR", REPO_ROOT / "data")) / "raw" / "chains"
NEW_YORK = ZoneInfo("America/New_York")
EXPIRY_TIME = time(16, 0)
SECONDS_PER_YEAR = 365 * 24 * 3600


class ChainIntegrityError(RuntimeError):
    """The chain file doesn't match the sha256 recorded when it was captured."""


@dataclass(frozen=True, slots=True)
class CleaningConfig:
    """The cleaning rules; ``version`` is stored with every snapshot built with them."""

    min_days: float = 7.0
    max_spread_ratio: float = 0.5
    min_mid: float = 0.05
    max_abs_sd: float = 4.0
    parity_strikes: int = 20
    version: int = 1


@dataclass(frozen=True)
class RawChain:
    """One captured day, as recorded: frame columns as in the capture script."""

    ticker: str
    trade_date: date
    captured_at: datetime
    spot: float
    frame: pl.DataFrame
    sha256: str


@dataclass(frozen=True)
class CleanChain:
    """Cleaned out-of-the-money quotes with implied vols, and how they were made.

    ``frame`` columns: expiry, expiry_years, option_type ("call"/"put"), strike, bid,
    ask, mid, forward, discount_factor, log_moneyness (ln K/F), implied_vol, volume,
    open_interest. ``removed`` counts dropped rows by reason; ``forwards`` holds the
    parity fit per kept expiry.
    """

    raw: RawChain
    frame: pl.DataFrame
    forwards: dict[date, ForwardFit]
    removed: dict[str, int]
    config: CleaningConfig = field(default_factory=CleaningConfig)


def load_raw_chain(ticker: str, trade_date: date, root: Path = RAW_DIR) -> RawChain:
    """Read a captured day and check its sha256 against the capture's metadata."""
    folder = root / ticker / trade_date.isoformat()
    parquet, meta_path = folder / "chain.parquet", folder / "meta.json"
    if not parquet.exists() or not meta_path.exists():
        raise FileNotFoundError(f"no captured chain for {ticker} on {trade_date} in {root}")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != meta["chain_sha256"]:
        raise ChainIntegrityError(
            f"{parquet}: sha256 {digest} differs from the capture's {meta['chain_sha256']}"
        )
    captured = datetime.fromisoformat(meta["captured_at_utc"]).astimezone(UTC)
    return RawChain(
        ticker=ticker,
        trade_date=trade_date,
        captured_at=captured,
        spot=float(meta["spot_last"]),
        frame=pl.read_parquet(parquet),
        sha256=digest,
    )


def year_fraction(captured_at: datetime, expiry: date) -> float:
    """ACT/365 years from ``captured_at`` to 16:00 New York on ``expiry``, to the second."""
    expires = datetime.combine(expiry, EXPIRY_TIME, tzinfo=NEW_YORK)
    return (expires - captured_at).total_seconds() / SECONDS_PER_YEAR


def clean_chain(
    raw: RawChain, curve: ZeroCurve, config: CleaningConfig | None = None
) -> CleanChain:
    """Apply the cleaning rules (module docstring) and compute implied vols.

    ``curve`` gives each expiry's discount factor (the Treasury curve for the trade date).
    """
    config = config or CleaningConfig()
    removed: dict[str, int] = {}

    def drop(frame: pl.DataFrame, keep: pl.Expr, reason: str) -> pl.DataFrame:
        kept = frame.filter(keep)
        if frame.height - kept.height:
            removed[reason] = removed.get(reason, 0) + frame.height - kept.height
        return kept

    expiries = raw.frame["expiry"].unique().to_list()
    years = {e: year_fraction(raw.captured_at, e) for e in expiries}
    frame = raw.frame.select(
        "expiry",
        pl.col("expiry").replace_strict(years, return_dtype=pl.Float64).alias("expiry_years"),
        pl.when(pl.col("option_type") == "C").then(pl.lit("call")).otherwise(pl.lit("put"))
        .alias("option_type"),
        "strike",
        pl.col("bid").fill_null(0.0),
        pl.col("ask").fill_null(0.0),
        pl.col("volume").fill_null(0.0),
        pl.col("openInterest").fill_null(0.0).alias("open_interest"),
    ).with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))  # fmt: skip

    frame = drop(frame, pl.col("expiry_years") * 365 >= config.min_days, "expiry under 7 days")
    frame = drop(frame, (pl.col("bid") > 0) & (pl.col("ask") > pl.col("bid")), "one-sided quote")
    spread_ok = (pl.col("ask") - pl.col("bid")) <= config.max_spread_ratio * pl.col("mid")
    frame = drop(frame, spread_ok, "wide spread")
    frame = drop(frame, pl.col("mid") >= config.min_mid, "mid below minimum")

    forwards = _fit_forwards(frame, raw.spot, curve, config)
    frame = drop(frame, pl.col("expiry").is_in(list(forwards)), "no parity forward")
    frame = frame.with_columns(
        pl.col("expiry").replace_strict({e: f.forward for e, f in forwards.items()},
                                        return_dtype=pl.Float64).alias("forward"),
        pl.col("expiry").replace_strict({e: f.discount_factor for e, f in forwards.items()},
                                        return_dtype=pl.Float64).alias("discount_factor"),
    )  # fmt: skip
    otm = pl.when(pl.col("option_type") == "call").then(pl.col("strike") >= pl.col("forward"))
    frame = drop(frame, otm.otherwise(pl.col("strike") < pl.col("forward")), "in the money")

    frame = frame.with_columns(
        pl.Series("implied_vol", _implied_vols(frame), dtype=pl.Float64),
        (pl.col("strike") / pl.col("forward")).log().alias("log_moneyness"),
    )
    frame = drop(frame, pl.col("implied_vol").is_not_nan(), "no implied vol")

    atm = _atm_vols(frame)
    frame = frame.with_columns(
        pl.col("expiry").replace_strict(atm, return_dtype=pl.Float64).alias("_atm_vol")
    )
    width = config.max_abs_sd * pl.col("_atm_vol") * pl.col("expiry_years").sqrt()
    frame = drop(frame, pl.col("log_moneyness").abs() <= width, "beyond 4 sd")

    frame = frame.drop("_atm_vol").sort("expiry", "strike").select(
        "expiry", "expiry_years", "option_type", "strike", "bid", "ask", "mid", "forward",
        "discount_factor", "log_moneyness", "implied_vol", "volume", "open_interest",
    )  # fmt: skip
    return CleanChain(raw=raw, frame=frame, forwards=forwards, removed=removed, config=config)


def _fit_forwards(
    frame: pl.DataFrame, spot: float, curve: ZeroCurve, config: CleaningConfig
) -> dict[date, ForwardFit]:
    """Per expiry, the parity forward over the strikes nearest spot, DF from the curve."""
    out: dict[date, ForwardFit] = {}
    for expiry in sorted(frame["expiry"].unique().to_list()):
        s = frame.filter(pl.col("expiry") == expiry)
        calls = s.filter(pl.col("option_type") == "call").select("strike", pl.col("mid").alias("c"))
        puts = s.filter(pl.col("option_type") == "put").select("strike", pl.col("mid").alias("p"))
        pairs = calls.join(puts, on="strike").with_columns(
            (pl.col("strike") - spot).abs().alias("distance")
        )
        near = pairs.sort("distance").head(config.parity_strikes)
        t = float(s["expiry_years"][0])
        try:
            out[expiry] = forward_given_discount_factor(
                near["strike"].to_numpy(),
                near["c"].to_numpy(),
                near["p"].to_numpy(),
                curve.discount_factor(t),
            )
        except ValueError:
            continue
    return out


def _implied_vols(frame: pl.DataFrame) -> list[float]:
    vols = []
    for row in frame.iter_rows(named=True):
        try:
            vol = implied_vol(
                row["option_type"] == "call",
                row["mid"],
                row["forward"],
                row["strike"],
                row["expiry_years"],
                row["discount_factor"],
            )
        except NoImpliedVolError:
            vol = math.nan
        vols.append(vol)
    return vols


def _atm_vols(frame: pl.DataFrame) -> dict[date, float]:
    """Implied vol at the forward per expiry, linear in log-moneyness between strikes."""
    out: dict[date, float] = {}
    for expiry in frame["expiry"].unique().to_list():
        s = frame.filter(pl.col("expiry") == expiry).sort("log_moneyness")
        out[expiry] = float(
            np.interp(0.0, s["log_moneyness"].to_numpy(), s["implied_vol"].to_numpy())
        )
    return out
