"""Discount curves from the US Treasury daily par yield curve (D-63).

Source: the Treasury's official daily CSV (no key, full history), one file per
year, cached in ``data/raw/rates/treasury_par_<YEAR>.csv``. Tenors run from
1 month to 30 years; yields are percent, bond-equivalent (semi-annual).

Conversion to a ``ZeroCurve``: each par yield y is treated as the zero yield at
its tenor (the gap is a few basis points out to 3 years on a flat curve, the
range SPY expiries need) and converted to continuous compounding,
r = 2·ln(1 + y/2). Treasury bills and notes stand in for an OIS curve, which
has no free public source; the difference is recorded as a known approximation.

The curve for a capture is the one published for its trade date, or the last
one before it within a week (holidays).
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx2

from deskgraph.core.curve import ZeroCurve
from deskgraph.data.chains import REPO_ROOT

RATES_DIR = REPO_ROOT / "data" / "raw" / "rates"
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
MAX_STALENESS = timedelta(days=7)
_TENOR = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(Mo|Month|Yr)\s*$", re.IGNORECASE)


def parse_par_curves(text: str) -> dict[date, dict[float, float]]:
    """Par yields per date: {date: {tenor in years: yield as a decimal}}."""
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    tenors: dict[int, float] = {}
    for i, name in enumerate(header[1:], start=1):
        match = _TENOR.match(name)
        if match:
            amount = float(match[1])
            tenors[i] = amount / 12 if match[2].lower() in ("mo", "month") else amount
    out: dict[date, dict[float, float]] = {}
    for row in reader:
        if not row or not row[0].strip():
            continue
        day = datetime.strptime(row[0].strip(), "%m/%d/%Y").date()
        out[day] = {t: float(row[i]) / 100 for i, t in tenors.items() if row[i].strip()}
    return out


def to_zero_curve(par: dict[float, float]) -> ZeroCurve:
    """Par yields (bond-equivalent) to continuous zero rates, r = 2·ln(1 + y/2)."""
    tenors = sorted(par)
    return ZeroCurve(
        tenors=tuple(tenors), rates=tuple(2 * math.log(1 + par[t] / 2) for t in tenors)
    )


def treasury_curve(
    day: date,
    root: Path = RATES_DIR,
    *,
    fetch: bool = True,
    http: httpx2.Client | None = None,
) -> ZeroCurve:
    """The zero curve for ``day``: the cached year file, refreshed once if the day is missing."""
    cache = root / f"treasury_par_{day.year}.csv"
    curves = parse_par_curves(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    # Refetch when the cache doesn't reach the day yet; once it does, a missing day is
    # a holiday and the last earlier curve is the right one.
    if fetch and (not curves or max(curves) < day):
        client = http or httpx2.Client(timeout=30.0)
        response = client.get(TREASURY_URL.format(year=day.year))
        response.raise_for_status()
        root.mkdir(parents=True, exist_ok=True)
        cache.write_text(response.text, encoding="utf-8")
        curves = parse_par_curves(response.text)
    found = _latest_on_or_before(curves, day)
    if found is None:
        raise LookupError(f"no Treasury curve on or within a week before {day.isoformat()}")
    return to_zero_curve(curves[found])


def _latest_on_or_before(curves: dict[date, dict[float, float]], day: date) -> date | None:
    candidates = [d for d in curves if day - MAX_STALENESS <= d <= day]
    return max(candidates) if candidates else None
