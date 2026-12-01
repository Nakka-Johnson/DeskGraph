"""US Treasury par curves: parse, convert, cache, fetch (D-63). No network: mocked."""

from __future__ import annotations

import math
import shutil
from datetime import date
from pathlib import Path

import httpx2
import pytest

from deskgraph.data.rates import parse_par_curves, treasury_curve

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "rates"
CSV = (FIXTURES / "treasury_par_2026.csv").read_text(encoding="utf-8")


def test_parse_reads_every_tenor_as_a_year_fraction() -> None:
    curves = parse_par_curves(CSV)
    day = curves[date(2026, 11, 25)]
    assert day[1 / 12] == pytest.approx(0.0427)
    assert day[1.5 / 12] == pytest.approx(0.0427)
    assert day[0.25] == pytest.approx(0.0434)
    assert day[30.0] == pytest.approx(0.0524)
    assert len(day) == 14


def test_par_yields_become_continuous_zero_rates() -> None:
    # Bond-equivalent (semi-annual) yield y -> continuous r = 2·ln(1 + y/2).
    curve = treasury_curve(date(2026, 11, 25), root=FIXTURES, fetch=False)
    assert curve.rate(0.25) == pytest.approx(2 * math.log(1 + 0.0434 / 2))
    assert curve.rate(1.0) == pytest.approx(2 * math.log(1 + 0.0456 / 2))


def test_a_holiday_uses_the_last_curve_before_it() -> None:
    # 26 Nov 2026 is Thanksgiving: no curve published; 25 Nov is used.
    assert treasury_curve(date(2026, 11, 26), root=FIXTURES, fetch=False) == treasury_curve(
        date(2026, 11, 25), root=FIXTURES, fetch=False
    )


def test_a_day_long_after_the_cache_is_refused_without_fetching() -> None:
    with pytest.raises(LookupError, match="2026-12-15"):
        treasury_curve(date(2026, 12, 15), root=FIXTURES, fetch=False)


def test_a_missing_day_is_fetched_once_and_cached(tmp_path: Path) -> None:
    shutil.copy(FIXTURES / "treasury_par_2026.csv", tmp_path / "treasury_par_2026.csv")
    newer = CSV.replace(
        "11/30/2026,", "12/01/2026,4.30,4.30,4.31,4.33,4.41,4.51,4.65,4.75,4.75,4.77,"
        "4.84,4.94,5.36,5.32\n11/30/2026,", 1
    )  # fmt: skip
    calls: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(str(request.url))
        return httpx2.Response(200, text=newer)

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    curve = treasury_curve(date(2026, 12, 1), root=tmp_path, http=http)
    assert curve.rate(0.25) == pytest.approx(2 * math.log(1 + 0.0433 / 2))
    assert len(calls) == 1
    assert "daily_treasury_yield_curve" in calls[0]
    assert "12/01/2026" in (tmp_path / "treasury_par_2026.csv").read_text(encoding="utf-8")
    treasury_curve(date(2026, 12, 1), root=tmp_path, http=http)
    assert len(calls) == 1  # served from the cache
    treasury_curve(date(2026, 11, 26), root=tmp_path, http=http)
    assert len(calls) == 1  # a holiday inside the cached range needs no fetch
