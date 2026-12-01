"""ZeroCurve: continuous zero rates, linear in time, flat beyond the ends (D-63)."""

from __future__ import annotations

import math

import pytest

from deskgraph.core.curve import ZeroCurve

CURVE = ZeroCurve(tenors=(0.25, 1.0, 2.0), rates=(0.043, 0.045, 0.046))


def test_rates_interpolate_linearly_and_extrapolate_flat() -> None:
    assert CURVE.rate(0.25) == pytest.approx(0.043)
    assert CURVE.rate(0.625) == pytest.approx(0.044)  # halfway between 0.25 and 1.0
    assert CURVE.rate(0.01) == pytest.approx(0.043)
    assert CURVE.rate(10.0) == pytest.approx(0.046)


def test_discount_factor_is_exp_minus_rt() -> None:
    assert CURVE.discount_factor(1.5) == pytest.approx(math.exp(-0.0455 * 1.5))
    assert CURVE.discount_factor(0.0) == 1.0


@pytest.mark.parametrize(
    ("tenors", "rates", "message"),
    [
        ((0.25, 1.0), (0.04,), "same length"),
        ((1.0, 0.25), (0.04, 0.05), "increasing"),
        ((), (), "at least one"),
        ((0.0, 1.0), (0.04, 0.05), "tenors"),
    ],
)
def test_invalid_curves_are_refused(
    tenors: tuple[float, ...], rates: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ZeroCurve(tenors=tenors, rates=rates)
