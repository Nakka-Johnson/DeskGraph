"""RFQ schema: what the parser must produce, and which missing fields need a follow-up."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from deskgraph.ai.rfq import (
    RFQ,
    BarrierType,
    KnockInMonitoring,
    ObservationFrequency,
    OptionType,
    Product,
    missing_fields,
)

AUTOCALLABLE = RFQ(
    underlying="SPY",
    product=Product.AUTOCALLABLE,
    notional=5_000_000,
    tenor_years=1.0,
    autocall_level=1.0,
    knock_in_level=0.6,
    coupon_pa=0.08,
    observation_frequency=ObservationFrequency.QUARTERLY,
)


def test_every_field_is_optional_so_the_parser_can_leave_unknowns_empty() -> None:
    empty = RFQ()
    assert all(value is None for value in empty.model_dump().values())
    assert "required" not in RFQ.model_json_schema()


def test_rfq_is_frozen() -> None:
    with pytest.raises(ValidationError):
        AUTOCALLABLE.notional = 1.0  # type: ignore[misc]


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="currency"):
        RFQ.model_validate({"currency": "USD"})


def test_underlying_is_normalised_to_an_upper_case_ticker() -> None:
    assert RFQ(underlying=" spy ").underlying == "SPY"
    assert RFQ(underlying="brk.b").underlying == "BRK.B"


@pytest.mark.parametrize("ticker", ["", "S P Y", "SPY!", "TOOLONGTICKER"])
def test_bad_tickers_are_rejected(ticker: str) -> None:
    with pytest.raises(ValidationError, match="underlying"):
        RFQ(underlying=ticker)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("notional", 0.0),
        ("notional", -1.0),
        ("tenor_years", 0.0),
        ("strike_pct", 0.0),
        ("barrier_pct", -0.5),
        ("autocall_level", -0.1),
        ("knock_in_level", -0.1),
        ("coupon_pa", -0.01),
        ("notional", math.nan),
        ("tenor_years", math.inf),
    ],
)
def test_bad_numbers_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        RFQ.model_validate({field: value})


@pytest.mark.parametrize("value", [True, "5000000"])
def test_numbers_must_be_numbers(value: object) -> None:
    # Strict numbers: a bool or a numeric string from the model is an error, not a guess.
    with pytest.raises(ValidationError, match="notional"):
        RFQ.model_validate({"notional": value})


def test_integers_are_accepted_as_numbers() -> None:
    assert RFQ.model_validate({"notional": 5_000_000}).notional == 5_000_000.0


def test_enums_parse_from_their_json_values() -> None:
    rfq = RFQ.model_validate_json(
        '{"product": "barrier", "option_type": "put", "barrier_type": "down_in",'
        ' "observation_frequency": "semi_annual", "knock_in_monitoring": "at_maturity"}'
    )
    assert rfq.product is Product.BARRIER
    assert rfq.option_type is OptionType.PUT
    assert rfq.barrier_type is BarrierType.DOWN_IN
    assert rfq.observation_frequency is ObservationFrequency.SEMI_ANNUAL
    assert rfq.knock_in_monitoring is KnockInMonitoring.AT_MATURITY


@pytest.mark.parametrize(
    ("frequency", "per_year"),
    [
        (ObservationFrequency.MONTHLY, 12),
        (ObservationFrequency.QUARTERLY, 4),
        (ObservationFrequency.SEMI_ANNUAL, 2),
        (ObservationFrequency.ANNUAL, 1),
    ],
)
def test_observation_frequency_per_year(frequency: ObservationFrequency, per_year: int) -> None:
    assert frequency.per_year == per_year


# --- missing fields: what triggers a follow-up question -----------------------------


def test_empty_rfq_misses_the_common_fields() -> None:
    assert missing_fields(RFQ()) == ["notional", "product", "tenor_years", "underlying"]


def test_complete_autocallable_misses_nothing() -> None:
    # Knock-in monitoring is not required: when unstated it defaults to at maturity.
    assert AUTOCALLABLE.knock_in_monitoring is None
    assert missing_fields(AUTOCALLABLE) == []


def test_autocallable_without_coupon_or_frequency() -> None:
    rfq = AUTOCALLABLE.model_copy(update={"coupon_pa": None, "observation_frequency": None})
    assert missing_fields(rfq) == ["coupon_pa", "observation_frequency"]


def test_barrier_option_needs_type_level_strike_and_option_type() -> None:
    rfq = RFQ(underlying="QQQ", product=Product.BARRIER, notional=2e6, tenor_years=1.0)
    assert missing_fields(rfq) == ["barrier_pct", "barrier_type", "option_type", "strike_pct"]


def test_european_needs_option_type_and_strike() -> None:
    rfq = RFQ(underlying="IWM", product=Product.EUROPEAN, notional=1e6, tenor_years=0.25,
              option_type=OptionType.PUT)  # fmt: skip
    assert missing_fields(rfq) == ["strike_pct"]


def test_unknown_product_asks_for_the_product_first() -> None:
    # Product-specific fields can't be listed until the product is known.
    rfq = RFQ(underlying="NVDA", notional=2e6, tenor_years=1.0, strike_pct=1.0)
    assert missing_fields(rfq) == ["product"]
