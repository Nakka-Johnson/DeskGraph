"""RFQ schema: the typed request the parser builds from a salesperson's free text.

Conventions (units as in docs/WHEN_IN_DOUBT.md):

- ``strike_pct``, ``barrier_pct``, ``autocall_level`` and ``knock_in_level`` are
  fractions of spot at trade time: 1.0 means 100%, 0.6 means 60%.
- ``coupon_pa`` is the annual coupon rate as a decimal (0.08 = 8% p.a.). A coupon
  quoted per period is converted: 2% quarterly = 0.02 × 4 = 0.08. Mapping to a
  core ``Autocallable`` divides by ``observation_frequency.per_year``.
- ``tenor_years`` is a year fraction (18 months = 1.5); ``notional`` is in
  currency units (one currency for now).

Every field is optional, because the parser must leave a field empty rather
than guess it. ``missing_fields`` lists the required fields that are empty; the
copilot asks a follow-up question for them instead of pricing. Knock-in
monitoring is not required: when unstated it defaults to at maturity, which is
applied when the RFQ becomes an instrument and shown to the user.

These numbers are the client's own terms, read from the request; prices and
risk never come from the model (D-03).
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

_TICKER = re.compile(r"[A-Z][A-Z0-9.]{0,9}")

PositiveNumber = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
NonNegativeNumber = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class Product(StrEnum):
    EUROPEAN = "european"
    BARRIER = "barrier"
    AUTOCALLABLE = "autocallable"


class OptionType(StrEnum):
    CALL = "call"
    PUT = "put"


class BarrierType(StrEnum):
    DOWN_IN = "down_in"
    DOWN_OUT = "down_out"
    UP_IN = "up_in"
    UP_OUT = "up_out"


class ObservationFrequency(StrEnum):
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    SEMI_ANNUAL = "semi_annual"
    ANNUAL = "annual"

    @property
    def per_year(self) -> int:
        """Observation dates per year."""
        match self:
            case ObservationFrequency.MONTHLY:
                return 12
            case ObservationFrequency.QUARTERLY:
                return 4
            case ObservationFrequency.SEMI_ANNUAL:
                return 2
            case ObservationFrequency.ANNUAL:
                return 1


class KnockInMonitoring(StrEnum):
    DAILY = "daily"
    AT_MATURITY = "at_maturity"


class RFQ(BaseModel):
    """A request for quote as stated by the client; empty fields were not stated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying: str | None = Field(default=None, description="Exchange ticker, e.g. SPY")
    product: Product | None = None
    notional: PositiveNumber | None = Field(default=None, description="Currency units")
    tenor_years: PositiveNumber | None = Field(default=None, description="Years, e.g. 1.5")

    # European and barrier options
    option_type: OptionType | None = None
    strike_pct: PositiveNumber | None = Field(default=None, description="Fraction of spot")
    barrier_type: BarrierType | None = None
    barrier_pct: PositiveNumber | None = Field(default=None, description="Fraction of spot")

    # Autocallables
    autocall_level: NonNegativeNumber | None = Field(default=None, description="Fraction of spot")
    knock_in_level: NonNegativeNumber | None = Field(default=None, description="Fraction of spot")
    coupon_pa: NonNegativeNumber | None = Field(default=None, description="Annual rate, 0.08 = 8%")
    observation_frequency: ObservationFrequency | None = None
    knock_in_monitoring: KnockInMonitoring | None = None

    @field_validator("underlying")
    @classmethod
    def _normalise_ticker(cls, value: str | None) -> str | None:
        if value is None:
            return None
        ticker = value.strip().upper()
        if not _TICKER.fullmatch(ticker):
            raise ValueError(f"must be a ticker such as SPY or BRK.B, got {value!r}")
        return ticker


_COMMON_FIELDS = ("underlying", "product", "notional", "tenor_years")
_PRODUCT_FIELDS: dict[Product, tuple[str, ...]] = {
    Product.EUROPEAN: ("option_type", "strike_pct"),
    Product.BARRIER: ("option_type", "strike_pct", "barrier_type", "barrier_pct"),
    Product.AUTOCALLABLE: (
        "autocall_level",
        "knock_in_level",
        "coupon_pa",
        "observation_frequency",
    ),
}


def required_fields(product: Product | None) -> tuple[str, ...]:
    """Fields an RFQ for ``product`` must state; only the common ones while it's unknown."""
    return _COMMON_FIELDS + (_PRODUCT_FIELDS[product] if product is not None else ())


def missing_fields(rfq: RFQ) -> list[str]:
    """Required fields the request left empty, sorted; non-empty means ask a follow-up."""
    return sorted(name for name in required_fields(rfq.product) if getattr(rfq, name) is None)
