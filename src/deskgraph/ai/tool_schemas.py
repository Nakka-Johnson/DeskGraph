"""Input models for the MCP tools; they mirror the API's request models (D-36).

The AI layer can't import the API layer (D-33), so the tools keep their own
copy. ``tests/ai/test_tool_schemas.py`` checks the two stay identical in
fields, required fields and allowed values, and that every valid tool input is
accepted by the API unchanged. Here only types and ranges are checked; product
rules (observation dates, knock-in below autocall, ...) are the API's, and a
breach comes back to the model as the API's 422 message.

Units are the API's (docs/WHEN_IN_DOUBT.md): strikes and barrier levels are
absolute prices; autocallable levels are fractions of the initial spot; the
coupon is per observation period; times are year fractions; rates, yields and
vols are decimals per year. An RFQ's percent-of-spot strike becomes
``strike_pct × spot``, and its annual coupon becomes ``coupon_pa / per_year``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt

Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveNumber = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
NonNegativeNumber = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]

OptionType = Literal["call", "put"]
BarrierType = Literal["down_in", "down_out", "up_in", "up_out"]
Monitoring = Literal["daily", "at_maturity"]
Method = Literal["auto", "black_scholes", "monte_carlo"]


class _Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MarketInput(_Input):
    spot: PositiveNumber = Field(description="Underlying price, currency units")
    rate: Number = Field(description="Continuously compounded, decimal per year")
    div_yield: Number = Field(description="Continuously compounded, decimal per year")
    vol: PositiveNumber = Field(description="Decimal per year, 0.20 = 20%")


class EuropeanInput(_Input):
    product: Literal["european"]
    option_type: OptionType
    strike: PositiveNumber = Field(description="Absolute price")
    expiry: PositiveNumber = Field(description="Years")


class BarrierInput(_Input):
    product: Literal["barrier"]
    option_type: OptionType
    strike: PositiveNumber = Field(description="Absolute price")
    expiry: PositiveNumber = Field(description="Years")
    barrier: PositiveNumber = Field(description="Absolute price, monitored daily")
    barrier_type: BarrierType


class AutocallableInput(_Input):
    product: Literal["autocallable"]
    expiry: PositiveNumber = Field(description="Years")
    observation_times: tuple[PositiveNumber, ...] = Field(
        min_length=1, description="Years, strictly increasing, last equals expiry"
    )
    autocall_level: NonNegativeNumber = Field(description="Fraction of initial spot")
    coupon: NonNegativeNumber = Field(description="Per observation period, fraction of notional")
    knock_in_level: NonNegativeNumber = Field(description="Fraction of initial spot")
    knock_in_monitoring: Monitoring
    initial_spot: PositiveNumber | None = Field(
        default=None, description="Fixing S0; null for a note struck at pricing time"
    )


InstrumentInput = Annotated[
    EuropeanInput | BarrierInput | AutocallableInput, Field(discriminator="product")
]


class MCInput(_Input):
    """Monte Carlo path count and seed; they and the inputs fix the price exactly."""

    n_paths: StrictInt = Field(default=200_000, le=2_000_000)
    seed: StrictInt = Field(default=42, ge=0)


class QuoteDetails(_Input):
    underlying: str = Field(pattern=r"^[A-Z][A-Z0-9.]{0,9}$", description="e.g. SPY")
    notional: PositiveNumber = Field(description="Currency units")
    rfq: dict[str, JsonValue] | None = Field(
        default=None, description="The client request this quote answers, kept for the record"
    )
