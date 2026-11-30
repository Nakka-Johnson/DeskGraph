"""Request and response models for pricing; they convert to and from the core types.

Units are the core's (docs/WHEN_IN_DOUBT.md): vanilla and barrier strikes and
barrier levels are absolute prices; autocallable levels are fractions of the
initial spot and the coupon is per observation period; times are year
fractions; rates, yields and vols are decimals per year. Converting an RFQ
(percent of spot, coupon per annum) into these terms is the caller's job.

Validation happens twice on purpose: field types and ranges here, then the core
constructor's own rules (strictly increasing observations, knock-in not above
the autocall level, ...), so a request the core would refuse is a 422, never a
500. Numbers must be JSON numbers: integers are accepted, strings are not.

Monte Carlo settings expose only ``n_paths`` and ``seed``. Antithetic variates,
the control variate and the 252-steps-per-year grid are fixed by the engine
version, so the lineage fields are enough to reproduce a price.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from deskgraph.api.lineage import Lineage, PricingMethod
from deskgraph.core.instruments import (
    Autocallable,
    Barrier,
    BarrierType,
    European,
    Instrument,
    Monitoring,
    OptionType,
)
from deskgraph.core.market import MarketInputs
from deskgraph.core.monte_carlo import MCConfig
from deskgraph.core.results import Greeks

DEFAULT_N_PATHS = 200_000
DEFAULT_SEED = 42
MAX_N_PATHS = 2_000_000  # keeps one request to seconds, not minutes

Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveNumber = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
NonNegativeNumber = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MarketIn(_Model):
    """Flat market inputs; ``snapshot_id`` is the content hash of these values (D-11)."""

    spot: PositiveNumber = Field(description="Underlying price, currency units")
    rate: Number = Field(description="Continuously compounded, decimal per year")
    div_yield: Number = Field(description="Continuously compounded, decimal per year")
    vol: PositiveNumber = Field(description="Decimal per year, 0.20 = 20%")

    def to_core(self) -> MarketInputs:
        return MarketInputs(spot=self.spot, rate=self.rate, div_yield=self.div_yield, vol=self.vol)


class _InstrumentIn(_Model):
    def to_core(self) -> Instrument:
        raise NotImplementedError

    @model_validator(mode="after")
    def _core_rules(self) -> Self:
        self.to_core()  # the core constructor's ValueError becomes a validation error
        return self


class EuropeanIn(_InstrumentIn):
    product: Literal["european"]
    option_type: OptionType
    strike: PositiveNumber = Field(description="Absolute price")
    expiry: PositiveNumber = Field(description="Years")

    def to_core(self) -> European:
        return European(self.option_type, self.strike, self.expiry)


class BarrierIn(_InstrumentIn):
    product: Literal["barrier"]
    option_type: OptionType
    strike: PositiveNumber = Field(description="Absolute price")
    expiry: PositiveNumber = Field(description="Years")
    barrier: PositiveNumber = Field(description="Absolute price, monitored daily")
    barrier_type: BarrierType

    def to_core(self) -> Barrier:
        return Barrier(self.option_type, self.strike, self.expiry, self.barrier, self.barrier_type)


class AutocallableIn(_InstrumentIn):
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

    def to_core(self) -> Autocallable:
        return Autocallable(
            expiry=self.expiry,
            observation_times=self.observation_times,
            autocall_level=self.autocall_level,
            coupon=self.coupon,
            knock_in_level=self.knock_in_level,
            knock_in_monitoring=self.knock_in_monitoring,
            initial_spot=self.initial_spot,
        )


InstrumentIn = Annotated[EuropeanIn | BarrierIn | AutocallableIn, Field(discriminator="product")]


class MCSettings(_Model):
    """Monte Carlo path count and seed; with the inputs they fix the price exactly."""

    n_paths: StrictInt = Field(default=DEFAULT_N_PATHS, le=MAX_N_PATHS)
    seed: StrictInt = Field(default=DEFAULT_SEED, ge=0)

    @model_validator(mode="after")
    def _core_rules(self) -> Self:
        self.to_core()  # even path count, at least 2 independent samples
        return self

    def to_core(self) -> MCConfig:
        return MCConfig(n_paths=self.n_paths, seed=self.seed)


Method = Literal["auto", "black_scholes", "monte_carlo"]


class PriceRequest(_Model):
    """Price one instrument. ``auto`` uses Black-Scholes for Europeans, Monte Carlo otherwise."""

    instrument: InstrumentIn
    market: MarketIn
    method: Method = "auto"
    mc: MCSettings = Field(default_factory=MCSettings)
    greeks: StrictBool = False

    @model_validator(mode="after")
    def _method_fits_product(self) -> Self:
        if self.method == "black_scholes" and not isinstance(self.instrument, EuropeanIn):
            raise ValueError(
                f"black_scholes prices European options only, not a {self.instrument.product}; "
                "use monte_carlo or auto"
            )
        return self

    def resolved_method(self) -> PricingMethod:
        if self.method != "auto":
            return self.method
        return "black_scholes" if isinstance(self.instrument, EuropeanIn) else "monte_carlo"


class GreeksOut(_Model):
    """Greeks in core units: delta and gamma per 1.00 of spot, vega per 1.00 of vol,
    theta per year, rho per 1.00 of rate."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    @classmethod
    def from_core(cls, greeks: Greeks) -> GreeksOut:
        return cls(
            delta=greeks.delta,
            gamma=greeks.gamma,
            vega=greeks.vega,
            theta=greeks.theta,
            rho=greeks.rho,
        )


class PriceResult(_Model):
    """A price per unit underlying (per unit notional for autocallables).

    ``std_error`` and ``greeks_std_error`` are the Monte Carlo standard errors;
    None for closed-form results (D-22: every bump greek comes with one).
    """

    method: PricingMethod
    price: float
    std_error: float | None
    greeks: GreeksOut | None = None
    greeks_std_error: GreeksOut | None = None


class PriceResponse(PriceResult):
    lineage: Lineage
