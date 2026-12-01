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
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from deskgraph.ai.guardrails import mask_pii, screen_documents

if TYPE_CHECKING:
    from deskgraph.ai.models import StructuredModel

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


# --- parsing: the model reads, code decides -------------------------------------------

SYSTEM_PROMPT = (
    "You extract a request for quote (RFQ) for equity derivatives from a salesperson's "
    "message into the given schema.\n"
    "\n"
    "Fill a field only when the message states it, and leave every other field null. "
    "A missing field leads to a follow-up question; a guessed one leads to a wrong price.\n"
    "\n"
    "Conventions:\n"
    "- underlying: the exchange ticker; map a well-known company name to its US ticker "
    "(Apple is AAPL).\n"
    "- product: european for a plain call or put; barrier for a knock-in or knock-out "
    "option; autocallable for an autocall note.\n"
    "- Levels and strikes are fractions of spot: strike 105% is 1.05, a 60% KI is 0.6, "
    "ATM is 1.0.\n"
    "- notional in currency units: 5m, 5mm and 5 million are 5000000; 500k is 500000.\n"
    "- A bare amount written Nm (6m, 10mm) can mean months or millions. If the tenor is "
    "stated elsewhere, it is the notional. Directly before the product (a 6m put) it is "
    "the tenor. If a single Nm could be either, leave both tenor_years and notional null.\n"
    "- tenor_years in years: 18 months is 1.5, a 6-month trade is 0.5.\n"
    "- coupon_pa is the annual rate: 8% p.a. is 0.08. A coupon quoted per period is "
    "annualised: 2% quarterly is 0.08, 1.5% per month is 0.18.\n"
    "- knock_in_monitoring: daily when observed daily or continuously; at_maturity for "
    "a European barrier or one observed at maturity; null when not stated.\n"
    "- barrier_type needs both the direction (up or down) and in or out; if either is "
    "not stated, leave it null.\n"
    "- A barrier option's knock-in or knock-out level is barrier_pct; an autocallable's "
    "knock-in is knock_in_level.\n"
)

_FIELD_NAMES = {
    "underlying": "the underlying (ticker)",
    "product": "the product (European option, barrier option or autocallable)",
    "notional": "the notional",
    "tenor_years": "the tenor",
    "option_type": "call or put",
    "strike_pct": "the strike (% of spot)",
    "barrier_type": "the barrier type (up or down, in or out)",
    "barrier_pct": "the barrier level (% of spot)",
    "autocall_level": "the autocall level (% of spot)",
    "knock_in_level": "the knock-in level (% of spot)",
    "coupon_pa": "the coupon (% per annum)",
    "observation_frequency": "the observation frequency",
}

# Absorbs float noise in tenor × observations per year (0.25 × 4 is exactly 1).
_OBSERVATION_TOLERANCE = 1e-9


class FollowUp(BaseModel):
    """What to ask the client before the request can be priced."""

    model_config = ConfigDict(frozen=True)

    rfq: RFQ
    missing: list[str]
    problems: list[str]
    question: str


def extract_rfq(text: str, model: StructuredModel) -> RFQ:
    """The model's reading of the request; no rules applied yet.

    Pasted documents are screened first, so a planted line can't change the terms
    (D-53), then personal data (emails, phone numbers, account details) is masked
    (D-51); trade terms are untouched, so the extraction is unaffected.
    """
    safe = mask_pii(screen_documents(text).text).text
    return model.extract(system=SYSTEM_PROMPT, text=safe, schema=RFQ)


def parse_rfq(text: str, model: StructuredModel) -> RFQ | FollowUp:
    """A complete, valid RFQ, or the follow-up question that would make it one."""
    rfq = extract_rfq(text, model)
    missing = missing_fields(rfq)
    problems = check_rules(rfq)
    if not missing and not problems:
        return rfq
    question = _question(missing, problems)
    return FollowUp(rfq=rfq, missing=missing, problems=problems, question=question)


def check_rules(rfq: RFQ) -> list[str]:
    """Desk rules on the stated fields; each problem is a sentence for the client.

    - Knock-in strictly below the autocall level (D-19 keeps core looser).
    - A barrier starts on the far side of spot: down below 100%, up above it.
      Otherwise it is hit on the trade date (D-20).
    - The tenor holds at least one observation date.
    """
    problems = []
    ki, autocall = rfq.knock_in_level, rfq.autocall_level
    if ki is not None and autocall is not None and ki >= autocall:
        problems.append(
            f"The knock-in level ({ki:.0%}) must be below the autocall level ({autocall:.0%})."
        )
    if rfq.barrier_type is not None and rfq.barrier_pct is not None:
        is_down = rfq.barrier_type in (BarrierType.DOWN_IN, BarrierType.DOWN_OUT)
        level = rfq.barrier_pct
        if is_down and level >= 1.0:
            problems.append(f"A down barrier must be below spot, got {level:.0%}.")
        if not is_down and level <= 1.0:
            problems.append(f"An up barrier must be above spot, got {level:.0%}.")
    frequency, tenor = rfq.observation_frequency, rfq.tenor_years
    if (
        frequency is not None
        and tenor is not None
        and tenor * frequency.per_year < 1.0 - _OBSERVATION_TOLERANCE
    ):
        problems.append(
            f"A {tenor:g}-year note with {frequency.value.replace('_', '-')} "
            "observations has no observation date."
        )
    return problems


def _question(missing: list[str], problems: list[str]) -> str:
    parts = []
    if missing:
        fields = [_FIELD_NAMES[name] for name in missing]
        listed = fields[0] if len(fields) == 1 else ", ".join(fields[:-1]) + " and " + fields[-1]
        parts.append(f"To price this I need {listed}.")
    parts.extend(problems)
    return " ".join(parts)
