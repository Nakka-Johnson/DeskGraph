"""API request schemas: JSON in, frozen core types out; core validation surfaces as 422s."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from deskgraph.api.schemas import (
    DEFAULT_N_PATHS,
    DEFAULT_SEED,
    MAX_N_PATHS,
    InstrumentIn,
    MarketIn,
    MCSettings,
    PriceRequest,
)
from deskgraph.core.instruments import (
    Autocallable,
    Barrier,
    BarrierType,
    European,
    Monitoring,
    OptionType,
)
from deskgraph.core.market import MarketInputs
from deskgraph.core.monte_carlo import MCConfig

INSTRUMENT: TypeAdapter[Any] = TypeAdapter(InstrumentIn)

MARKET = {"spot": 100.0, "rate": 0.05, "div_yield": 0.01, "vol": 0.2}
EUROPEAN = {"product": "european", "option_type": "call", "strike": 105.0, "expiry": 1.0}
BARRIER = {
    "product": "barrier",
    "option_type": "put",
    "strike": 100.0,
    "expiry": 0.5,
    "barrier": 80.0,
    "barrier_type": "down_in",
}
AUTOCALLABLE = {
    "product": "autocallable",
    "expiry": 1.0,
    "observation_times": [0.25, 0.5, 0.75, 1.0],
    "autocall_level": 1.0,
    "coupon": 0.02,
    "knock_in_level": 0.6,
    "knock_in_monitoring": "daily",
}


def test_market_converts_to_core_with_the_same_snapshot_id() -> None:
    market = MarketIn.model_validate(MARKET).to_core()
    assert market == MarketInputs(spot=100.0, rate=0.05, div_yield=0.01, vol=0.2)
    assert market.snapshot_id == MarketInputs(100.0, 0.05, 0.01, 0.2).snapshot_id


def test_integers_in_json_are_accepted_as_numbers() -> None:
    market = MarketIn.model_validate({"spot": 100, "rate": 0, "div_yield": 0, "vol": 0.2})
    assert market.to_core().spot == 100.0


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (EUROPEAN, European(OptionType.CALL, 105.0, 1.0)),
        (BARRIER, Barrier(OptionType.PUT, 100.0, 0.5, 80.0, BarrierType.DOWN_IN)),
        (
            AUTOCALLABLE,
            Autocallable(1.0, (0.25, 0.5, 0.75, 1.0), 1.0, 0.02, 0.6, Monitoring.DAILY),
        ),
        (
            AUTOCALLABLE | {"initial_spot": 95.0},
            Autocallable(1.0, (0.25, 0.5, 0.75, 1.0), 1.0, 0.02, 0.6, Monitoring.DAILY, 95.0),
        ),
    ],
)
def test_instruments_convert_to_core(payload: dict[str, object], expected: object) -> None:
    assert INSTRUMENT.validate_python(payload).to_core() == expected


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (EUROPEAN | {"strike": -1.0}, "strike"),
        (EUROPEAN | {"option_type": "straddle"}, "option_type"),
        (EUROPEAN | {"product": "variance_swap"}, "product"),
        (EUROPEAN | {"notional": 1e6}, "notional"),  # unknown fields are refused
        (BARRIER | {"barrier_type": "sideways"}, "barrier_type"),
        # core rules surface as validation errors too
        (AUTOCALLABLE | {"knock_in_level": 1.1}, "knock_in_level"),
        (AUTOCALLABLE | {"observation_times": [0.5, 0.25, 1.0]}, "strictly increasing"),
        (AUTOCALLABLE | {"observation_times": [0.5, 0.9]}, "must equal expiry"),
    ],
)
def test_invalid_instruments_are_refused(payload: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        INSTRUMENT.validate_python(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [("spot", 0.0), ("vol", -0.1), ("rate", float("nan")), ("spot", float("inf"))],
)
def test_invalid_market_is_refused(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        MarketIn.model_validate(MARKET | {field: value})


def test_mc_settings_default_and_convert() -> None:
    settings = MCSettings()
    assert (settings.n_paths, settings.seed) == (DEFAULT_N_PATHS, DEFAULT_SEED)
    assert settings.to_core() == MCConfig(n_paths=DEFAULT_N_PATHS, seed=DEFAULT_SEED)


@pytest.mark.parametrize(
    "payload",
    [{"n_paths": 3}, {"n_paths": 2}, {"n_paths": MAX_N_PATHS + 2}, {"seed": -1}, {"seed": 1.5}],
)
def test_invalid_mc_settings_are_refused(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MCSettings.model_validate(payload)


def test_price_request_defaults() -> None:
    request = PriceRequest.model_validate({"instrument": EUROPEAN, "market": MARKET})
    assert request.method == "auto"
    assert request.mc == MCSettings()
    assert request.greeks is False


def test_black_scholes_is_refused_for_path_dependent_products() -> None:
    with pytest.raises(ValidationError, match="black_scholes"):
        PriceRequest.model_validate(
            {"instrument": BARRIER, "market": MARKET, "method": "black_scholes"}
        )
