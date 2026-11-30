"""Contract: the MCP tool input models in ai/ match the API's request models (D-36).

ai/ may not import api/ (D-33), so the tools keep their own Pydantic models.
These tests may import both, and fail if the two drift apart: same fields, same
required fields, same allowed values, and every valid tool input is accepted by
the API unchanged.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter

from deskgraph.ai import tool_schemas as ai
from deskgraph.api import quotes as api_quotes
from deskgraph.api import schemas as api
from tests.api.conftest import AUTOCALLABLE, BARRIER, EUROPEAN, FAST_MC, MARKET

PAIRS: list[tuple[type[BaseModel], type[BaseModel]]] = [
    (ai.MarketInput, api.MarketIn),
    (ai.EuropeanInput, api.EuropeanIn),
    (ai.BarrierInput, api.BarrierIn),
    (ai.AutocallableInput, api.AutocallableIn),
    (ai.MCInput, api.MCSettings),
]


def schema(model: type[BaseModel]) -> dict[str, Any]:
    out: dict[str, Any] = model.model_json_schema()
    return out


@pytest.mark.parametrize(("tool", "endpoint"), PAIRS, ids=lambda m: m.__name__)
def test_same_fields_and_required_fields(tool: type[BaseModel], endpoint: type[BaseModel]) -> None:
    tool_schema, api_schema = schema(tool), schema(endpoint)
    assert tool_schema["properties"].keys() == api_schema["properties"].keys()
    assert set(tool_schema.get("required", [])) == set(api_schema.get("required", []))


def allowed_values(model: type[BaseModel]) -> dict[str, list[Any]]:
    """Per field, the values an enum, literal or constant allows (inline or via $ref)."""
    full = schema(model)
    defs = full.get("$defs", {})
    out: dict[str, list[Any]] = {}
    for name, prop in full["properties"].items():
        if "$ref" in prop:
            prop = defs[prop["$ref"].rsplit("/", 1)[-1]]
        if "enum" in prop:
            out[name] = sorted(prop["enum"])
        elif "const" in prop:
            out[name] = [prop["const"]]
    return out


@pytest.mark.parametrize(("tool", "endpoint"), PAIRS, ids=lambda m: m.__name__)
def test_same_allowed_values(tool: type[BaseModel], endpoint: type[BaseModel]) -> None:
    assert allowed_values(tool) == allowed_values(endpoint)


def test_quote_details_match_the_quote_request() -> None:
    price_fields = set(schema(api.PriceRequest)["properties"]) - {"greeks"}
    quote_fields = set(schema(api_quotes.QuoteRequest)["properties"]) - {"greeks"}
    assert set(schema(ai.QuoteDetails)["properties"]) == quote_fields - price_fields


@pytest.mark.parametrize("instrument", [EUROPEAN, BARRIER, AUTOCALLABLE])
def test_a_valid_tool_input_is_accepted_by_the_api_unchanged(instrument: dict[str, Any]) -> None:
    tool_instrument = TypeAdapter(ai.InstrumentInput).validate_python(instrument)
    body = {
        "instrument": tool_instrument.model_dump(mode="json"),
        "market": ai.MarketInput.model_validate(MARKET).model_dump(mode="json"),
        "mc": ai.MCInput.model_validate(FAST_MC).model_dump(mode="json"),
    }
    request = api.PriceRequest.model_validate(body)
    assert request.instrument.model_dump(mode="json") == tool_instrument.model_dump(mode="json")
