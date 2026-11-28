"""Model routing config and the Bedrock structured-output adapter (fake client, no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AnthropicBedrockMantle

from deskgraph.ai.models import (
    LARGE_MODEL_DEFAULT,
    SMALL_MODEL_DEFAULT,
    BedrockModel,
    ModelConfig,
    ModelOutputError,
    ModelRefusalError,
)
from deskgraph.ai.rfq import RFQ


def test_defaults_are_the_agreed_models() -> None:
    # P-14 → D-29: Haiku 5.5 parses, Opus 5.5 reasons; Bedrock IDs carry "anthropic.".
    config = ModelConfig.from_env({})
    assert (config.small, config.large) == (SMALL_MODEL_DEFAULT, LARGE_MODEL_DEFAULT)
    assert SMALL_MODEL_DEFAULT == "anthropic.claude-haiku-5-5"
    assert LARGE_MODEL_DEFAULT == "anthropic.claude-opus-5-5"
    assert config.aws_region is None
    assert config.aws_profile is None


def test_environment_overrides() -> None:
    config = ModelConfig.from_env(
        {
            "DESKGRAPH_MODEL_SMALL": "anthropic.claude-sonnet-5-5",
            "DESKGRAPH_MODEL_LARGE": "anthropic.claude-fable-5-2",
            "AWS_REGION": "eu-west-1",
            "AWS_PROFILE": "desk",
        }
    )
    assert config.small == "anthropic.claude-sonnet-5-5"
    assert config.large == "anthropic.claude-fable-5-2"
    assert (config.aws_region, config.aws_profile) == ("eu-west-1", "desk")


class FakeMessages:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.response


def model_with(response: SimpleNamespace) -> tuple[BedrockModel, FakeMessages]:
    messages = FakeMessages(response)
    client = cast(AnthropicBedrockMantle, SimpleNamespace(messages=messages))
    return BedrockModel("anthropic.claude-haiku-5-5", client), messages


def reply(**fields: object) -> SimpleNamespace:
    defaults: dict[str, object] = {
        "stop_reason": "end_turn",
        "stop_details": None,
        "parsed_output": RFQ(underlying="SPY"),
    }
    return SimpleNamespace(**(defaults | fields))


def test_extract_sends_schema_system_text_and_low_effort() -> None:
    model, messages = model_with(reply())
    out = model.extract(system="rules", text="Price SPY", schema=RFQ)
    assert out == RFQ(underlying="SPY")
    (call,) = messages.calls
    assert call["model"] == "anthropic.claude-haiku-5-5"
    assert call["system"] == "rules"
    assert call["messages"] == [{"role": "user", "content": "Price SPY"}]
    assert call["output_format"] is RFQ
    assert call["output_config"] == {"effort": "low"}
    assert "temperature" not in call  # sampling parameters are rejected on current models


def test_refusal_raises_with_its_category() -> None:
    details = SimpleNamespace(category="cyber", explanation="declined")
    model, _ = model_with(reply(stop_reason="refusal", stop_details=details, parsed_output=None))
    with pytest.raises(ModelRefusalError, match="cyber"):
        model.extract(system="s", text="t", schema=RFQ)


@pytest.mark.parametrize(("stop_reason", "parsed"), [("max_tokens", None), ("end_turn", None)])
def test_missing_structured_output_raises(stop_reason: str, parsed: object) -> None:
    model, _ = model_with(reply(stop_reason=stop_reason, parsed_output=parsed))
    with pytest.raises(ModelOutputError, match=stop_reason):
        model.extract(system="s", text="t", schema=RFQ)
