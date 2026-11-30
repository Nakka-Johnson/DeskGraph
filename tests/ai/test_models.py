"""Model routing config and the Bedrock structured-output adapter (fake client, no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import Anthropic, AnthropicBedrockMantle, AsyncAnthropic, AsyncAnthropicBedrockMantle

from deskgraph.ai.models import (
    DEFAULT_MODELS,
    ClaudeModel,
    ModelConfig,
    ModelOutputError,
    ModelRefusalError,
)
from deskgraph.ai.rfq import RFQ


def test_defaults_are_the_claude_api_and_the_agreed_models() -> None:
    # D-34: the Claude API by default; D-29: Haiku 5.5 parses, Opus 5.5 reasons.
    config = ModelConfig.from_env({})
    assert config.provider == "anthropic"
    assert (config.small, config.large) == ("claude-haiku-5-5", "claude-opus-5-5")
    assert config.aws_region is None
    assert config.aws_profile is None


def test_bedrock_ids_carry_the_provider_prefix() -> None:
    config = ModelConfig.from_env({"DESKGRAPH_PROVIDER": "bedrock"})
    assert config.provider == "bedrock"
    assert (config.small, config.large) == DEFAULT_MODELS["bedrock"]
    assert DEFAULT_MODELS["bedrock"] == ("anthropic.claude-haiku-5-5", "anthropic.claude-opus-5-5")


def test_environment_overrides() -> None:
    config = ModelConfig.from_env(
        {
            "DESKGRAPH_PROVIDER": "bedrock",
            "DESKGRAPH_MODEL_SMALL": "anthropic.claude-sonnet-5-5",
            "DESKGRAPH_MODEL_LARGE": "anthropic.claude-fable-5-2",
            "AWS_REGION": "eu-west-1",
            "AWS_PROFILE": "desk",
        }
    )
    assert config.small == "anthropic.claude-sonnet-5-5"
    assert config.large == "anthropic.claude-fable-5-2"
    assert (config.aws_region, config.aws_profile) == ("eu-west-1", "desk")


def test_unknown_provider_is_refused() -> None:
    with pytest.raises(ValueError, match="DESKGRAPH_PROVIDER"):
        ModelConfig.from_env({"DESKGRAPH_PROVIDER": "openai"})


def test_client_matches_the_provider() -> None:
    # Building a client sends no request; the key is only read here.
    anthropic = ModelConfig.from_env({}).client(env={"ANTHROPIC_API_KEY": "test-key"})
    assert isinstance(anthropic, Anthropic)
    bedrock = ModelConfig.from_env(
        {"DESKGRAPH_PROVIDER": "bedrock", "AWS_REGION": "us-east-1"}
    ).client()
    assert isinstance(bedrock, AnthropicBedrockMantle)


def test_workspace_id_is_sent_for_an_organisation_wide_key() -> None:
    # A key not scoped to a workspace must name one in the anthropic-workspace-id header.
    env = {"ANTHROPIC_API_KEY": "test-key", "ANTHROPIC_WORKSPACE_ID": "wrkspc_123"}
    client = ModelConfig.from_env({}).client(env=env)
    assert isinstance(client, Anthropic)
    assert client.default_headers["anthropic-workspace-id"] == "wrkspc_123"
    plain = ModelConfig.from_env({}).client(env={"ANTHROPIC_API_KEY": "test-key"})
    assert "anthropic-workspace-id" not in plain.default_headers


def test_async_client_matches_the_provider() -> None:
    env = {"ANTHROPIC_API_KEY": "test-key", "ANTHROPIC_WORKSPACE_ID": "wrkspc_1"}
    client = ModelConfig.from_env({}).async_client(env=env)
    assert isinstance(client, AsyncAnthropic)
    assert client.default_headers["anthropic-workspace-id"] == "wrkspc_1"
    bedrock = ModelConfig.from_env(
        {"DESKGRAPH_PROVIDER": "bedrock", "AWS_REGION": "us-east-1"}
    ).async_client()
    assert isinstance(bedrock, AsyncAnthropicBedrockMantle)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ModelConfig.from_env({}).async_client(env={})


def test_missing_api_key_is_explained() -> None:
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ModelConfig.from_env({}).client(env={})


class FakeMessages:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.response


def model_with(response: SimpleNamespace) -> tuple[ClaudeModel, FakeMessages]:
    messages = FakeMessages(response)
    client = cast(Anthropic, SimpleNamespace(messages=messages))
    return ClaudeModel("claude-haiku-5-5", client), messages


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
    assert call["model"] == "claude-haiku-5-5"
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
