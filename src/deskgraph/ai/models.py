"""Model routing and structured output on Claude, through the Claude API or Amazon Bedrock.

Routes (decision D-29): a small model parses and extracts, a large one reasons
in the agent harness. Provider and models are set by environment variable, so
they change without a code change (D-34):

    DESKGRAPH_PROVIDER      anthropic (default), bedrock, or ollama (local, D-57)
    DESKGRAPH_MODEL_LOCAL   ollama model, default qwen3:8b; OLLAMA_HOST its server
    DESKGRAPH_MODEL_SMALL   default claude-haiku-5-5 (Bedrock: anthropic.claude-haiku-5-5)
    DESKGRAPH_MODEL_LARGE   default claude-opus-5-5  (Bedrock: anthropic.claude-opus-5-5)
    ANTHROPIC_API_KEY       Claude API key (provider anthropic)
    ANTHROPIC_WORKSPACE_ID  workspace for a key not scoped to one (optional)
    AWS_REGION, AWS_PROFILE Bedrock region and credentials profile (provider bedrock)

Both providers serve the same Messages API through the same SDK, so one adapter
covers them; only the client and the model ids differ.

Structured output: ``ClaudeModel.extract`` sends the Pydantic schema as the
response format (``messages.parse``); the SDK validates the reply into that
model, so a bad value from the model is an error, never a silent guess. The
parser runs at low effort: extraction needs reading, not deep reasoning.

Anything that speaks ``StructuredModel`` can stand in for Claude: the evals
replay recorded responses through the same interface (D-25).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, cast, get_args

from anthropic import Anthropic, AnthropicBedrockMantle, AsyncAnthropic, AsyncAnthropicBedrockMantle
from pydantic import BaseModel

Provider = Literal["anthropic", "bedrock", "ollama"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_MODELS: dict[Provider, tuple[str, str]] = {
    "anthropic": ("claude-haiku-5-5", "claude-opus-5-5"),
    "bedrock": ("anthropic.claude-haiku-5-5", "anthropic.claude-opus-5-5"),
    "ollama": ("qwen3:8b", "qwen3:8b"),  # one local model for both; DESKGRAPH_MODEL_LOCAL
}
"""(small, large) model ids per provider; Bedrock ids carry an ``anthropic.`` prefix."""

ClaudeClient = Anthropic | AnthropicBedrockMantle


class StructuredModel(Protocol):
    """A model that turns text into an instance of a Pydantic schema."""

    @property
    def model_id(self) -> str: ...

    def extract[T: BaseModel](self, *, system: str, text: str, schema: type[T]) -> T: ...


class ModelRefusalError(RuntimeError):
    """The model declined the request (``stop_reason == "refusal"``)."""


class ModelOutputError(RuntimeError):
    """The model stopped without a complete structured reply."""


class ModelConfigError(ValueError):
    """The provider or its credentials are not set up."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    provider: Provider
    small: str
    large: str
    aws_region: str | None
    aws_profile: str | None
    ollama_host: str = "http://127.0.0.1:11434"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ModelConfig:
        values = os.environ if env is None else env
        name = values.get("DESKGRAPH_PROVIDER", "anthropic")
        if name not in get_args(Provider):
            raise ModelConfigError(
                f"DESKGRAPH_PROVIDER must be anthropic, bedrock or ollama, got {name!r}"
            )
        provider = cast(Provider, name)
        small, large = DEFAULT_MODELS[provider]
        if provider == "ollama":
            small = large = values.get("DESKGRAPH_MODEL_LOCAL", small)
        return cls(
            provider=provider,
            small=values.get("DESKGRAPH_MODEL_SMALL", small),
            large=values.get("DESKGRAPH_MODEL_LARGE", large),
            aws_region=values.get("AWS_REGION"),
            aws_profile=values.get("AWS_PROFILE"),
            ollama_host=values.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )

    def client(self, env: Mapping[str, str] | None = None) -> ClaudeClient:
        """A client for the configured provider. Building it sends no request.

        Claude API: the key comes from ``ANTHROPIC_API_KEY``. A key that isn't
        scoped to a workspace must name one: set ``ANTHROPIC_WORKSPACE_ID`` and it
        is sent as the ``anthropic-workspace-id`` header. Bedrock: credentials
        come from the AWS chain, and the region from ``AWS_REGION``, else the AWS
        profile's configured region (``~/.aws/config``), which the SDK doesn't
        read by itself.
        """
        if self.provider == "anthropic":
            key, headers = _api_key_and_headers(env)
            return Anthropic(api_key=key, default_headers=headers)
        region = self.aws_region or _profile_region(self.aws_profile)
        return AnthropicBedrockMantle(aws_region=region, aws_profile=self.aws_profile)

    def async_client(
        self, env: Mapping[str, str] | None = None
    ) -> AsyncAnthropic | AsyncAnthropicBedrockMantle:
        """The async counterpart of ``client()``, for the agent harness."""
        if self.provider == "anthropic":
            key, headers = _api_key_and_headers(env)
            return AsyncAnthropic(api_key=key, default_headers=headers)
        region = self.aws_region or _profile_region(self.aws_profile)
        return AsyncAnthropicBedrockMantle(aws_region=region, aws_profile=self.aws_profile)


def _api_key_and_headers(env: Mapping[str, str] | None) -> tuple[str, dict[str, str] | None]:
    values = os.environ if env is None else env
    key = values.get("ANTHROPIC_API_KEY")
    if not key:
        raise ModelConfigError(
            "ANTHROPIC_API_KEY is not set: create a key at "
            "https://platform.claude.com/settings/keys and set it in your environment"
        )
    workspace = values.get("ANTHROPIC_WORKSPACE_ID")
    return key, ({"anthropic-workspace-id": workspace} if workspace else None)


def _profile_region(profile: str | None) -> str | None:
    # Installed with anthropic[bedrock]; untyped, and imported only when a client is built.
    import botocore.session  # type: ignore[import-untyped]

    region = botocore.session.Session(profile=profile).get_config_variable("region")
    return str(region) if region else None


class ClaudeModel:
    """``StructuredModel`` backed by Claude, on either provider's client."""

    def __init__(
        self,
        model_id: str,
        client: ClaudeClient,
        *,
        effort: Effort = "low",
        max_tokens: int = 16_000,
    ) -> None:
        self._model_id = model_id
        self._client = client
        self._effort: Effort = effort
        self._max_tokens = max_tokens

    @property
    def model_id(self) -> str:
        return self._model_id

    def extract[T: BaseModel](self, *, system: str, text: str, schema: type[T]) -> T:
        response = self._client.messages.parse(
            model=self._model_id,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": text}],
            output_format=schema,
            output_config={"effort": self._effort},
        )
        if response.stop_reason == "refusal":
            details = response.stop_details
            category = details.category if details is not None else None
            raise ModelRefusalError(f"{self._model_id} declined the request (category {category})")
        parsed = response.parsed_output
        if parsed is None:
            reason = response.stop_reason
            raise ModelOutputError(f"{self._model_id} returned no structured output ({reason})")
        return parsed
