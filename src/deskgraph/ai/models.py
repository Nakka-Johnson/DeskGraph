"""Model routing and structured output on Claude in Amazon Bedrock.

Routes (decision D-29): a small model parses and extracts, a large one reasons
in the agent harness. Both are set by environment variable so they can change
without a code change:

    DESKGRAPH_MODEL_SMALL   default anthropic.claude-haiku-5-5
    DESKGRAPH_MODEL_LARGE   default anthropic.claude-opus-5-5
    AWS_REGION, AWS_PROFILE Bedrock region and credentials profile

Structured output: ``BedrockModel.extract`` sends the Pydantic schema as the
response format (``messages.parse``); the SDK validates the reply into that
model, so a bad value from the model is an error, never a silent guess. The
parser runs at low effort: extraction needs reading, not deep reasoning.

Anything that speaks ``StructuredModel`` can stand in for Bedrock: the evals
replay recorded responses through the same interface (D-25).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from anthropic import AnthropicBedrockMantle
from pydantic import BaseModel

SMALL_MODEL_DEFAULT = "anthropic.claude-haiku-5-5"
LARGE_MODEL_DEFAULT = "anthropic.claude-opus-5-5"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class StructuredModel(Protocol):
    """A model that turns text into an instance of a Pydantic schema."""

    @property
    def model_id(self) -> str: ...

    def extract[T: BaseModel](self, *, system: str, text: str, schema: type[T]) -> T: ...


class ModelRefusalError(RuntimeError):
    """The model declined the request (``stop_reason == "refusal"``)."""


class ModelOutputError(RuntimeError):
    """The model stopped without a complete structured reply."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    small: str
    large: str
    aws_region: str | None
    aws_profile: str | None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ModelConfig:
        values = os.environ if env is None else env
        return cls(
            small=values.get("DESKGRAPH_MODEL_SMALL", SMALL_MODEL_DEFAULT),
            large=values.get("DESKGRAPH_MODEL_LARGE", LARGE_MODEL_DEFAULT),
            aws_region=values.get("AWS_REGION"),
            aws_profile=values.get("AWS_PROFILE"),
        )

    def bedrock_client(self) -> AnthropicBedrockMantle:
        """Client for the Messages API on Bedrock; credentials from the AWS chain.

        The region comes from ``AWS_REGION``, else the AWS profile's configured
        region (``~/.aws/config``), which the SDK doesn't read by itself.
        """
        region = self.aws_region or _profile_region(self.aws_profile)
        return AnthropicBedrockMantle(aws_region=region, aws_profile=self.aws_profile)


def _profile_region(profile: str | None) -> str | None:
    # Installed with anthropic[bedrock]; untyped, and imported only when a client is built.
    import botocore.session  # type: ignore[import-untyped]

    region = botocore.session.Session(profile=profile).get_config_variable("region")
    return str(region) if region else None


class BedrockModel:
    """``StructuredModel`` backed by Claude in Amazon Bedrock."""

    def __init__(
        self,
        model_id: str,
        client: AnthropicBedrockMantle,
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
