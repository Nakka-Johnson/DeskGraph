"""Pick the model adapter for the configured provider (D-34, D-57).

Claude (Claude API or Bedrock) or a local Ollama model, behind the same two
interfaces: ``StructuredModel`` for the RFQ parser and ``AgentModel`` for the harness.
"""

from __future__ import annotations

import httpx2

from deskgraph.ai.harness import AgentModel, ClaudeAgentModel
from deskgraph.ai.local import LOCAL_TIMEOUT_SECONDS, OllamaAgentModel, OllamaModel
from deskgraph.ai.models import ClaudeModel, ModelConfig, StructuredModel


def structured_model(config: ModelConfig, model_id: str | None = None) -> StructuredModel:
    """The parser's model: the small route unless ``model_id`` is given."""
    model_id = model_id or config.small
    if config.provider == "ollama":
        http = httpx2.Client(base_url=config.ollama_host, timeout=LOCAL_TIMEOUT_SECONDS)
        return OllamaModel(model_id, http)
    return ClaudeModel(model_id, config.client())


def agent_model(config: ModelConfig, model_id: str | None = None) -> AgentModel:
    """The harness's model: the large route unless ``model_id`` is given."""
    model_id = model_id or config.large
    if config.provider == "ollama":
        http = httpx2.AsyncClient(base_url=config.ollama_host, timeout=LOCAL_TIMEOUT_SECONDS)
        return OllamaAgentModel(model_id, http)
    return ClaudeAgentModel(model_id, config.async_client())
