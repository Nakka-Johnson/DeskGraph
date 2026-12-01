"""Local models through Ollama: free, offline, weaker (SPEC model routing; D-57).

``DESKGRAPH_PROVIDER=ollama`` runs the RFQ parser and the agent on a model served by
Ollama (``OLLAMA_HOST``, default http://127.0.0.1:11434; model ``DESKGRAPH_MODEL_LOCAL``,
default qwen3:8b). It talks to Ollama's ``/api/chat`` over HTTP with ``httpx2``.

- ``OllamaModel.extract``: one call with the Pydantic schema as ``format``, so the
  reply is constrained to the schema, then validated as usual.
- ``OllamaAgentModel.turn``: translates the harness's Anthropic-shaped messages
  (text, ``tool_use`` and ``tool_result`` blocks) to Ollama's (``tool_calls`` and
  ``role: tool``). The tool loop runs unconstrained; when the model answers with text
  that isn't a valid ``FinalAnswer``, one more call with the schema as ``format`` and
  no tools asks for the final answer in the required shape.

Local results are a comparison and a free development loop; the recorded Claude runs
remain the reference results (README eval table).
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
from pydantic import BaseModel, ValidationError

from deskgraph.ai.harness import FinalAnswer, ModelTurn, ToolCall
from deskgraph.ai.models import ModelConfigError, ModelOutputError

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_LOCAL_MODEL = "qwen3:8b"
LOCAL_TIMEOUT_SECONDS = 300.0  # a laptop GPU is slow on long prompts
# Ollama's default context is a few thousand tokens and it silently drops the start
# of longer prompts; the agent's tools and system prompt alone are about 7k tokens.
# Thinking is off: on a laptop GPU it made one RFQ take 27.5 s instead of 2.8 s, with no
# better extraction (measured 2026-12-01 on mimo-v2.6:9b). The parser's prompts are
# short, so a smaller context keeps more of the model on the GPU.
AGENT_CONTEXT_TOKENS = 16_384
PARSER_CONTEXT_TOKENS = 8_192
AGENT_OPTIONS = {"temperature": 0, "num_ctx": AGENT_CONTEXT_TOKENS}
PARSER_OPTIONS = {"temperature": 0, "num_ctx": PARSER_CONTEXT_TOKENS}
FINAL_ANSWER_REQUEST = (
    "Now give your final answer as JSON in the required format, using only numbers "
    "from the tool results or the request."
)


def _checked(response: httpx2.Response, model: str) -> dict[str, Any]:
    if response.status_code == 404:
        raise ModelConfigError(
            f"Ollama has no model {model!r}: run `ollama pull {model}`, or set "
            "DESKGRAPH_MODEL_LOCAL to a model from `ollama list`"
        )
    if response.is_error:
        raise ModelOutputError(f"Ollama returned {response.status_code}: {response.text[:200]}")
    data: dict[str, Any] = response.json()
    return data


async def _chat(http: httpx2.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
    return _checked(await http.post("/api/chat", json=body), body["model"])


def _sync_chat(http: httpx2.Client, body: dict[str, Any]) -> dict[str, Any]:
    return _checked(http.post("/api/chat", json=body), body["model"])


class OllamaModel:
    """``StructuredModel`` on a local Ollama model (the RFQ parser)."""

    def __init__(self, model_id: str, http: httpx2.Client) -> None:
        self._model_id = model_id
        self._http = http

    @property
    def model_id(self) -> str:
        return self._model_id

    def extract[T: BaseModel](self, *, system: str, text: str, schema: type[T]) -> T:
        data = _sync_chat(
            self._http,
            {
                "model": self._model_id,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                "format": schema.model_json_schema(),
                "stream": False,
                "think": False,
                "options": PARSER_OPTIONS,
            },
        )
        content = data.get("message", {}).get("content", "")
        try:
            return schema.model_validate_json(content)
        except ValidationError as exc:
            raise ModelOutputError(f"{self._model_id} returned an invalid reply: {exc}") from exc


class OllamaAgentModel:
    """``AgentModel`` on a local Ollama model."""

    def __init__(self, model_id: str, http: httpx2.AsyncClient) -> None:
        self._model_id = model_id
        self._http = http
        self._calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        chat = [{"role": "system", "content": system}, *to_ollama_messages(messages)]
        body: dict[str, Any] = {
            "model": self._model_id,
            "messages": chat,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ],
            "stream": False,
            "think": False,
            "options": AGENT_OPTIONS,
        }
        data = await _chat(self._http, body)
        usage = _usage(data)
        message = data.get("message", {})
        text = message.get("content", "") or ""
        calls = []
        content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
        for raw in message.get("tool_calls") or []:
            self._calls += 1
            function = raw.get("function", {})
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")
            call = ToolCall(id=f"ollama-{self._calls}", name=function["name"], input=arguments)
            calls.append(call)
            content.append(
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}
            )
        if calls:
            return ModelTurn("tool_use", content, calls, None, usage)

        final = _final(text)
        if final is None:  # ask once more, with the answer schema enforced and no tools
            retry = {
                **body,
                "messages": [
                    *chat,
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": FINAL_ANSWER_REQUEST},
                ],
                "format": FinalAnswer.model_json_schema(),
            }
            retry.pop("tools")
            data = await _chat(self._http, retry)
            usage = {k: usage[k] + v for k, v in _usage(data).items()}
            text = data.get("message", {}).get("content", "") or ""
            final = _final(text)
        stop = "end_turn" if final is not None else "invalid_final_answer"
        return ModelTurn(stop, [{"type": "text", "text": text}], [], final, usage)


def _final(text: str) -> FinalAnswer | None:
    try:
        return FinalAnswer.model_validate_json(text) if text.strip() else None
    except ValidationError:
        return None


def _usage(data: dict[str, Any]) -> dict[str, int]:
    return {
        "input": int(data.get("prompt_eval_count", 0)),
        "output": int(data.get("eval_count", 0)),
    }


def _block(block: Any, key: str) -> Any:
    return block.get(key) if isinstance(block, dict) else getattr(block, key, None)


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-shaped harness messages to Ollama chat messages."""
    out: list[dict[str, Any]] = []
    names: dict[str, str] = {}  # tool_use id -> tool name
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "".join(_block(b, "text") or "" for b in content if _block(b, "type") == "text")
            calls = []
            for b in content:
                if _block(b, "type") == "tool_use":
                    names[_block(b, "id")] = _block(b, "name")
                    calls.append({"function": {"name": _block(b, "name"),
                                               "arguments": _block(b, "input")}})  # fmt: skip
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        for b in content:  # a user message of tool results
            if _block(b, "type") == "tool_result":
                result = str(_block(b, "content"))
                if _block(b, "is_error"):
                    result = f"Error: {result}"
                name = names.get(_block(b, "tool_use_id"), "")
                out.append({"role": "tool", "content": result, "tool_name": name})
            elif _block(b, "type") == "text":
                out.append({"role": "user", "content": _block(b, "text")})
    return out
