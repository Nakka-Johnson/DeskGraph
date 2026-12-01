"""Ollama adapters (D-57) against a mocked Ollama server: no download, no network."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

from deskgraph.ai.api_client import DeskApiClient
from deskgraph.ai.harness import FinalAnswer, run_agent
from deskgraph.ai.local import OllamaAgentModel, OllamaModel, to_ollama_messages
from deskgraph.ai.models import ModelConfig, ModelConfigError
from deskgraph.ai.rfq import RFQ, extract_rfq
from deskgraph.ai.routing import agent_model, structured_model
from deskgraph.ai.tracing import JsonlTracer
from deskgraph.api.app import create_app
from deskgraph.api.quotes import InMemoryQuoteStore
from tests.api.conftest import EUROPEAN, MARKET

Reply = Callable[[dict[str, Any]], dict[str, Any]]


def ollama(*replies: Reply | dict[str, Any]) -> tuple[list[dict[str, Any]], httpx2.MockTransport]:
    """A fake /api/chat that answers with the given replies in order."""
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        seen.append(body)
        reply = replies[min(len(seen), len(replies)) - 1]
        out = reply(body) if callable(reply) else reply
        return httpx2.Response(200, json={"prompt_eval_count": 50, "eval_count": 9, **out})

    return seen, httpx2.MockTransport(handler)


def text(content: str) -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": content}, "done_reason": "stop"}


def test_config_and_routing_pick_the_local_model() -> None:
    config = ModelConfig.from_env(
        {"DESKGRAPH_PROVIDER": "ollama", "DESKGRAPH_MODEL_LOCAL": "llama3.1:8b",
         "OLLAMA_HOST": "http://gpu-box:11434"}
    )  # fmt: skip
    assert (config.small, config.large, config.ollama_host) == (
        "llama3.1:8b",
        "llama3.1:8b",
        "http://gpu-box:11434",
    )
    assert isinstance(structured_model(config), OllamaModel)
    assert isinstance(agent_model(config), OllamaAgentModel)
    assert ModelConfig.from_env({"DESKGRAPH_PROVIDER": "ollama"}).small == "qwen3:8b"


def test_extract_constrains_the_reply_to_the_schema() -> None:
    seen, transport = ollama(text(json.dumps({"underlying": "SPY", "product": "european"})))
    model = OllamaModel("qwen3:8b", httpx2.Client(transport=transport, base_url="http://o"))
    rfq = extract_rfq("1y call on SPY", model)
    assert rfq == RFQ(underlying="SPY", product="european")  # type: ignore[arg-type]
    (body,) = seen
    assert body["format"] == RFQ.model_json_schema()
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0, "num_ctx": 8_192}
    assert body["think"] is False
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_messages_are_translated_to_ollama() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "price it"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Pricing."},
            {"type": "tool_use", "id": "t1", "name": "price_instrument", "input": {"a": 1}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "{\"price\": 9.1}",
             "is_error": False},
        ]},
        {"role": "assistant", "content": "Earlier answer."},
    ]  # fmt: skip
    assert to_ollama_messages(messages) == [
        {"role": "user", "content": "price it"},
        {
            "role": "assistant",
            "content": "Pricing.",
            "tool_calls": [{"function": {"name": "price_instrument", "arguments": {"a": 1}}}],
        },
        {"role": "tool", "content": '{"price": 9.1}', "tool_name": "price_instrument"},
        {"role": "assistant", "content": "Earlier answer."},
    ]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_tool_call_becomes_a_tool_use_turn() -> None:
    call = {"function": {"name": "price_instrument", "arguments": {"instrument": {}}}}
    seen, transport = ollama(
        {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}
    )
    model = OllamaAgentModel(
        "qwen3:8b", httpx2.AsyncClient(transport=transport, base_url="http://o")
    )
    tools = [{"name": "price_instrument", "description": "d", "input_schema": {"type": "object"}}]
    turn = await model.turn(
        system="rules", messages=[{"role": "user", "content": "hi"}], tools=tools
    )
    assert turn.stop_reason == "tool_use"
    assert [(c.name, c.input) for c in turn.tool_calls] == [
        ("price_instrument", {"instrument": {}})
    ]
    assert turn.content[0]["type"] == "tool_use"
    assert turn.usage == {"input": 50, "output": 9}
    assert seen[0]["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert seen[0]["options"]["num_ctx"] == 16_384
    assert seen[0]["think"] is False
    assert seen[0]["messages"][0] == {"role": "system", "content": "rules"}


@pytest.mark.anyio
async def test_a_free_text_answer_is_asked_again_in_the_answer_schema() -> None:
    final = FinalAnswer(answer="Worth 9.1.", quote_id=None)
    seen, transport = ollama(text("It is worth 9.1."), text(final.model_dump_json()))
    model = OllamaAgentModel(
        "qwen3:8b", httpx2.AsyncClient(transport=transport, base_url="http://o")
    )
    turn = await model.turn(system="s", messages=[{"role": "user", "content": "hi"}], tools=[])
    assert turn.final == final
    assert turn.stop_reason == "end_turn"
    assert "format" not in seen[0]
    assert seen[1]["format"] == FinalAnswer.model_json_schema()
    assert "tools" not in seen[1]
    assert turn.usage == {"input": 100, "output": 18}  # both calls counted


@pytest.mark.anyio
async def test_the_harness_runs_end_to_end_on_the_local_adapter(tmp_path: Path) -> None:
    """Price through the real API with a scripted local model; the number check applies."""
    app = create_app(store=InMemoryQuoteStore())
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://api"
    ) as api_http:
        priced = await api_http.post("/price", json={"instrument": EUROPEAN, "market": MARKET})
        price = priced.json()["price"]
        call = {"function": {"name": "price_instrument",
                             "arguments": {"instrument": EUROPEAN, "market": MARKET}}}  # fmt: skip
        answer = FinalAnswer(answer=f"The call is worth {price:.4f}.").model_dump_json()
        _, transport = ollama(
            {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}, text(answer)
        )
        model = OllamaAgentModel(
            "qwen3:8b", httpx2.AsyncClient(transport=transport, base_url="http://o")
        )
        result = await run_agent(
            "Price a 1y 105 call: spot 100, rate 5%, dividend yield 1%, vol 20%.",
            role="sales",
            model=model,
            api=DeskApiClient(api_http, role="sales"),
            tracer=JsonlTracer(tmp_path),
        )
    assert result.status == "answered", result.reason
    assert result.message == f"The call is worth {price:.4f}."


def test_a_missing_model_says_how_to_fix_it() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404, json={"error": "model 'qwen3:8b' not found"})

    http = httpx2.Client(transport=httpx2.MockTransport(handler), base_url="http://o")
    with pytest.raises(ModelConfigError, match="ollama pull qwen3:8b"):
        extract_rfq("1y call on SPY", OllamaModel("qwen3:8b", http))
