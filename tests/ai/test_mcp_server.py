"""MCP server end to end: tools over the real API in-process (D-05, P-08 → D-35).

Each test builds the FastAPI app on an in-memory store, connects the MCP
server's HTTP client to it through ``httpx2.ASGITransport`` (no sockets), and
talks to the MCP server through the SDK's in-process ``Client``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import pytest
from mcp import Client
from mcp.types import CallToolResult

from deskgraph.ai.api_client import AGENT_USER_PREFIX, DeskApiClient
from deskgraph.ai.mcp_server import TOOL_ROLES, ServerConfig, build_server, config_from
from deskgraph.api.app import create_app
from deskgraph.api.quotes import InMemoryQuoteStore
from tests.api.conftest import AUTOCALLABLE, ENGINE, EUROPEAN, FAST_MC, MARKET, FakeClock

pytestmark = pytest.mark.anyio

QUOTE_ARGS = {
    "instrument": AUTOCALLABLE,
    "market": MARKET,
    "mc": FAST_MC,
    "details": {"underlying": "SPY", "notional": 5_000_000.0},
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def store() -> InMemoryQuoteStore:
    return InMemoryQuoteStore()


Connect = Callable[..., Any]


@pytest.fixture
async def http(store: InMemoryQuoteStore) -> AsyncIterator[httpx2.AsyncClient]:
    app = create_app(store=store, clock=FakeClock(), engine=ENGINE)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://api") as client:
        yield client


def server_for(http: httpx2.AsyncClient, role: str, session_id: str = "session-1") -> Any:
    api = DeskApiClient(http, role=role)
    return build_server(api, ServerConfig(role=role, session_id=session_id))


async def call(server: Any, tool: str, args: dict[str, Any]) -> CallToolResult:
    async with Client(server) as client:
        result: CallToolResult = await client.call_tool(tool, args)
        return result


def output(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict)
    return result.structured_content


# --- tool lists per role -----------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "tools"),
    [
        ("sales", {"price_instrument", "create_quote"}),
        ("structurer", {"price_instrument", "compute_greeks", "create_quote"}),
        ("trader", {"price_instrument", "compute_greeks"}),
        ("desk_head", {"price_instrument", "compute_greeks"}),
    ],
)
async def test_each_role_sees_only_its_tools(
    http: httpx2.AsyncClient, role: str, tools: set[str]
) -> None:
    async with Client(server_for(http, role)) as client:
        listed = {t.name for t in (await client.list_tools()).tools}
    assert listed == tools


def test_there_is_no_approve_tool() -> None:
    """D-04: approval is for humans through the API only."""
    assert not any("approv" in name or "reject" in name for name in TOOL_ROLES)


async def test_a_tool_outside_the_role_is_refused(http: httpx2.AsyncClient) -> None:
    result = await call(server_for(http, "sales"), "compute_greeks", {"instrument": EUROPEAN,
                                                                     "market": MARKET})  # fmt: skip
    assert result.is_error


# --- pricing ----------------------------------------------------------------------


async def test_price_instrument_returns_the_api_result_with_lineage(
    http: httpx2.AsyncClient,
) -> None:
    out = output(
        await call(
            server_for(http, "sales"),
            "price_instrument",
            {"instrument": EUROPEAN, "market": MARKET},
        )
    )
    direct = (await http.post("/price", json={"instrument": EUROPEAN, "market": MARKET})).json()
    assert out["price"] == direct["price"]
    assert out["method"] == "black_scholes"
    assert out["lineage"]["snapshot_id"] == direct["lineage"]["snapshot_id"]
    assert out["greeks"] is None


async def test_compute_greeks_returns_greeks_with_standard_errors(
    http: httpx2.AsyncClient,
) -> None:
    args = {"instrument": AUTOCALLABLE, "market": MARKET, "mc": FAST_MC}
    out = output(await call(server_for(http, "trader"), "compute_greeks", args))
    assert set(out["greeks"]) == {"delta", "gamma", "vega", "theta", "rho"}
    assert set(out["greeks_std_error"]) == {"delta", "gamma", "vega", "theta", "rho"}
    assert out["lineage"]["seed"] == FAST_MC["seed"]


async def test_invalid_input_is_returned_to_the_model_as_an_error(
    http: httpx2.AsyncClient,
) -> None:
    args = {"instrument": EUROPEAN | {"strike": -5.0}, "market": MARKET}
    result = await call(server_for(http, "sales"), "price_instrument", args)
    assert result.is_error
    assert "strike" in str(result.content)


async def test_api_rule_errors_reach_the_model(http: httpx2.AsyncClient) -> None:
    # Passes the tool's field checks; the core rule (knock-in above autocall) is the API's.
    args = {"instrument": AUTOCALLABLE | {"knock_in_level": 1.2}, "market": MARKET, "mc": FAST_MC}
    result = await call(server_for(http, "sales"), "price_instrument", args)
    assert result.is_error
    text = str(result.content)
    assert "422" in text
    assert "knock_in_level" in text


# --- quotes -----------------------------------------------------------------------


async def test_create_quote_makes_a_pending_quote_as_the_agent(
    http: httpx2.AsyncClient, store: InMemoryQuoteStore
) -> None:
    out = output(await call(server_for(http, "sales"), "create_quote", QUOTE_ARGS))
    assert out["status"] == "pending_approval"
    assert out["created_by"] == f"{AGENT_USER_PREFIX}sales"
    assert out["approval"] is None
    assert out["lineage"]["seed"] == FAST_MC["seed"]
    (event,) = store.audit_log()
    assert event.actor == "agent:sales"


async def test_a_retried_create_quote_returns_the_same_quote(
    http: httpx2.AsyncClient, store: InMemoryQuoteStore
) -> None:
    server = server_for(http, "sales")
    first = output(await call(server, "create_quote", QUOTE_ARGS))
    again = output(await call(server, "create_quote", QUOTE_ARGS))
    assert again["id"] == first["id"]
    assert len(store.audit_log()) == 1


async def test_a_different_request_or_session_makes_a_new_quote(
    http: httpx2.AsyncClient,
) -> None:
    server = server_for(http, "sales")
    first = output(await call(server, "create_quote", QUOTE_ARGS))
    bigger = QUOTE_ARGS | {"details": {"underlying": "SPY", "notional": 9_000_000.0}}
    assert output(await call(server, "create_quote", bigger))["id"] != first["id"]
    other_session = server_for(http, "sales", session_id="session-2")
    assert output(await call(other_session, "create_quote", QUOTE_ARGS))["id"] != first["id"]


async def test_the_agent_cannot_approve_through_the_api_either(
    http: httpx2.AsyncClient,
) -> None:
    quote = output(await call(server_for(http, "sales"), "create_quote", QUOTE_ARGS))
    api = DeskApiClient(http, role="trader")  # an agent session for a trader
    response = await api.http.post(
        f"/quotes/{quote['id']}/approve", json={"decision": "approved"}, headers=api.headers
    )
    assert response.status_code == 403


# --- configuration ----------------------------------------------------------------


def test_config_from_arguments_and_environment() -> None:
    config = config_from(["--role", "trader"], env={})
    assert config.role == "trader"
    assert config.api_url == "http://127.0.0.1:8000"
    assert len(config.session_id) == 32
    from_env = config_from([], env={"DESKGRAPH_ROLE": "sales", "DESKGRAPH_API_URL": "http://x"})
    assert (from_env.role, from_env.api_url) == ("sales", "http://x")


@pytest.mark.parametrize("argv", [[], ["--role", "intern"]])
def test_a_desk_role_is_required(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        config_from(argv, env={})
