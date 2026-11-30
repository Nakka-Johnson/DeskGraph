"""MCP server: DeskGraph tools for an AI agent, every one a call to the HTTP API.

Tools call the API, never the pricing core (D-05), so validation, roles,
lineage and audit apply to the agent exactly as to anyone else. One server
session acts for one desk role (D-35, was P-08):

    tool               API call                    roles
    price_instrument   POST /price                 sales, structurer, trader, desk_head
    compute_greeks     POST /price, greeks on      structurer, trader, desk_head
    create_quote       POST /quotes                sales, structurer

A role sees only its tools, and each tool checks the role again. There is no
approve tool (D-04): approval is a human's call through the API, and the API
refuses any ``agent:`` user anyway. ``compute_greeks`` moves to ``POST /risk``
when that endpoint arrives in M3, with the same tool interface.

``create_quote`` derives its ``Idempotency-Key`` from the session id and the
request (D-37), so a retried call in the same session returns the original
quote instead of a second one.

Run for an MCP client (Claude Desktop, Claude Code)::

    uv run python -m deskgraph.ai.mcp_server --role sales   # or DESKGRAPH_ROLE

``DESKGRAPH_API_URL`` says where the API runs (default http://127.0.0.1:8000).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, get_args

import httpx2
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from deskgraph.ai.api_client import ApiError, DeskApiClient
from deskgraph.ai.tool_schemas import InstrumentInput, MarketInput, MCInput, Method, QuoteDetails

DeskRole = Literal["sales", "structurer", "trader", "desk_head"]
ROLES: tuple[str, ...] = get_args(DeskRole)
DEFAULT_API_URL = "http://127.0.0.1:8000"
API_TIMEOUT_SECONDS = 30.0

TOOL_ROLES: dict[str, frozenset[str]] = {
    "price_instrument": frozenset(ROLES),
    "compute_greeks": frozenset({"structurer", "trader", "desk_head"}),
    "create_quote": frozenset({"sales", "structurer"}),
}

INSTRUCTIONS = (
    "DeskGraph prices equity derivatives (European, barrier, autocallable). Every price, "
    "greek and quote comes from these tools; never state a number a tool did not return. "
    "Units: strikes and barriers are absolute prices; autocallable levels are fractions of "
    "the initial spot; the autocallable coupon is per observation period; times are years; "
    "rates, dividend yields and vols are decimals per year. Quotes you create stay "
    "pending until a human trader or desk head approves them; you cannot approve."
)

MethodArg = Annotated[
    Method, Field(description="auto: Black-Scholes for Europeans, Monte Carlo otherwise")
]
MCArg = Annotated[MCInput | None, Field(description="Monte Carlo paths and seed; null: defaults")]


@dataclass(frozen=True, slots=True)
class ServerConfig:
    role: str
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    api_url: str = DEFAULT_API_URL


def build_server(api: DeskApiClient, config: ServerConfig) -> MCPServer:
    """An MCP server listing only the tools ``config.role`` may use."""
    server = MCPServer(name="deskgraph", instructions=INSTRUCTIONS)
    allowed = {name for name, roles in TOOL_ROLES.items() if config.role in roles}

    def require(tool: str) -> None:
        if tool not in allowed:
            raise ToolError(f"role {config.role} may not use {tool}")

    async def post(call: Any, *args: Any) -> dict[str, Any]:
        try:
            out: dict[str, Any] = await call(*args)
        except ApiError as exc:
            raise ToolError(str(exc)) from exc
        return out

    def pricing_body(
        instrument: InstrumentInput, market: MarketInput, method: str, mc: MCInput | None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "instrument": instrument.model_dump(mode="json"),
            "market": market.model_dump(mode="json"),
            "method": method,
        }
        if mc is not None:
            body["mc"] = mc.model_dump(mode="json")
        return body

    async def price_instrument(
        instrument: InstrumentInput,
        market: MarketInput,
        method: MethodArg = "auto",
        mc: MCArg = None,
    ) -> dict[str, Any]:
        """Price one instrument. Returns the price (per unit underlying; per unit notional
        for autocallables), its Monte Carlo standard error, and the lineage that reproduces it.
        """
        require("price_instrument")
        return await post(api.price, pricing_body(instrument, market, method, mc))

    async def compute_greeks(
        instrument: InstrumentInput,
        market: MarketInput,
        method: MethodArg = "auto",
        mc: MCArg = None,
    ) -> dict[str, Any]:
        """Price one instrument with its greeks: delta and gamma per 1.00 of spot, vega per
        1.00 of vol, theta per year, rho per 1.00 of rate. Monte Carlo greeks come with
        standard errors.
        """
        require("compute_greeks")
        body = pricing_body(instrument, market, method, mc) | {"greeks": True}
        return await post(api.price, body)

    async def create_quote(
        instrument: InstrumentInput,
        market: MarketInput,
        details: QuoteDetails,
        method: MethodArg = "auto",
        mc: MCArg = None,
    ) -> dict[str, Any]:
        """Create a quote, priced by the server, pending human approval. Calling it again
        with the same request in this session returns the same quote, not a new one.
        """
        require("create_quote")
        body = pricing_body(instrument, market, method, mc) | details.model_dump(mode="json")
        return await post(api.create_quote, body, idempotency_key(config.session_id, body))

    tools: dict[str, Callable[..., Any]] = {
        "price_instrument": price_instrument,
        "compute_greeks": compute_greeks,
        "create_quote": create_quote,
    }
    for name in sorted(allowed):
        server.add_tool(tools[name], name=name)
    return server


def idempotency_key(session_id: str, body: Mapping[str, Any]) -> str:
    """``mcp-`` + sha256 of the session id and the canonical request body."""
    canonical = json.dumps({"session": session_id, "body": body}, sort_keys=True)
    return "mcp-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def config_from(argv: Sequence[str], env: Mapping[str, str]) -> ServerConfig:
    parser = argparse.ArgumentParser(prog="python -m deskgraph.ai.mcp_server")
    parser.add_argument("--role", choices=ROLES, default=env.get("DESKGRAPH_ROLE"))
    parser.add_argument("--api-url", default=env.get("DESKGRAPH_API_URL", DEFAULT_API_URL))
    args = parser.parse_args(argv)
    if args.role is None:
        parser.error("a desk role is required: --role or DESKGRAPH_ROLE")
    if args.role not in ROLES:
        parser.error(f"unknown role {args.role!r}; choose from {', '.join(ROLES)}")
    return ServerConfig(role=args.role, api_url=args.api_url)


def main(argv: Sequence[str] | None = None) -> None:
    import sys

    config = config_from(sys.argv[1:] if argv is None else argv, os.environ)
    http = httpx2.AsyncClient(base_url=config.api_url, timeout=API_TIMEOUT_SECONDS)
    build_server(DeskApiClient(http, role=config.role), config).run("stdio")


if __name__ == "__main__":
    main()
