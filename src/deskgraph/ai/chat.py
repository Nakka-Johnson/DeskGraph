"""CLI chat with the desk copilot for one role (D-39, D-52).

    uv run python -m deskgraph.ai.chat --role sales     # or structurer, trader, desk_head

Runs the agent harness on Claude (the large model, D-29) in one session, so
follow-ups such as "now book it at 5m" work. Every reply has passed the number
check; quotes it creates stay pending until a human approves them through the
API. Needs the API running (``DESKGRAPH_API_URL``, default http://127.0.0.1:8000)
and ``ANTHROPIC_API_KEY``. Traces go to Langfuse if its keys are set, otherwise
to ``traces/``. Type ``exit`` or press Ctrl-D (Ctrl-Z then Enter on Windows) to leave.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Sequence

import httpx2

from deskgraph.ai.api_client import DeskApiClient
from deskgraph.ai.harness import AgentSession, ClaudeAgentModel
from deskgraph.ai.mcp_server import API_TIMEOUT_SECONDS, config_from
from deskgraph.ai.models import ModelConfig, ModelConfigError
from deskgraph.ai.tracing import tracer_from_env

EXIT_WORDS = frozenset({"exit", "quit", ":q"})

Reader = Callable[[], Awaitable[str | None]]
Writer = Callable[[str], None]


async def chat_loop(session: AgentSession, read: Reader, write: Writer) -> int:
    """Answer lines until the reader runs out or the user types exit; returns the count."""
    write(f"DeskGraph copilot ({session.role}). Type 'exit' to leave.")
    answered = 0
    while True:
        line = await read()
        if line is None or line.strip().lower() in EXIT_WORDS:
            return answered
        if not line.strip():
            continue
        result = await session.ask(line)
        write(result.message)
        if result.status != "answered":
            # The reason can contain the unverified numbers, so only the status is shown.
            write(f"  [{result.status}; trace {result.trace_id}]")
        answered += 1


def _read_line(prompt: str = "> ") -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


async def _main(argv: Sequence[str]) -> int:
    config = config_from(argv, os.environ)
    models = ModelConfig.from_env()
    try:
        model = ClaudeAgentModel(models.large, models.async_client())
    except ModelConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    async with httpx2.AsyncClient(base_url=config.api_url, timeout=API_TIMEOUT_SECONDS) as http:
        session = AgentSession(
            role=config.role,
            model=model,
            api=DeskApiClient(http, role=config.role),
            tracer=tracer_from_env(),
            session_id=config.session_id,
        )
        async with session:
            await chat_loop(session, read=lambda: asyncio.to_thread(_read_line), write=print)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_main(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
