"""HTTP client the MCP tools use to reach the DeskGraph API (D-05).

Every request carries the session's desk role and the user id
``agent:<role>``. The ``agent:`` prefix marks the caller as the AI agent, which
the API never lets approve or reject a quote (D-04), whatever the role.

Transient failures (connection errors, timeouts, 429 and 5xx) are retried up to
``max_retries`` times, waiting ``backoff · 2^attempt`` seconds between tries
(D-47). Validation and permission errors are never retried. Retrying
``create_quote`` is safe: the idempotency key returns the original quote.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx2

AGENT_USER_PREFIX = "agent:"
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})


class ApiError(RuntimeError):
    """The API answered with an error status; ``detail`` is its message."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"API returned {status}: {detail}")
        self.status = status
        self.detail = detail


class DeskApiClient:
    def __init__(
        self,
        http: httpx2.AsyncClient,
        *,
        role: str,
        max_retries: int = 3,
        backoff: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.http = http
        self.role = role
        self.headers = {"X-Desk-Role": role, "X-Desk-User": f"{AGENT_USER_PREFIX}{role}"}
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep

    async def price(self, body: dict[str, Any]) -> dict[str, Any]:
        """``POST /price``: the result with its lineage."""
        return await self._post("/price", body)

    async def create_quote(self, body: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        """``POST /quotes``: a pending quote; the same key returns the original quote."""
        return await self._post("/quotes", body, {"Idempotency-Key": idempotency_key})

    async def _post(
        self, path: str, body: dict[str, Any], extra: dict[str, str] | None = None
    ) -> dict[str, Any]:
        headers = self.headers | (extra or {})
        for attempt in range(self._max_retries + 1):
            last = attempt == self._max_retries
            try:
                response = await self.http.post(path, json=body, headers=headers)
            except httpx2.TransportError:  # connection refused, timeout, ...
                if last:
                    raise
            else:
                if response.status_code not in TRANSIENT_STATUSES or last:
                    break
            await self._sleep(self._backoff * 2**attempt)
        if response.is_error:
            raise ApiError(response.status_code, _detail(response))
        out: dict[str, Any] = response.json()
        return out


def _detail(response: httpx2.Response) -> str:
    """The API's ``detail`` (a message, or a list of field errors), as compact text."""
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        return response.text
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', []))}: {err.get('msg', '')}"
            for err in detail
        )
    return str(detail)
