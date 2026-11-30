"""HTTP client the MCP tools use to reach the DeskGraph API (D-05).

Every request carries the session's desk role and the user id
``agent:<role>``. The ``agent:`` prefix marks the caller as the AI agent, which
the API never lets approve or reject a quote (D-04), whatever the role.
"""

from __future__ import annotations

from typing import Any

import httpx2

AGENT_USER_PREFIX = "agent:"


class ApiError(RuntimeError):
    """The API answered with an error status; ``detail`` is its message."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"API returned {status}: {detail}")
        self.status = status
        self.detail = detail


class DeskApiClient:
    def __init__(self, http: httpx2.AsyncClient, *, role: str) -> None:
        self.http = http
        self.role = role
        self.headers = {"X-Desk-Role": role, "X-Desk-User": f"{AGENT_USER_PREFIX}{role}"}

    async def price(self, body: dict[str, Any]) -> dict[str, Any]:
        """``POST /price``: the result with its lineage."""
        return await self._post("/price", body)

    async def create_quote(self, body: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        """``POST /quotes``: a pending quote; the same key returns the original quote."""
        return await self._post("/quotes", body, {"Idempotency-Key": idempotency_key})

    async def _post(
        self, path: str, body: dict[str, Any], extra: dict[str, str] | None = None
    ) -> dict[str, Any]:
        response = await self.http.post(path, json=body, headers=self.headers | (extra or {}))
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
