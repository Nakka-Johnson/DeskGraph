"""API client retries: transient failures only, with exponential backoff (D-47)."""

from __future__ import annotations

import httpx2
import pytest

from deskgraph.ai.api_client import ApiError, DeskApiClient

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def client_with(statuses: list[int], max_retries: int = 3) -> tuple[DeskApiClient, list[float]]:
    replies = iter(statuses)
    waits: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        status = next(replies)
        body = {"price": 1.0} if status < 400 else {"detail": f"status {status}"}
        return httpx2.Response(status, json=body)

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), base_url="http://api")
    api = DeskApiClient(http, role="sales", max_retries=max_retries, backoff=0.5, sleep=sleep)
    return api, waits


async def test_transient_errors_are_retried_with_backoff() -> None:
    api, waits = client_with([503, 429, 200])
    assert await api.price({}) == {"price": 1.0}
    assert waits == [0.5, 1.0]


async def test_validation_errors_are_not_retried() -> None:
    api, waits = client_with([422, 200])
    with pytest.raises(ApiError, match="422"):
        await api.price({})
    assert waits == []


async def test_gives_up_after_the_retry_budget() -> None:
    api, waits = client_with([500, 502, 503, 504], max_retries=3)
    with pytest.raises(ApiError, match="504"):
        await api.price({})
    assert waits == [0.5, 1.0, 2.0]


async def test_connection_errors_are_retried() -> None:
    attempts = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx2.ConnectError("refused", request=request)
        return httpx2.Response(200, json={"price": 2.0})

    async def sleep(seconds: float) -> None:
        return None

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), base_url="http://api")
    api = DeskApiClient(http, role="sales", sleep=sleep)
    assert await api.price({}) == {"price": 2.0}
    assert attempts == 2
