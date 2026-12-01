"""FastAPI app: pricing, quotes and human approval, with lineage on every result.

Endpoints (SPEC component 6; the rest arrive in M3):

- ``POST /price``: price one instrument; any caller.
- ``POST /quotes``: create a pending quote, priced by the server; sales and
  structurers; needs an ``Idempotency-Key`` header.
- ``GET /quotes/{quote_id}``: read a quote; any desk role.
- ``POST /quotes/{quote_id}/approve``: approve or reject; human traders and desk
  heads only.

Identity is demo-level (ARCHITECTURE §9): ``X-Desk-Role`` and ``X-Desk-User``
headers. ``X-Request-ID`` is kept if sent, generated otherwise, echoed in the
response and written to the lineage and the audit log.

Run: ``uv run uvicorn deskgraph.api.app:app_from_env --factory``. OpenAPI docs
are served at ``/docs``.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request, Response, status
from fastapi.responses import JSONResponse

from deskgraph.api.lineage import Clock, EngineInfo, engine_info, utc_now
from deskgraph.api.pricing import lineage_for, price
from deskgraph.api.quotes import (
    Actor,
    DecisionRequest,
    IdempotencyConflictError,
    InMemoryQuoteStore,
    Quote,
    QuoteNotFoundError,
    QuotePermissionError,
    QuoteRequest,
    QuoteService,
    QuoteStateError,
    QuoteStore,
    Role,
)
from deskgraph.api.schemas import PriceRequest, PriceResponse

_ERROR_STATUS: dict[type[Exception], int] = {
    QuoteNotFoundError: status.HTTP_404_NOT_FOUND,
    QuotePermissionError: status.HTTP_403_FORBIDDEN,
    QuoteStateError: status.HTTP_409_CONFLICT,
    IdempotencyConflictError: status.HTTP_409_CONFLICT,
}


def request_id(
    response: Response,
    x_request_id: Annotated[str | None, Header(max_length=200)] = None,
) -> str:
    """The caller's ``X-Request-ID``, or a new one; echoed on the response."""
    rid = x_request_id or uuid.uuid4().hex
    response.headers["X-Request-ID"] = rid
    return rid


def actor(
    x_desk_role: Annotated[Role, Header()],
    x_desk_user: Annotated[str, Header(min_length=1, max_length=100)],
) -> Actor:
    return Actor(user=x_desk_user, role=x_desk_role)


RequestId = Annotated[str, Depends(request_id)]
DeskActor = Annotated[Actor, Depends(actor)]


def create_app(
    *,
    store: QuoteStore,
    clock: Clock = utc_now,
    engine: EngineInfo | None = None,
    new_id: Callable[[], str] | None = None,
) -> FastAPI:
    """The app on a given store; tests pass an in-memory store and a fixed clock.

    ``new_id`` makes quote ids deterministic (the evals' replay needs it); by default
    each quote gets a random UUID.
    """
    engine = engine or engine_info()
    service = (
        QuoteService(store, engine, clock, new_id) if new_id else QuoteService(store, engine, clock)
    )
    app = FastAPI(
        title="DeskGraph",
        version=engine.engine_version,
        summary="Equity derivatives pricing and human-approved quotes, with lineage.",
    )

    async def domain_error(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=_ERROR_STATUS[type(exc)])

    for error in _ERROR_STATUS:
        app.add_exception_handler(error, domain_error)

    @app.post("/price")
    def post_price(body: PriceRequest, rid: RequestId) -> PriceResponse:
        """Price one instrument. The response's lineage reproduces the number exactly."""
        priced = price(body)
        lineage = lineage_for(priced, body, engine, request_id=rid, at=clock())
        return PriceResponse(**priced.result.model_dump(), lineage=lineage)

    @app.post("/quotes", status_code=status.HTTP_201_CREATED)
    def post_quote(
        body: QuoteRequest,
        who: DeskActor,
        rid: RequestId,
        response: Response,
        idempotency_key: Annotated[str, Header(min_length=1, max_length=200)],
    ) -> Quote:
        """Create a pending quote. A retry with the same key returns the original (200)."""
        quote, created = service.create(body, who, idempotency_key, rid)
        if not created:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotent-Replayed"] = "true"
        return quote

    @app.get("/quotes/{quote_id}")
    def get_quote(quote_id: str, who: DeskActor, rid: RequestId) -> Quote:
        """Read a quote; a pending quote past its expiry is expired first."""
        return service.get(quote_id, rid)

    @app.post("/quotes/{quote_id}/approve")
    def approve_quote(
        quote_id: str, body: DecisionRequest, who: DeskActor, rid: RequestId
    ) -> Quote:
        """Approve or reject a pending quote. Human traders and desk heads only."""
        return service.decide(quote_id, body, who, rid)

    return app


def app_from_env() -> FastAPI:
    """Postgres when ``DESKGRAPH_DATABASE_URL`` is set, otherwise an in-memory store."""
    url = os.environ.get("DESKGRAPH_DATABASE_URL")
    if url:
        from deskgraph.api.postgres import PostgresQuoteStore

        return create_app(store=PostgresQuoteStore.connect(url))
    return create_app(store=InMemoryQuoteStore())
