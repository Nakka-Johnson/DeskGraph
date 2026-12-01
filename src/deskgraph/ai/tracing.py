"""Tracing for the agent: every model call, tool call and guardrail, with timing (D-46).

One trace per task; spans nest under it. Two backends behind one interface:

- ``JsonlTracer``: one JSON line per finished span in ``traces/`` (default; no
  account needed; git-ignored);
- ``LangfuseTracer``: Langfuse observations (agent, generation, tool,
  guardrail), used when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are
  set; ``LANGFUSE_HOST`` picks the region (default Langfuse Cloud EU).

Generation spans carry the model id and token usage, so cost per query can be
computed from the trace.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from langfuse import Langfuse

SpanKind = Literal["agent", "generation", "tool", "guardrail", "span"]
DEFAULT_TRACE_DIR = Path("traces")


class Span(Protocol):
    @property
    def trace_id(self) -> str: ...

    def child(
        self, name: str, *, kind: SpanKind, input: Any = None, model: str | None = None
    ) -> Span: ...

    def end(
        self,
        *,
        output: Any = None,
        usage: Mapping[str, int] | None = None,
        error: str | None = None,
    ) -> None: ...


class Tracer(Protocol):
    def trace(self, name: str, *, input: Any = None, metadata: Any = None) -> Span: ...

    def flush(self) -> None: ...


# --- JSONL --------------------------------------------------------------------------


class JsonlTracer:
    """Appends finished spans to ``<directory>/trace-YYYYMMDD.jsonl``."""

    def __init__(self, directory: Path = DEFAULT_TRACE_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"trace-{datetime.now(UTC):%Y%m%d}.jsonl"

    def trace(self, name: str, *, input: Any = None, metadata: Any = None) -> _JsonlSpan:
        return _JsonlSpan(
            self, uuid.uuid4().hex, None, name, "agent", input, None, metadata
        )  # fmt: skip

    def flush(self) -> None:
        """Lines are written as spans end; nothing is buffered."""

    def write(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str, allow_nan=False) + "\n")


class _JsonlSpan:
    def __init__(
        self,
        tracer: JsonlTracer,
        trace_id: str,
        parent_id: str | None,
        name: str,
        kind: SpanKind,
        input: Any,
        model: str | None,
        metadata: Any = None,
    ) -> None:
        self._tracer = tracer
        self._trace_id = trace_id
        self._parent_id = parent_id
        self._span_id = uuid.uuid4().hex[:16]
        self._name, self._kind, self._input = name, kind, input
        self._model, self._metadata = model, metadata
        self._started = datetime.now(UTC)
        self._t0 = time.perf_counter()

    @property
    def trace_id(self) -> str:
        return self._trace_id

    def child(
        self, name: str, *, kind: SpanKind, input: Any = None, model: str | None = None
    ) -> _JsonlSpan:
        return _JsonlSpan(self._tracer, self._trace_id, self._span_id, name, kind, input, model)

    def end(
        self,
        *,
        output: Any = None,
        usage: Mapping[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        self._tracer.write(
            {
                "trace_id": self._trace_id,
                "span_id": self._span_id,
                "parent_id": self._parent_id,
                "name": self._name,
                "kind": self._kind,
                "model": self._model,
                "started_at": self._started.isoformat(),
                "duration_ms": round((time.perf_counter() - self._t0) * 1000, 3),
                "input": self._input,
                "output": output,
                "usage": dict(usage) if usage else None,
                "error": error,
                "metadata": self._metadata,
            }
        )


class NullTracer:
    """Records nothing; for evals, which measure latency and cost themselves."""

    def trace(self, name: str, *, input: Any = None, metadata: Any = None) -> _NullSpan:
        return _NullSpan()

    def flush(self) -> None:
        pass


class _NullSpan:
    trace_id = "none"

    def child(
        self, name: str, *, kind: SpanKind, input: Any = None, model: str | None = None
    ) -> _NullSpan:
        return self

    def end(
        self,
        *,
        output: Any = None,
        usage: Mapping[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        pass


# --- Langfuse -----------------------------------------------------------------------


class LangfuseTracer:
    """Spans as Langfuse observations under one agent observation per task."""

    def __init__(self, client: Langfuse) -> None:
        self._client = client

    def trace(self, name: str, *, input: Any = None, metadata: Any = None) -> _LangfuseSpan:
        root: Any = self._client.start_observation(
            name=name, as_type="agent", input=input, metadata=metadata
        )
        return _LangfuseSpan(root)

    def flush(self) -> None:
        self._client.flush()


class _LangfuseSpan:
    def __init__(self, observation: Any) -> None:
        self._observation = observation

    @property
    def trace_id(self) -> str:
        return str(self._observation.trace_id)

    def child(
        self, name: str, *, kind: SpanKind, input: Any = None, model: str | None = None
    ) -> _LangfuseSpan:
        kwargs: dict[str, Any] = {"name": name, "as_type": kind, "input": input}
        if model is not None:
            kwargs["model"] = model
        return _LangfuseSpan(self._observation.start_observation(**kwargs))

    def end(
        self,
        *,
        output: Any = None,
        usage: Mapping[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        update: dict[str, Any] = {"output": output}
        if usage:
            update["usage_details"] = dict(usage)
        if error is not None:
            update["level"] = "ERROR"
            update["status_message"] = error
        self._observation.update(**update)
        self._observation.end()


def tracer_from_env(
    env: Mapping[str, str] | None = None, *, trace_dir: Path | None = None
) -> Tracer:
    """Langfuse when both keys are set, otherwise JSONL files."""
    values = os.environ if env is None else env
    public, secret = values.get("LANGFUSE_PUBLIC_KEY"), values.get("LANGFUSE_SECRET_KEY")
    if public and secret:
        host = values.get("LANGFUSE_HOST") or values.get("LANGFUSE_BASE_URL")
        return LangfuseTracer(Langfuse(public_key=public, secret_key=secret, base_url=host))
    directory = trace_dir or Path(values.get("DESKGRAPH_TRACE_DIR", str(DEFAULT_TRACE_DIR)))
    return JsonlTracer(directory)
