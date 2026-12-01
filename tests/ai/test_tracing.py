"""Tracing (P-06 → D-46): local JSONL by default, Langfuse when its keys are set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from langfuse import Langfuse

from deskgraph.ai.tracing import JsonlTracer, LangfuseTracer, tracer_from_env


def test_jsonl_tracer_writes_one_line_per_finished_span(tmp_path: Path) -> None:
    tracer = JsonlTracer(tmp_path)
    trace = tracer.trace("agent", input={"task": "price SPY"}, metadata={"role": "sales"})
    gen = trace.child("model", kind="generation", input={"step": 1}, model="claude-opus-5-5")
    gen.end(output={"stop_reason": "tool_use"}, usage={"input": 120, "output": 30})
    tool = trace.child("price_instrument", kind="tool", input={"x": 1})
    tool.end(error="API returned 422: strike")
    trace.end(output={"status": "answered"})
    tracer.flush()

    (path,) = list(tmp_path.glob("*.jsonl"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["name"] for r in rows] == ["model", "price_instrument", "agent"]
    model, tool_row, root = rows
    assert {r["trace_id"] for r in rows} == {trace.trace_id}
    assert model["parent_id"] == root["span_id"]
    assert root["parent_id"] is None
    assert model["kind"] == "generation"
    assert model["model"] == "claude-opus-5-5"
    assert model["usage"] == {"input": 120, "output": 30}
    assert tool_row["error"] == "API returned 422: strike"
    assert root["metadata"] == {"role": "sales"}
    assert all(r["duration_ms"] >= 0 for r in rows)


class FakeObservation:
    def __init__(self, log: list[tuple[str, dict[str, Any]]], name: str) -> None:
        self.log, self.name, self.trace_id = log, name, "lf-trace"

    def start_observation(self, **kwargs: Any) -> FakeObservation:
        self.log.append(("start", kwargs))
        return FakeObservation(self.log, kwargs["name"])

    def update(self, **kwargs: Any) -> None:
        self.log.append((f"update {self.name}", kwargs))

    def end(self) -> None:
        self.log.append((f"end {self.name}", {}))


def test_langfuse_tracer_maps_spans_to_observations() -> None:
    log: list[tuple[str, dict[str, Any]]] = []

    class FakeClient:
        def start_observation(self, **kwargs: Any) -> FakeObservation:
            log.append(("start", kwargs))
            return FakeObservation(log, kwargs["name"])

        def flush(self) -> None:
            log.append(("flush", {}))

    tracer = LangfuseTracer(cast(Langfuse, FakeClient()))
    trace = tracer.trace("agent", input={"task": "t"}, metadata={"role": "sales"})
    gen = trace.child("model", kind="generation", input={"step": 1}, model="claude-opus-5-5")
    gen.end(output={"ok": True}, usage={"input": 10, "output": 2})
    tool = trace.child("create_quote", kind="tool", input={})
    tool.end(error="boom")
    trace.end(output={"status": "answered"})
    tracer.flush()

    starts = [kw for event, kw in log if event == "start"]
    assert starts[0]["as_type"] == "agent"
    assert starts[1]["as_type"] == "generation"
    assert starts[1]["model"] == "claude-opus-5-5"
    assert starts[2]["as_type"] == "tool"
    gen_update = next(kw for event, kw in log if event == "update model")
    assert gen_update["usage_details"] == {"input": 10, "output": 2}
    tool_update = next(kw for event, kw in log if event == "update create_quote")
    assert (tool_update["level"], tool_update["status_message"]) == ("ERROR", "boom")
    assert log[-1] == ("flush", {})


def test_tracer_from_env_picks_langfuse_only_with_both_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A real Langfuse client would register an exporter and send spans: no network here.
    built: list[dict[str, Any]] = []

    class FakeLangfuse:
        def __init__(self, **kwargs: Any) -> None:
            built.append(kwargs)

    monkeypatch.setattr("deskgraph.ai.tracing.Langfuse", FakeLangfuse)
    assert isinstance(tracer_from_env({}, trace_dir=tmp_path), JsonlTracer)
    assert isinstance(
        tracer_from_env({"LANGFUSE_PUBLIC_KEY": "pk"}, trace_dir=tmp_path), JsonlTracer
    )
    keys = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test"}
    tracer = tracer_from_env(keys | {"LANGFUSE_HOST": "https://us.cloud.langfuse.com"},
                             trace_dir=tmp_path)  # fmt: skip
    assert isinstance(tracer, LangfuseTracer)
    assert built == [{"public_key": "pk-lf-test", "secret_key": "sk-lf-test",
                      "base_url": "https://us.cloud.langfuse.com"}]  # fmt: skip
