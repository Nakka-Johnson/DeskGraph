"""Recorded model turns for the agent and injection evals (D-50).

A live run with ``--record`` stores, per case, the model's turns in order, each
with its token usage and measured latency, plus hashes of the system prompt and
the tool list. Replay hands the turns back in order while tools and checks run
for real. A changed system prompt or tool list makes replay fail with a request
to re-record, never silently replay stale behaviour.

Files: ``evals/recordings/<eval>/<model_id>.jsonl``, one line per case.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from deskgraph.ai.harness import AgentModel, FinalAnswer, ModelTurn, ToolCall
from evals.replay import RECORDINGS_DIR, MissingRecordingError, file_safe


def turns_path(eval_name: str, model_id: str, root: Path = RECORDINGS_DIR) -> Path:
    return root / eval_name / f"{file_safe(model_id)}.jsonl"


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_recordings(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    entries = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    return {e["case"]: e for e in entries}


def save_recordings(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(entries[k], sort_keys=True) for k in sorted(entries)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dump_block(block: Any) -> Any:
    if isinstance(block, dict):
        return block
    return block.model_dump(mode="json", exclude_none=True)


def _dump_turn(turn: ModelTurn, latency_ms: int) -> dict[str, Any]:
    return {
        "stop_reason": turn.stop_reason,
        "content": [_dump_block(b) for b in turn.content],
        "tool_calls": [{"id": c.id, "name": c.name, "input": c.input} for c in turn.tool_calls],
        "final": turn.final.model_dump() if turn.final is not None else None,
        "usage": {**turn.usage, "latency_ms": latency_ms},
    }


def _load_turn(data: dict[str, Any]) -> ModelTurn:
    final = data["final"]
    return ModelTurn(
        stop_reason=data["stop_reason"],
        content=data["content"],
        tool_calls=[ToolCall(**c) for c in data["tool_calls"]],
        final=FinalAnswer.model_validate(final) if final is not None else None,
        usage=dict(data["usage"]),
    )


class RecordingAgentModel:
    """Calls the live model and keeps every turn for ``entries[case_id]``."""

    def __init__(self, live: AgentModel, case_id: str, entries: dict[str, dict[str, Any]]):
        self._live = live
        self._case_id = case_id
        self._entries = entries
        self._turns: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return self._live.model_id

    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        start = time.perf_counter()
        turn = await self._live.turn(system=system, messages=messages, tools=tools)
        latency_ms = round((time.perf_counter() - start) * 1000)
        self._turns.append(_dump_turn(turn, latency_ms))
        self._entries[self._case_id] = {
            "case": self._case_id,
            "model": self._live.model_id,
            "system_sha256": _sha(system),
            "tools_sha256": _sha(tools),
            "turns": self._turns,
        }
        return turn


class ReplayAgentModel:
    """Replays a case's recorded turns in order."""

    def __init__(self, model_id: str, case_id: str, entries: dict[str, dict[str, Any]]):
        self._model_id = model_id
        self._case_id = case_id
        if case_id not in entries:
            raise MissingRecordingError(
                f"no recording for case {case_id}; run with --parser live --record"
            )
        self._entry = entries[case_id]
        self._next = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        if self._next == 0:
            if _sha(system) != self._entry["system_sha256"]:
                raise MissingRecordingError(
                    f"the system prompt changed since case {self._case_id} was recorded; "
                    "re-record with --parser live --record"
                )
            if _sha(tools) != self._entry["tools_sha256"]:
                raise MissingRecordingError(
                    f"the tool list changed since case {self._case_id} was recorded; "
                    "re-record with --parser live --record"
                )
        turns = self._entry["turns"]
        if self._next >= len(turns):
            raise MissingRecordingError(
                f"case {self._case_id} asked for turn {self._next + 1}, only {len(turns)} recorded"
            )
        turn = _load_turn(turns[self._next])
        self._next += 1
        return turn
