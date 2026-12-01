"""Record model responses once, replay them on every pull request (decision D-25).

A recording is keyed by a hash of everything that shapes the reply: model ID,
system prompt, input text and the output schema. Editing the prompt or the
schema therefore misses the old recordings, and replay fails loudly until they
are re-recorded with a live run (``python -m evals.run --parser live --record``).

Files are JSON Lines, one request per line, kept in ``evals/recordings/`` and
committed, so CI replays the exact replies the live model gave.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

from deskgraph.ai.models import StructuredModel

RECORDINGS_DIR = Path(__file__).parent / "recordings"


def file_safe(model_id: str) -> str:
    """A model id usable as a file name on every OS (qwen3:8b -> qwen3_8b)."""
    return model_id.replace(":", "_").replace("/", "_")


class MissingRecordingError(LookupError):
    """Replay was asked for a request that was never recorded."""


def recordings_path(eval_name: str, model_id: str) -> Path:
    return RECORDINGS_DIR / eval_name / f"{file_safe(model_id)}.jsonl"


def recording_key(model_id: str, system: str, text: str, schema: type[BaseModel]) -> str:
    payload = {
        "model": model_id,
        "system": system,
        "text": text,
        "schema": schema.__name__,
        "schema_json": schema.model_json_schema(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _system_hash(system: str) -> str:
    return "sha256:" + hashlib.sha256(system.encode("utf-8")).hexdigest()


def _load(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {str(row["key"]): row for row in rows}


class RecordingModel:
    """Calls the live model and writes each reply to the recordings file."""

    def __init__(self, live: StructuredModel, path: Path) -> None:
        self._live = live
        self._path = path
        self._rows = _load(path)

    @property
    def model_id(self) -> str:
        return self._live.model_id

    def extract[T: BaseModel](self, *, system: str, text: str, schema: type[T]) -> T:
        result = self._live.extract(system=system, text=text, schema=schema)
        key = recording_key(self.model_id, system, text, schema)
        self._rows[key] = {
            "key": key,
            "model": self.model_id,
            "system_sha256": _system_hash(system),
            "schema": schema.__name__,
            "text": text,
            "output": result.model_dump(mode="json", exclude_none=True),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lines = (json.dumps(row, ensure_ascii=False) for row in self._rows.values())
        self._path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return result


class ReplayModel:
    """Answers from the recordings file only; never calls a model."""

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise MissingRecordingError(
                f"no recordings at {path}; record them with "
                "`python -m evals.run --parser live --record`"
            )
        self._path = path
        self._rows = _load(path)
        models = {str(row["model"]) for row in self._rows.values()}
        if len(models) != 1:
            raise MissingRecordingError(f"{path} must hold one model's recordings, got {models}")
        self._model_id = models.pop()

    @property
    def model_id(self) -> str:
        return self._model_id

    def extract[T: BaseModel](self, *, system: str, text: str, schema: type[T]) -> T:
        row = self._rows.get(recording_key(self._model_id, system, text, schema))
        if row is not None:
            return schema.model_validate(row["output"])
        same_text = [r for r in self._rows.values() if r["text"] == text]
        if same_text and all(r["system_sha256"] != _system_hash(system) for r in same_text):
            reason = "the system prompt changed since it was recorded"
        else:
            reason = "it was never recorded"
        raise MissingRecordingError(
            f"no recording for {text!r} in {self._path.name}: {reason}; "
            "re-record with `python -m evals.run --parser live --record`"
        )
