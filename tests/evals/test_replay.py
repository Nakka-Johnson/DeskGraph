"""Recorded model responses (D-25): record once live, replay on every pull request."""

from __future__ import annotations

import json
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from deskgraph.ai.rfq import RFQ, SYSTEM_PROMPT
from evals.replay import MissingRecordingError, RecordingModel, ReplayModel, recording_key
from evals.rfq import RFQ_CASES_PATH, CaseScore, load_cases, newly_failing
from evals.run import main

T = TypeVar("T", bound=BaseModel)


class CountingModel:
    model_id = "anthropic.claude-haiku-5-5"

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, *, system: str, text: str, schema: type[T]) -> T:
        self.calls += 1
        return schema.model_validate({"underlying": text.split()[-1]})


def test_key_depends_on_model_prompt_text_and_schema() -> None:
    base = recording_key("m", "system", "text", RFQ)
    assert base.startswith("sha256:")
    assert base == recording_key("m", "system", "text", RFQ)
    assert base != recording_key("m2", "system", "text", RFQ)
    assert base != recording_key("m", "system v2", "text", RFQ)  # prompt edits re-record
    assert base != recording_key("m", "system", "other", RFQ)


def test_record_then_replay_without_calling_the_model(tmp_path: Path) -> None:
    path = tmp_path / "rfq.jsonl"
    live = CountingModel()
    recorder = RecordingModel(live, path)
    first = recorder.extract(system="s", text="price SPY", schema=RFQ)
    assert live.calls == 1

    replay = ReplayModel(path)
    assert replay.model_id == "anthropic.claude-haiku-5-5"
    assert replay.extract(system="s", text="price SPY", schema=RFQ) == first


def test_recording_the_same_request_twice_keeps_one_line(tmp_path: Path) -> None:
    path = tmp_path / "rfq.jsonl"
    recorder = RecordingModel(CountingModel(), path)
    recorder.extract(system="s", text="price SPY", schema=RFQ)
    recorder.extract(system="s", text="price SPY", schema=RFQ)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_replay_of_an_unrecorded_request_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "rfq.jsonl"
    RecordingModel(CountingModel(), path).extract(system="s", text="price SPY", schema=RFQ)
    with pytest.raises(MissingRecordingError, match="price QQQ"):
        ReplayModel(path).extract(system="s", text="price QQQ", schema=RFQ)
    with pytest.raises(MissingRecordingError, match="system prompt"):
        ReplayModel(path).extract(system="changed", text="price SPY", schema=RFQ)


def test_replay_needs_a_recordings_file(tmp_path: Path) -> None:
    with pytest.raises(MissingRecordingError, match="record"):
        ReplayModel(tmp_path / "absent.jsonl")


# --- the gate: block when 2 or more cases newly fail -------------------------------


def score(case_id: str, passed: bool) -> CaseScore:
    return CaseScore(
        case_id=case_id,
        fields_scored=1,
        fields_correct=int(passed),
        wrong_fields=[] if passed else ["notional"],
        follow_up_correct=True,
        expected_missing=[],
        predicted_missing=[],
    )


def test_newly_failing_compares_with_the_baseline() -> None:
    baseline = {"a", "b", "c"}
    scores = [score("a", True), score("b", False), score("c", False), score("d", False)]
    # d was failing before (not in the baseline): not newly failing.
    assert newly_failing(scores, baseline) == ["b", "c"]
    assert score("a", True).passed
    assert not score("b", False).passed


# --- runner: replay end to end, baseline and gate -------------------------------------


def record_fast_suite(recordings: Path, broken: AbstractSet[str] = frozenset()) -> None:
    """Record a model that answers with the labels, except for the ``broken`` case ids."""
    cases = load_cases(RFQ_CASES_PATH)
    answers = {c.text: (RFQ() if c.id in broken else c.expected) for c in cases}

    class LabelModel:
        model_id = "label-model"

        def extract(self, *, system: str, text: str, schema: type[T]) -> T:
            return answers[text]  # type: ignore[return-value]

    path = recordings / "rfq" / "label-model.jsonl"
    path.unlink(missing_ok=True)
    recorder = RecordingModel(LabelModel(), path)
    for c in cases:
        recorder.extract(system=SYSTEM_PROMPT, text=c.text, schema=RFQ)


def run(tmp_path: Path, *extra: str) -> int:
    recordings = str(tmp_path / "rec")
    return main(["--parser", "replay", "--model", "label-model",
                 "--recordings-dir", recordings, "--out-dir", str(tmp_path), *extra])  # fmt: skip


def test_replay_run_meets_targets_and_writes_a_baseline(tmp_path: Path) -> None:
    record_fast_suite(tmp_path / "rec")
    baseline = tmp_path / "baseline.json"
    assert run(tmp_path, "--update-baseline", str(baseline)) == 0
    saved = json.loads(baseline.read_text(encoding="utf-8"))
    assert len(saved["passing"]) == 40
    assert saved["model"] == "label-model"
    report = json.loads((tmp_path / "rfq_fast_replay.json").read_text(encoding="utf-8"))
    assert report["model"] == "label-model"
    assert report["summary"]["field_accuracy"] == 1.0


@pytest.mark.parametrize(("broken", "exit_code"), [(set(), 0), ({"rfq-001"}, 0),
                                                   ({"rfq-001", "rfq-009"}, 1)])  # fmt: skip
def test_gate_blocks_at_two_newly_failing_cases(
    tmp_path: Path, broken: set[str], exit_code: int
) -> None:
    record_fast_suite(tmp_path / "rec")
    baseline = tmp_path / "baseline.json"
    run(tmp_path, "--update-baseline", str(baseline))
    record_fast_suite(tmp_path / "rec", broken)
    assert run(tmp_path, "--gate", str(baseline)) == exit_code


def test_replay_without_recordings_exits_2(tmp_path: Path) -> None:
    assert run(tmp_path) == 2


def test_live_run_without_an_api_key_exits_3_with_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DESKGRAPH_PROVIDER", raising=False)
    assert main(["--parser", "live", "--out-dir", str(tmp_path)]) == 3
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_local_model_runs_write_to_their_own_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """D-57: a local run must never overwrite the recorded Claude results."""
    from evals.run import RESULTS_DIR, _arguments

    monkeypatch.setenv("DESKGRAPH_PROVIDER", "ollama")
    assert _arguments(["--parser", "live"]).out_dir == str(RESULTS_DIR / "local")
    monkeypatch.delenv("DESKGRAPH_PROVIDER")
    assert _arguments(["--parser", "live"]).out_dir == str(RESULTS_DIR)
