"""The README eval table is generated from result files, never typed by hand."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.report import END, README, START, build_table, render


def write(results: Path, name: str, summary: dict[str, object]) -> None:
    payload = {"model": "claude-test", "summary": summary}
    (results / f"{name}_fast_live.json").write_text(json.dumps(payload), encoding="utf-8")


def test_table_is_built_from_the_result_files(tmp_path: Path) -> None:
    write(tmp_path, "rfq", {"n_cases": 40, "field_accuracy": 0.993, "follow_up_accuracy": 0.975})
    write(tmp_path, "agent", {"cases": 20, "success_rate": 1.0, "grounding": 0.95,
                              "p95_latency_s": 7.94, "mean_cost_usd": 0.0561})  # fmt: skip
    table = build_table(tmp_path)
    assert "| RFQ field accuracy | ≥ 95% | 99.3% | 40 cases, claude-test |" in table
    assert "| Numeric grounding, agent tasks | 100% | 95.0% | 20 cases, claude-test |" in table
    assert "| p95 latency, agent tasks | ≤ 30 s | 7.9 s |" in table
    assert "| Cost per task, agent tasks | ≤ $0.15 | $0.056 |" in table
    assert "injection" not in table  # no result file: no rows


def test_render_replaces_only_the_marked_block() -> None:
    readme = f"intro\n{START}\nold\n{END}\noutro"
    assert render(readme, "new") == f"intro\n{START}\nnew\n{END}\noutro"
    with pytest.raises(ValueError, match="markers"):
        render("no markers here", "x")


def test_the_committed_readme_is_up_to_date() -> None:
    """Fails when results change without re-running ``python -m evals.report``."""
    current = README.read_text(encoding="utf-8")
    assert render(current, build_table()) == current
