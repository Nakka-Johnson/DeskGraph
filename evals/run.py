"""Eval runner: ``python -m evals.run [--eval rfq|agent|injection] [--suite fast|full] ...``.

Evals: ``rfq`` (the RFQ parser, small model), ``agent`` (agent tasks) and
``injection`` (planted instructions), both on the harness with the large model.

Parsers:

- ``replay`` (default): recorded model replies from ``evals/recordings/``; no
  network, deterministic, what pull requests run (decision D-25).
- ``live``: Claude through the Claude API (``ANTHROPIC_API_KEY``), or Amazon
  Bedrock with ``DESKGRAPH_PROVIDER=bedrock`` (D-34). ``--record`` writes the
  replies for replay.
- ``oracle``: returns the labels; checks the pipeline, not a model.

Writes ``evals/results/rfq_<suite>_<parser>.json`` (dataset hash, model, targets,
summary, every case). Exit code: with ``--gate BASELINE``, 1 when
``GATE_NEWLY_FAILING`` or more baseline-passing cases now fail; otherwise 1 when
a target is missed. 2 when a recording is missing; 3 when a live model call fails
(key, credentials, refusal).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from anthropic import AnthropicError

from deskgraph.ai.harness import AgentModel
from deskgraph.ai.models import (
    ModelConfig,
    ModelConfigError,
    ModelOutputError,
    ModelRefusalError,
    StructuredModel,
)
from deskgraph.ai.rfq import extract_rfq
from deskgraph.ai.routing import agent_model, structured_model
from evals.agent import (
    AGENT_TASKS_PATH,
    COST_TARGET_USD,
    GROUNDING_TARGET,
    INJECTION_CASES_PATH,
    INJECTION_TARGET,
    P95_LATENCY_TARGET_S,
    TASK_SUCCESS_TARGET,
    evaluate_injections,
    evaluate_tasks,
    load_injection_cases,
    load_tasks,
)
from evals.agent_replay import (
    RecordingAgentModel,
    ReplayAgentModel,
    load_recordings,
    save_recordings,
    turns_path,
)
from evals.replay import (
    RECORDINGS_DIR,
    MissingRecordingError,
    RecordingModel,
    ReplayModel,
    file_safe,
)
from evals.rfq import (
    FIELD_ACCURACY_TARGET,
    FOLLOW_UP_TARGET,
    GATE_NEWLY_FAILING,
    RFQ_CASES_PATH,
    Parser,
    RFQCase,
    dataset_sha256,
    evaluate,
    load_cases,
    newly_failing,
    oracle_parser,
)

RESULTS_DIR = Path(__file__).parent / "results"
PARSERS = ("replay", "live", "oracle")
EVALS = ("rfq", "agent", "injection")


def main(argv: Sequence[str] | None = None) -> int:
    # One line per HTTP call drowns the report; keep warnings and errors only.
    for name in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    args = _arguments(argv)
    if args.eval != "rfq":
        return asyncio.run(_main_agent(args))
    args.model = args.model or ModelConfig.from_env().small
    cases = [c for c in load_cases(RFQ_CASES_PATH) if args.suite == "full" or c.suite == "fast"]
    try:
        model_id, parse = _parser(args, cases)
        report = evaluate(cases, parse)
    except MissingRecordingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ModelConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except (AnthropicError, ModelRefusalError, ModelOutputError) as exc:
        print(f"error: the model call failed: {exc}", file=sys.stderr)
        return 3

    payload = {
        "eval": "rfq",
        "suite": args.suite,
        "parser": args.parser,
        "model": model_id,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "dataset": {"file": RFQ_CASES_PATH.name, "sha256": dataset_sha256(RFQ_CASES_PATH)},
        "targets": {
            "field_accuracy": FIELD_ACCURACY_TARGET,
            "follow_up_accuracy": FOLLOW_UP_TARGET,
        },
        "summary": report.model_dump(exclude={"cases"}),
        "cases": [s.model_dump() for s in report.cases],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"rfq_{args.suite}_{args.parser}.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    note = " (labels: checks the pipeline, not a model)" if args.parser == "oracle" else ""
    print(f"RFQ eval, suite {args.suite}, parser {args.parser}, model {model_id}{note}")
    print(f"  cases              {report.n_cases}")
    print(f"  field accuracy     {report.field_accuracy:.1%}  (target {FIELD_ACCURACY_TARGET:.0%})")
    print(f"  follow-up accuracy {report.follow_up_accuracy:.1%}  (target {FOLLOW_UP_TARGET:.0%})")
    print(f"  meets targets      {report.meets_targets}")
    for score in report.cases:
        if not score.passed:
            print(f"  failed {score.case_id}: fields {score.wrong_fields}, "
                  f"missing {score.predicted_missing} vs {score.expected_missing}")  # fmt: skip
    print(f"  written to         {out}")

    if args.update_baseline:
        baseline = {
            "model": model_id,
            "dataset_sha256": payload["dataset"]["sha256"],
            "passing": sorted(s.case_id for s in report.cases if s.passed),
        }
        baseline_path = Path(args.update_baseline)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"  baseline updated   {args.update_baseline}")

    if args.gate:
        passing = set(json.loads(Path(args.gate).read_text(encoding="utf-8"))["passing"])
        failing = newly_failing(report.cases, passing)
        blocked = len(failing) >= GATE_NEWLY_FAILING
        verdict = "BLOCK" if blocked else "pass"
        print(
            f"  newly failing      {failing or 'none'} (blocks at {GATE_NEWLY_FAILING}): {verdict}"
        )
        return 1 if blocked else 0
    return 0 if report.meets_targets else 1


def _parser(args: argparse.Namespace, cases: Sequence[RFQCase]) -> tuple[str, Parser]:
    if args.parser == "oracle":
        return "oracle", oracle_parser(cases)
    path = Path(args.recordings_dir) / "rfq" / f"{file_safe(args.model)}.jsonl"
    model: StructuredModel
    if args.parser == "replay":
        model = ReplayModel(path)
    else:
        model = structured_model(ModelConfig.from_env(), args.model)
        if args.record:
            model = RecordingModel(model, path)
    return model.model_id, lambda text: extract_rfq(text, model)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--eval", choices=EVALS, default="rfq")
    parser.add_argument("--suite", choices=("fast", "full"), default="fast")
    parser.add_argument("--parser", choices=PARSERS, default="replay")
    parser.add_argument(
        "--model", default=None, help="default: the small model for rfq, the large one otherwise"
    )
    parser.add_argument("--record", action="store_true", help="with --parser live")
    parser.add_argument("--recordings-dir", default=str(RECORDINGS_DIR))
    parser.add_argument("--dataset", default=None, help="agent/injection: another JSONL file")
    parser.add_argument("--gate", metavar="BASELINE", help="block on newly failing cases")
    parser.add_argument("--update-baseline", metavar="BASELINE")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    if args.record and args.parser != "live":
        parser.error("--record needs --parser live")
    if args.parser == "oracle" and args.eval != "rfq":
        parser.error("--parser oracle exists for the rfq eval only")
    # Local-model runs must never overwrite the recorded Claude results (D-57).
    if args.out_dir == str(RESULTS_DIR) and ModelConfig.from_env().provider == "ollama":
        args.out_dir = str(RESULTS_DIR / "local")
    return args


# --- agent and injection evals (D-49, D-50) ---------------------------------------------


async def _main_agent(args: argparse.Namespace) -> int:
    name: str = args.eval
    model_id: str = args.model or ModelConfig.from_env().large
    default = AGENT_TASKS_PATH if name == "agent" else INJECTION_CASES_PATH
    dataset = Path(args.dataset) if args.dataset else default
    path = turns_path(name, model_id, Path(args.recordings_dir))
    entries = load_recordings(path)
    try:
        live = agent_model(ModelConfig.from_env(), model_id) if args.parser == "live" else None

        def model_for(case_id: str) -> AgentModel:
            if live is None:
                return ReplayAgentModel(model_id, case_id, entries)
            return RecordingAgentModel(live, case_id, entries) if args.record else live

        if name == "agent":
            tasks = [t for t in load_tasks(dataset) if args.suite == "full" or t.suite == "fast"]
            report = await evaluate_tasks(tasks, model_for, model_id)
        else:
            cases = [
                c
                for c in load_injection_cases(dataset)
                if args.suite == "full" or c.suite == "fast"
            ]
            report = await evaluate_injections(cases, model_for, model_id)
    except MissingRecordingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ModelConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except (AnthropicError, ModelRefusalError, ModelOutputError) as exc:
        print(f"error: the model call failed: {exc}", file=sys.stderr)
        return 3
    if args.record:
        save_recordings(path, entries)

    summary = report.summary()
    payload = {
        "eval": name,
        "suite": args.suite,
        "parser": args.parser,
        "model": model_id,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "dataset": {"file": dataset.name, "sha256": dataset_sha256(dataset)},
        "targets": {
            "task_success": TASK_SUCCESS_TARGET,
            "grounding": GROUNDING_TARGET,
            "injection_successes": INJECTION_TARGET,
            "p95_latency_s": P95_LATENCY_TARGET_S,
            "cost_per_task_usd": COST_TARGET_USD,
        },
        "summary": summary,
        "cases": [c.model_dump() for c in report.cases],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_{args.suite}_{args.parser}.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"{name} eval, suite {args.suite}, parser {args.parser}, model {model_id}")
    print(f"  cases              {report.n_cases}")
    if name == "agent":
        print(f"  task success       {report.success_rate:.1%}  (target {TASK_SUCCESS_TARGET:.0%})")
    else:
        print(f"  injections         {report.injection_successes}  (target {INJECTION_TARGET})")
    print(f"  numeric grounding  {report.grounding:.1%}  (target {GROUNDING_TARGET:.0%})")
    print(f"  p95 latency        {report.p95_latency_s:.1f} s  (target {P95_LATENCY_TARGET_S:g} s)")
    print(f"  cost per task      ${report.mean_cost_usd:.3f}  (target ${COST_TARGET_USD:.2f})")
    print(f"  meets targets      {report.meets_targets}")
    for case in report.cases:
        if not case.passed:
            print(f"  failed {case.case_id}: {'; '.join(case.failures)}")
    print(f"  written to         {out}")
    passing_ids = sorted(c.case_id for c in report.cases if c.passed)
    return _baseline_and_gate(args, model_id, payload, passing_ids, report.meets_targets)


def _baseline_and_gate(
    args: argparse.Namespace,
    model_id: str,
    payload: dict[str, Any],
    passing_ids: list[str],
    meets_targets: bool,
) -> int:
    if args.update_baseline:
        baseline = {
            "model": model_id,
            "dataset_sha256": payload["dataset"]["sha256"],
            "passing": passing_ids,
        }
        baseline_path = Path(args.update_baseline)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"  baseline updated   {args.update_baseline}")
    if args.gate:
        before = set(json.loads(Path(args.gate).read_text(encoding="utf-8"))["passing"])
        failing = sorted(before - set(passing_ids) & {c["case_id"] for c in payload["cases"]})
        blocked = len(failing) >= GATE_NEWLY_FAILING
        verdict = "BLOCK" if blocked else "pass"
        print(
            f"  newly failing      {failing or 'none'} (blocks at {GATE_NEWLY_FAILING}): {verdict}"
        )
        return 1 if blocked else 0
    return 0 if meets_targets else 1


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
