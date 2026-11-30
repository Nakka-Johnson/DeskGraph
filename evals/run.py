"""Eval runner: ``python -m evals.run --suite fast|full [--parser NAME] [options]``.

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
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from anthropic import AnthropicError

from deskgraph.ai.models import (
    ClaudeModel,
    ModelConfig,
    ModelConfigError,
    ModelOutputError,
    ModelRefusalError,
    StructuredModel,
)
from deskgraph.ai.rfq import extract_rfq
from evals.replay import (
    RECORDINGS_DIR,
    MissingRecordingError,
    RecordingModel,
    ReplayModel,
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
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
    path = Path(args.recordings_dir) / "rfq" / f"{args.model}.jsonl"
    model: StructuredModel
    if args.parser == "replay":
        model = ReplayModel(path)
    else:
        model = ClaudeModel(args.model, ModelConfig.from_env().client())
        if args.record:
            model = RecordingModel(model, path)
    return model.model_id, lambda text: extract_rfq(text, model)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--suite", choices=("fast", "full"), default="fast")
    parser.add_argument("--parser", choices=PARSERS, default="replay")
    parser.add_argument("--model", default=ModelConfig.from_env().small)
    parser.add_argument("--record", action="store_true", help="with --parser live")
    parser.add_argument("--recordings-dir", default=str(RECORDINGS_DIR))
    parser.add_argument("--gate", metavar="BASELINE", help="block on newly failing cases")
    parser.add_argument("--update-baseline", metavar="BASELINE")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    if args.record and args.parser != "live":
        parser.error("--record needs --parser live")
    return args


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
