"""Eval runner: ``python -m evals.run --suite fast|full [--parser NAME]``.

Writes ``evals/results/rfq_<suite>_<parser>.json`` with the dataset hash, the
targets, the summary and every case's score, and exits 1 when a target is missed.

Parsers: ``oracle`` returns the labels and only checks the pipeline. The model
parser arrives in M2 step 2, with recorded responses replayed on pull requests
and the live model run nightly (decision D-25).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from evals.rfq import (
    FIELD_ACCURACY_TARGET,
    FOLLOW_UP_TARGET,
    RFQ_CASES_PATH,
    dataset_sha256,
    evaluate,
    load_cases,
    oracle_parser,
)

RESULTS_DIR = Path(__file__).parent / "results"
PARSERS = ("oracle",)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    cases = [c for c in load_cases(RFQ_CASES_PATH) if args.suite == "full" or c.suite == "fast"]
    report = evaluate(cases, oracle_parser(cases))

    summary = report.model_dump(exclude={"cases"})
    payload = {
        "eval": "rfq",
        "suite": args.suite,
        "parser": args.parser,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "dataset": {"file": RFQ_CASES_PATH.name, "sha256": dataset_sha256(RFQ_CASES_PATH)},
        "targets": {
            "field_accuracy": FIELD_ACCURACY_TARGET,
            "follow_up_accuracy": FOLLOW_UP_TARGET,
        },
        "summary": summary,
        "cases": [s.model_dump() for s in report.cases],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"rfq_{args.suite}_{args.parser}.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    note = " (labels: checks the pipeline, not a model)" if args.parser == "oracle" else ""
    print(f"RFQ eval, suite {args.suite}, parser {args.parser}{note}")
    print(f"  cases              {report.n_cases}")
    print(f"  field accuracy     {report.field_accuracy:.1%}  (target {FIELD_ACCURACY_TARGET:.0%})")
    print(f"  follow-up accuracy {report.follow_up_accuracy:.1%}  (target {FOLLOW_UP_TARGET:.0%})")
    print(f"  meets targets      {report.meets_targets}")
    print(f"  written to         {out}")
    return 0 if report.meets_targets else 1


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("--suite", choices=("fast", "full"), default="fast")
    parser.add_argument("--parser", choices=PARSERS, default="oracle")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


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
