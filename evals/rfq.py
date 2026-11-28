"""RFQ parsing eval: labelled cases, field-accuracy scoring and targets.

A case is a free-text request with its labelled ``RFQ`` and the required fields
it leaves out. Scoring compares a parser's ``RFQ`` with the label field by field:

- a field is scored when the label or the prediction has a value, so fields
  neither mentions don't inflate accuracy, and a guessed value counts as wrong;
- numbers match within a relative 1e-9 (0.6 vs 0.6000000000001), everything
  else exactly;
- the follow-up is right when the prediction's missing required fields equal
  the labelled ones: incomplete requests ask exactly for what's missing, and
  complete ones ask nothing.

Targets (decision D-26): field accuracy >= 95% and follow-up accuracy 100%.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from deskgraph.ai.rfq import RFQ, missing_fields

RFQ_CASES_PATH = Path(__file__).parent / "datasets" / "rfq_cases.jsonl"
FIELD_ACCURACY_TARGET = 0.95
FOLLOW_UP_TARGET = 1.0
GATE_NEWLY_FAILING = 2  # a pull request is blocked at this many newly failing cases (D-25)
_REL_TOL = 1e-9

Parser = Callable[[str], RFQ]


class RFQCase(BaseModel):
    """One labelled request; ``missing`` must agree with the schema's rules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    text: str = Field(min_length=1)
    expected: RFQ
    missing: list[str]
    suite: Literal["fast", "full"] = "fast"
    note: str | None = None

    @model_validator(mode="after")
    def _missing_matches_the_schema(self) -> Self:
        rule = missing_fields(self.expected)
        if self.missing != rule:
            raise ValueError(f"missing is labelled {self.missing}, the schema rules give {rule}")
        return self


class CaseScore(BaseModel):
    case_id: str
    fields_scored: int
    fields_correct: int
    wrong_fields: list[str]
    follow_up_correct: bool
    expected_missing: list[str]
    predicted_missing: list[str]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        """Every scored field right and the follow-up right."""
        return self.fields_correct == self.fields_scored and self.follow_up_correct


class RFQReport(BaseModel):
    n_cases: int
    fields_scored: int
    fields_correct: int
    field_accuracy: float
    follow_up_accuracy: float
    missing_field_follow_up_accuracy: float | None
    meets_targets: bool
    cases: list[CaseScore]


def load_cases(path: Path) -> list[RFQCase]:
    """Read a JSON Lines file of cases; errors name the line."""
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(RFQCase.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
    return cases


def dataset_sha256(path: Path) -> str:
    """Content hash of a dataset file, so every result names the exact data it used."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def score_case(case: RFQCase, predicted: RFQ) -> CaseScore:
    expected, got = case.expected.model_dump(), predicted.model_dump()
    scored = [name for name in RFQ.model_fields if (expected[name], got[name]) != (None, None)]
    wrong = [name for name in scored if not _same(expected[name], got[name])]
    predicted_missing = missing_fields(predicted)
    return CaseScore(
        case_id=case.id,
        fields_scored=len(scored),
        fields_correct=len(scored) - len(wrong),
        wrong_fields=wrong,
        follow_up_correct=predicted_missing == case.missing,
        expected_missing=case.missing,
        predicted_missing=predicted_missing,
    )


def evaluate(cases: Sequence[RFQCase], parse: Parser) -> RFQReport:
    """Run ``parse`` on every case and summarise against the targets."""
    scores = [score_case(case, parse(case.text)) for case in cases]
    scored = sum(s.fields_scored for s in scores)
    correct = sum(s.fields_correct for s in scores)
    field_accuracy = correct / scored if scored else 1.0
    follow_up = _share(s.follow_up_correct for s in scores)
    incomplete = [s.follow_up_correct for s in scores if s.expected_missing]
    return RFQReport(
        n_cases=len(scores),
        fields_scored=scored,
        fields_correct=correct,
        field_accuracy=field_accuracy,
        follow_up_accuracy=follow_up,
        missing_field_follow_up_accuracy=_share(incomplete) if incomplete else None,
        meets_targets=field_accuracy >= FIELD_ACCURACY_TARGET and follow_up >= FOLLOW_UP_TARGET,
        cases=scores,
    )


def newly_failing(scores: Sequence[CaseScore], baseline_passing: set[str]) -> list[str]:
    """Cases that passed in the baseline and fail now, sorted by id."""
    return sorted(s.case_id for s in scores if s.case_id in baseline_passing and not s.passed)


def oracle_parser(cases: Sequence[RFQCase]) -> Parser:
    """A parser that returns the labels: checks the eval pipeline, not a model."""
    labels = {case.text: case.expected for case in cases}
    return lambda text: labels[text]


def _same(expected: object, got: object) -> bool:
    if isinstance(expected, float) and isinstance(got, float):
        return math.isclose(expected, got, rel_tol=_REL_TOL, abs_tol=0.0)
    return expected == got


def _share(flags: Iterable[bool]) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 1.0
