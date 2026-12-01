"""RFQ eval: dataset consistency, field-accuracy scoring and the runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deskgraph.ai.rfq import RFQ, OptionType, Product, missing_fields
from evals.rfq import (
    FIELD_ACCURACY_TARGET,
    FOLLOW_UP_TARGET,
    RFQ_CASES_PATH,
    RFQCase,
    evaluate,
    load_cases,
    score_case,
)
from evals.run import main

CASES = load_cases(RFQ_CASES_PATH)

CALL = RFQ(
    underlying="SPY",
    product=Product.EUROPEAN,
    notional=1e7,
    tenor_years=1.0,
    option_type=OptionType.CALL,
    strike_pct=1.0,
)


def case(expected: RFQ, case_id: str = "t-1") -> RFQCase:
    return RFQCase(id=case_id, text="text", expected=expected, missing=missing_fields(expected))


# --- dataset ----------------------------------------------------------------------


def test_targets_are_the_agreed_ones() -> None:
    assert (FIELD_ACCURACY_TARGET, FOLLOW_UP_TARGET) == (0.95, 1.0)


def test_dataset_has_forty_cases_with_unique_ids_and_texts() -> None:
    assert len(CASES) == 40  # grown in steps of 20 (D-40)
    assert len({c.id for c in CASES}) == len(CASES)
    assert len({c.text for c in CASES}) == len(CASES)


def test_labelled_missing_fields_match_the_schema_rules() -> None:
    for c in CASES:
        assert c.missing == missing_fields(c.expected), c.id


def test_dataset_covers_every_product_and_has_incomplete_requests() -> None:
    complete = [c for c in CASES if not c.missing]
    for product in Product:
        assert sum(c.expected.product is product for c in complete) >= 3, product
    assert sum(bool(c.missing) for c in CASES) >= 6


def test_case_rejects_inconsistent_missing_labels() -> None:
    with pytest.raises(ValueError, match="missing"):
        RFQCase(id="bad", text="t", expected=CALL, missing=["notional"])


# --- scoring ----------------------------------------------------------------------


def test_perfect_prediction() -> None:
    score = score_case(case(CALL), CALL)
    assert score.fields_scored == score.fields_correct == 6
    assert score.wrong_fields == []
    assert score.follow_up_correct


def test_fields_empty_in_both_are_not_scored() -> None:
    assert score_case(case(RFQ(underlying="SPY")), RFQ(underlying="SPY")).fields_scored == 1


def test_a_guessed_value_counts_as_wrong() -> None:
    # The request never gave a coupon; inventing one is an error, not a bonus.
    guessed = CALL.model_copy(update={"coupon_pa": 0.08})
    score = score_case(case(CALL), guessed)
    assert (score.fields_scored, score.fields_correct) == (7, 6)
    assert score.wrong_fields == ["coupon_pa"]


def test_a_dropped_required_value_breaks_the_follow_up_too() -> None:
    dropped = CALL.model_copy(update={"strike_pct": None})
    score = score_case(case(CALL), dropped)
    assert score.wrong_fields == ["strike_pct"]
    assert not score.follow_up_correct
    assert score.predicted_missing == ["strike_pct"]


def test_guessing_a_missing_field_fails_the_follow_up() -> None:
    incomplete = CALL.model_copy(update={"notional": None})
    score = score_case(case(incomplete), CALL)
    assert score.wrong_fields == ["notional"]
    assert not score.follow_up_correct


def test_numbers_compare_with_a_tiny_tolerance() -> None:
    close = CALL.model_copy(update={"strike_pct": 1.0 + 1e-12})
    off = CALL.model_copy(update={"strike_pct": 1.01})
    assert score_case(case(CALL), close).wrong_fields == []
    assert score_case(case(CALL), off).wrong_fields == ["strike_pct"]


def test_evaluate_summarises_accuracy_and_targets() -> None:
    cases = [case(CALL, "a"), case(CALL.model_copy(update={"notional": None}), "b")]
    report = evaluate(cases, parse=lambda text: CALL)
    # Case a: 6/6 and follow-up right. Case b: notional guessed: 5/6 and follow-up wrong.
    assert report.field_accuracy == pytest.approx(11 / 12)
    assert report.follow_up_accuracy == 0.5
    assert report.missing_field_follow_up_accuracy == 0.0
    assert not report.meets_targets


def test_parser_that_extracts_nothing_scores_zero() -> None:
    report = evaluate(CASES, parse=lambda text: RFQ())
    assert report.field_accuracy == 0.0
    assert not report.meets_targets


# --- runner -----------------------------------------------------------------------


def test_runner_with_the_oracle_parser_writes_a_perfect_report(tmp_path: Path) -> None:
    # The oracle returns the labels: it checks the pipeline, not a model.
    assert main(["--suite", "fast", "--parser", "oracle", "--out-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "rfq_fast_oracle.json").read_text(encoding="utf-8"))
    assert report["summary"]["n_cases"] == 40
    assert report["summary"]["field_accuracy"] == 1.0
    assert report["summary"]["meets_targets"] is True
    assert report["dataset"]["sha256"].startswith("sha256:")
    assert len(report["cases"]) == 40
