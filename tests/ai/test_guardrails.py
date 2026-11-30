"""Number check (D-03, P-04 → D-45): every number in an answer must come from a source."""

from __future__ import annotations

import pytest

from deskgraph.ai.guardrails import check_numbers, extract_numbers

TOOL_OUTPUT = {
    "method": "monte_carlo",
    "price": 0.998206175000769,
    "std_error": 0.000103890729760416,
    "greeks": {"delta": 0.0123456, "theta": -12.3456},
    "lineage": {"seed": 42, "n_paths": 200000, "snapshot_id": "sha256:ab77"},
    "notional": 5000000.0,
}


def check(answer: str, user_text: str = "") -> list[str]:
    return check_numbers(answer, tool_outputs=[TOOL_OUTPUT], user_text=user_text).unsupported


# --- the SPEC's test: a made-up number is blocked --------------------------------------


def test_a_made_up_number_is_blocked() -> None:
    result = check_numbers(
        "The note is worth 0.95 per unit notional.", tool_outputs=[TOOL_OUTPUT], user_text=""
    )
    assert not result.passed
    assert result.unsupported == ["0.95"]


def test_numbers_from_tool_outputs_pass() -> None:
    result = check_numbers(
        "Price 0.998206 (standard error 0.000104) with 200,000 paths, seed 42.",
        tool_outputs=[TOOL_OUTPUT],
        user_text="",
    )
    assert result.passed, result.unsupported


# --- formatting and rounding ------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "about 0.998",  # rounded to the shown precision
        "0.9982",
        "99.82% of notional",  # a fraction shown as a percentage
        "99.8%",
        "200000 paths",
        "200,000 paths",
        "notional 5,000,000",
        "a 5m notional",
        "5mm",
        "theta -12.35 per year",
        "theta of 12.35 (a loss)",  # sign dropped in prose
        "delta 0.012",
    ],
)
def test_formatting_and_rounding_are_tolerated(answer: str) -> None:
    assert check(answer) == []


@pytest.mark.parametrize(
    ("answer", "unsupported"),
    [
        ("about 0.997", ["0.997"]),  # rounds the wrong way
        ("99.9% of notional", ["99.9%"]),
        ("a 6m notional", ["6m"]),
        ("delta 0.02", ["0.02"]),
        ("1,234.5 and 0.998", ["1,234.5"]),
    ],
)
def test_near_misses_are_blocked(answer: str, unsupported: list[str]) -> None:
    assert check(answer) == unsupported


def test_numbers_the_user_wrote_are_allowed() -> None:
    user = "Price me a 1y autocallable on SPY, 60% KI, quarterly, 8% p.a. coupon, 5m notional"
    assert check("Your 1y note with a 60% knock-in and an 8% coupon", user_text=user) == []
    assert check("a 65% knock-in", user_text=user) == ["65%"]


# --- what is not a number to check -------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "Quote 3f1c9a52-7d2e-4b8a-9c1d-0e5f6a7b8c9d is pending approval.",
        "Inputs sha256:ab12cd34 and case rfq-008.",
        "Ticker BRK.B and model claude-opus-5-5.",
    ],
)
def test_identifiers_are_not_numbers(answer: str) -> None:
    assert extract_numbers(answer) == []


def test_extract_reads_value_precision_and_scale() -> None:
    (n,) = extract_numbers("costs 99.82%")
    assert (n.text, n.value, n.decimals, n.scale) == ("99.82%", 99.82, 2, 0.01)
    (m,) = extract_numbers("on 5m notional")
    assert (m.value, m.scale) == (5.0, 1_000_000.0)
    (k,) = extract_numbers("-1,250.5")
    assert (k.value, k.decimals, k.scale) == (-1250.5, 1, 1.0)


def test_numbers_inside_strings_of_tool_output_are_not_sources() -> None:
    # "sha256:ab77" contains 77, but a hash is not a number the answer may quote.
    assert check("a 77% move") == ["77%"]


# --- what was priced, and our own wording (D-45, after the first live run) --------------


def test_arguments_of_successful_tool_calls_are_sources() -> None:
    # The model converts "105% strike on spot 680" to 714.0 for the tool; stating it is
    # stating what was priced.
    inputs = [{"instrument": {"strike": 714.0, "expiry": 0.5}, "market": {"spot": 680}}]
    result = check_numbers(
        "Strike 714.0 on spot 680.", tool_outputs=[], tool_inputs=inputs, user_text=""
    )
    assert result.passed
    assert not check_numbers(
        "Strike 741.0.", tool_outputs=[], tool_inputs=inputs, user_text=""
    ).passed


def test_our_own_fixed_text_is_a_source() -> None:
    trusted = "delta and gamma per 1.00 of spot, theta per year"
    result = check_numbers(
        "Delta 0.012 per 1.00 move in spot.",
        tool_outputs=[TOOL_OUTPUT],
        user_text="",
        trusted_text=trusted,
    )
    assert result.passed, result.unsupported
