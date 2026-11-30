"""Guardrails on the agent's output. First: the number check (D-03, D-45).

Every number in a final answer must come from a source. Anything else blocks
the whole answer, because the model never produces a number (D-03). Sources:

- values in a tool's output (prices, greeks, quotes, lineage);
- arguments of successful tool calls, which are what was priced (a "105%
  strike on spot 680" sent as 714.0 may be stated as 714.0);
- numbers in the user's own request ("60% knock-in");
- our own fixed text: the system prompt and the tool descriptions (unit
  wording such as "per 1.00 of spot").

Results still have to come from outputs: a price or greek appears nowhere else.

Matching tolerates how people write numbers, and nothing more:

- formatting: ``200,000`` is 200000; a leading sign may be dropped in prose
  (theta "a loss of 12.35" for −12.35);
- scale: ``99.82%`` is 0.9982 (or 99.82), ``25bp`` is 0.0025, ``5k`` is 5000,
  ``5m``/``5mm`` is 5,000,000 (or 5, as in a 5-month tenor), ``1bn`` is 10⁹;
- rounding to the precision shown: a number written with d decimals matches a
  source s when |written − s| ≤ ½·10⁻ᵈ (times the scale). So ``0.9982`` matches
  0.998206 but ``0.9983`` does not.

Identifiers are not numbers: digits inside words, hashes, ids and dates
(``rfq-008``, ``sha256:ab12``, a UUID, ``2026-12-10``) are skipped, and numbers
inside strings of a tool's output are not sources. Retrieved term-sheet chunks
join the sources in M3.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

_NUMBER = re.compile(
    r"(?<![\w.\-/:])"  # not inside a word, id, path or time
    r"(?P<sign>[-+−]?)"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)"
    r"(?P<frac>\.\d+)?"
    r"(?P<suffix>%|\s?(?:bps?|bn|mm|mn|k|m|yrs?|years?|y)\b)?"
    r"(?![\w\-/:]|\.\d)",
    re.IGNORECASE,
)

# Suffix → (main scale, other readings). "m" is millions on a desk, but also months.
_SCALES: dict[str, tuple[float, tuple[float, ...]]] = {
    "%": (0.01, (1.0,)),
    "bp": (1e-4, (1.0,)),
    "bps": (1e-4, (1.0,)),
    "k": (1e3, (1.0,)),
    "m": (1e6, (1.0,)),
    "mm": (1e6, (1.0,)),
    "mn": (1e6, (1.0,)),
    "bn": (1e9, (1.0,)),
}


@dataclass(frozen=True, slots=True)
class WrittenNumber:
    """A number as written: ``value`` before scaling, ``decimals`` shown, ``scale``
    from its suffix (0.01 for %, 10⁶ for m), and other readings of that suffix."""

    text: str
    value: float
    decimals: int
    scale: float
    other_scales: tuple[float, ...] = ()

    def readings(self) -> Iterator[float]:
        for scale in (self.scale, *self.other_scales):
            yield self.value * scale

    def matches(self, source: float) -> bool:
        """True if some reading, rounded to the shown precision, is the source (sign-blind)."""
        for scale in (self.scale, *self.other_scales):
            tolerance = 0.5 * 10.0**-self.decimals * scale
            if math.isclose(abs(self.value * scale), abs(source), rel_tol=1e-9, abs_tol=0.0):
                return True
            if abs(abs(self.value * scale) - abs(source)) <= tolerance * (1 + 1e-9):
                return True
        return False


@dataclass(frozen=True, slots=True)
class NumberCheck:
    """``unsupported`` lists the written numbers no source accounts for."""

    checked: int
    unsupported: list[str]

    @property
    def passed(self) -> bool:
        return not self.unsupported


def extract_numbers(text: str) -> list[WrittenNumber]:
    """Numbers written in ``text``, skipping digits that belong to identifiers."""
    out: list[WrittenNumber] = []
    for match in _NUMBER.finditer(text):
        digits = match["int"].replace(",", "")
        frac = match["frac"] or ""
        magnitude = float(digits + frac)
        value = -magnitude if match["sign"] in ("-", "−") else magnitude
        suffix = (match["suffix"] or "").strip().lower()
        scale, others = _SCALES.get(suffix, (1.0, ()))
        out.append(
            WrittenNumber(
                text=match.group(0).strip(),
                value=value,
                decimals=max(len(frac) - 1, 0),
                scale=scale,
                other_scales=others,
            )
        )
    return out


def check_numbers(
    answer: str,
    *,
    tool_outputs: Sequence[Any],
    user_text: str,
    tool_inputs: Sequence[Any] = (),
    trusted_text: str = "",
) -> NumberCheck:
    """Every number in ``answer`` must match a source (see the module docstring)."""
    sources = list(_json_numbers(tool_outputs)) + list(_json_numbers(tool_inputs))
    for text in (user_text, trusted_text):
        sources += [r for n in extract_numbers(text) for r in n.readings()]
    written = extract_numbers(answer)
    unsupported = [n.text for n in written if not any(n.matches(s) for s in sources)]
    return NumberCheck(checked=len(written), unsupported=unsupported)


def _json_numbers(value: Any) -> Iterable[float]:
    """Every int or float in a JSON-like value (not bools, not digits inside strings)."""
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        if math.isfinite(value):
            yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _json_numbers(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _json_numbers(item)
