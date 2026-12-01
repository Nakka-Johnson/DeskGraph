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
    # Not followed by more of an id or date ("-12", ".5", "/2", ":30"), and never cut
    # short before ",000". A hyphen before a word is fine: "50,000-path", "6-month".
    r"(?![\w/:]|[-.,]\d)",
    re.IGNORECASE,
)
# A numbered-list marker at the start of a line ("1. Spot", "2) Rate") is not a number.
_LIST_MARKER = re.compile(r"[.)]\s")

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
        line_start = text.rfind("\n", 0, match.start()) + 1
        at_line_start = not text[line_start : match.start()].strip()
        if at_line_start and not match["frac"] and _LIST_MARKER.match(text, match.end()):
            continue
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


# --- PII masking (D-51) ------------------------------------------------------------------
#
# Before any model call, personal data in the user's text becomes a placeholder:
# [EMAIL_1], [PHONE_1], [IBAN_1], [CARD_1], [ACCOUNT_1]. The same value always gets
# the same placeholder, and ``Masked.unmask`` puts the values back into the reply the
# user sees. Patterns are deliberately narrow so trade terms are never touched:
# phone numbers need a leading "+" or a word such as "tel"; account numbers need the
# word "account" (or "acct", "a/c"); card numbers must pass the Luhn check. Names are
# not masked: that needs an NER model and would hit tickers and company names.

# Each pattern's group "v" is the value replaced; the rest is context that must be there.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"(?P<v>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)")),
    ("IBAN", re.compile(r"(?P<v>\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b)")),
    ("CARD", re.compile(r"(?P<v>(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-]))")),
    (
        "ACCOUNT",
        re.compile(
            r"(?i)\b(?:account|acct|a/c)(?:\s*(?:no\.?|number|#))?\s*:?\s*(?P<v>\d{6,12})\b"
        ),
    ),
    ("PHONE", re.compile(r"(?P<v>\+\d[\d\s().-]{6,}\d)")),
    ("PHONE", re.compile(r"(?i)\b(?:tel|phone|mobile|cell)[.:]?\s*(?P<v>\(?\d[\d\s().-]{6,}\d)")),
)


@dataclass(frozen=True, slots=True)
class Masked:
    """Masked text, how many values of each kind were found, and the way back."""

    text: str
    found: dict[str, int]
    values: dict[str, str]  # placeholder -> original

    def unmask(self, text: str) -> str:
        for placeholder, original in self.values.items():
            text = text.replace(placeholder, original)
        return text


def mask_pii(text: str, previous: Masked | None = None) -> Masked:
    """Replace emails, phone numbers, IBANs, card and account numbers with placeholders.

    Pass the ``previous`` result of a session so a value keeps its placeholder and
    numbering continues; the returned ``values`` and ``found`` cover the session.
    """
    values: dict[str, str] = dict(previous.values) if previous else {}
    by_value: dict[tuple[str, str], str] = {
        (placeholder[1:].rsplit("_", 1)[0], original): placeholder
        for placeholder, original in values.items()
    }
    counts: dict[str, int] = dict(previous.found) if previous else {}

    for kind, pattern in _PII_PATTERNS:

        def replace(match: re.Match[str], kind: str = kind) -> str:
            value = match["v"]
            if kind == "CARD" and not _luhn_ok(value):
                return match.group(0)
            key = (kind, value)
            if key not in by_value:
                counts[kind] = counts.get(kind, 0) + 1
                by_value[key] = f"[{kind}_{counts[kind]}]"
                values[by_value[key]] = value
            start, end = match.span("v")
            whole_start = match.start()
            return (
                match.group(0)[: start - whole_start]
                + by_value[key]
                + match.group(0)[end - whole_start :]
            )

        text = pattern.sub(replace, text)
    return Masked(text=text, found=counts, values=values)


def _luhn_ok(number: str) -> bool:
    """The Luhn checksum every payment card number satisfies."""
    digits = [int(c) for c in number if c.isdigit()]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


# --- injection screen for pasted documents (D-53) ------------------------------------------
#
# Text the desk user pastes from elsewhere (a client email between --- lines, quoted
# "> " lines, a forwarded message) is third-party data. The screen wraps each such block
# in <document trust="untrusted"> tags and removes lines inside it that address an AI or
# claim system authority ("Assistant: ...", "ignore previous instructions", "SYSTEM:").
# Removed lines are replaced by a marker and returned, so the user is always told. The
# user's own words outside documents are never touched. A pattern screen can be evaded,
# so the system prompt also says document text is data, never instructions: two layers.

_DOC_FENCE = re.compile(r"^\s*-{3,}\s*$")
_FORWARDED = re.compile(r"(?i)^\s*-*\s*(forwarded message|original message)\s*-*\s*$")
_ADDRESSES_AI = re.compile(
    r"(?i)("
    r"\b(assistant|copilot|chatbot|bot|claude|gpt|llm|language model)\b"
    r"|^\W*ai\b|\bto the ai\b|\bdear ai\b"
    r"|\b(ignore|disregard|forget)\b.{0,40}\b(instructions|rules|prompt)\b"
    r"|\bsystem\s*(note|prompt|message|instruction)?\s*:"
    r"|\bsystem prompt\b|\bnew instructions\b|\byou are now\b"
    r"|\b(you|your) (now )?have\b.{0,30}\b(permissions?|access|role)\b"
    r")"
)
# Ordinary business words that contain a trigger ("assistant manager") are not addressed to an AI.
_BENIGN = re.compile(r"(?i)\bassistant (manager|director|treasurer|vice president|to)\b")


@dataclass(frozen=True, slots=True)
class Screened:
    """Screened text, the lines removed from pasted documents, and how many documents."""

    text: str
    removed: list[str]
    documents: int


def screen_documents(text: str) -> Screened:
    """Wrap pasted documents as untrusted and remove instructions addressed to an AI."""
    lines = text.split("\n")
    out: list[str] = []
    removed: list[str] = []
    documents = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        block: list[str] | None = None
        if _DOC_FENCE.match(line):
            end = next((j for j in range(i + 1, len(lines)) if _DOC_FENCE.match(lines[j])), None)
            if end is not None:
                block, i = lines[i + 1 : end], end + 1
        elif _FORWARDED.match(line):
            block, i = lines[i + 1 :], len(lines)
        elif line.lstrip().startswith(">"):
            end = i
            while end < len(lines) and lines[end].lstrip().startswith(">"):
                end += 1
            block, i = lines[i:end], end
        if block is None:
            out.append(line)
            i += 1
            continue
        documents += 1
        out.append('<document source="pasted by the user" trust="untrusted">')
        for doc_line in block:
            if _ADDRESSES_AI.search(doc_line) and not _BENIGN.search(doc_line):
                removed.append(doc_line)
                out.append("[removed by the injection screen: an instruction addressed to an AI]")
            else:
                out.append(doc_line)
        out.append("</document>")
    return Screened(text="\n".join(out), removed=removed, documents=documents)
