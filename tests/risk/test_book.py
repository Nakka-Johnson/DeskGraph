"""Positions, books and the synthetic test book (SPEC 5, D-72)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from deskgraph.core.instruments import (
    Autocallable,
    BarrierType,
    European,
    Monitoring,
    OptionType,
)
from deskgraph.core.snapshot import MarketSnapshot
from deskgraph.data.chains import year_fraction
from deskgraph.risk import (
    AutocallTerms,
    BarrierTerms,
    Book,
    BookConfig,
    Position,
    VanillaTerms,
    instrument,
    reference_strike,
    synthetic_book,
)

AS_OF = datetime(2026, 11, 26, 2, 17, 28, tzinfo=UTC)


def autocall_terms(**kw: object) -> AutocallTerms:
    fields: dict[str, object] = {
        "expiry": date(2027, 11, 25),
        "observation_dates": (date(2027, 5, 25), date(2027, 11, 25)),
        "autocall_level": 1.0,
        "coupon": 0.04,
        "knock_in_level": 0.6,
        "knock_in_monitoring": Monitoring.DAILY,
        "initial_spot": 716.7,
    }
    return AutocallTerms(**(fields | kw))  # type: ignore[arg-type]


# --- terms, positions, books -------------------------------------------------------------------


def test_terms_and_positions_are_validated() -> None:
    with pytest.raises(ValueError, match="strike"):
        VanillaTerms(OptionType.CALL, -1.0, date(2026, 12, 24))
    with pytest.raises(ValueError, match="barrier"):
        BarrierTerms(OptionType.PUT, 700.0, date(2026, 12, 24), 0.0, BarrierType.DOWN_IN)
    with pytest.raises(ValueError, match="last observation"):
        autocall_terms(observation_dates=(date(2027, 5, 25),))
    with pytest.raises(ValueError, match="increasing"):
        autocall_terms(observation_dates=(date(2027, 11, 25), date(2027, 11, 25)))
    with pytest.raises(ValueError, match="knock_in_level"):
        autocall_terms(knock_in_level=1.2)
    terms = VanillaTerms(OptionType.CALL, 700.0, date(2026, 12, 24))
    with pytest.raises(ValueError, match="quantity"):
        Position("P1", "SPY", terms, 0.0)
    with pytest.raises(ValueError, match="quantity"):
        Position("P1", "SPY", terms, float("nan"))
    with pytest.raises(ValueError, match="duplicate"):
        Book((Position("P1", "SPY", terms, 1.0), Position("P1", "SPY", terms, 2.0)))


def test_instruments_use_act365_to_4pm_new_york() -> None:
    vanilla = instrument(VanillaTerms(OptionType.PUT, 700.0, date(2026, 12, 24)), AS_OF)
    assert vanilla == European(OptionType.PUT, 700.0, year_fraction(AS_OF, date(2026, 12, 24)))
    note = instrument(autocall_terms(), AS_OF)
    assert isinstance(note, Autocallable)
    assert note.observation_times == (
        year_fraction(AS_OF, date(2027, 5, 25)),
        year_fraction(AS_OF, date(2027, 11, 25)),
    )
    assert note.initial_spot == 716.7
    later = datetime(2026, 12, 25, tzinfo=UTC)
    with pytest.raises(ValueError, match="expiry"):
        instrument(VanillaTerms(OptionType.PUT, 700.0, date(2026, 12, 24)), later)


def test_reference_strike_is_the_strike_or_the_initial_spot() -> None:
    """An autocallable's knocked-in payoff S_T/S0 is a put struck at S0."""
    assert reference_strike(VanillaTerms(OptionType.CALL, 700.0, date(2026, 12, 24))) == 700.0
    barrier = BarrierTerms(OptionType.PUT, 690.0, date(2026, 12, 24), 600.0, BarrierType.DOWN_IN)
    assert reference_strike(barrier) == 690.0
    assert reference_strike(autocall_terms()) == 716.7


# --- the synthetic book --------------------------------------------------------------------------


def test_synthetic_book_is_reproducible_with_the_requested_mix(snapshot: MarketSnapshot) -> None:
    book = synthetic_book(snapshot)
    assert len(book) == 1_000
    kinds = [type(p.terms) for p in book]
    assert kinds.count(VanillaTerms) == 950
    assert kinds.count(BarrierTerms) == 35
    assert kinds.count(AutocallTerms) == 15
    assert len({p.id for p in book}) == 1_000
    assert {p.ticker for p in book} == {"SPY"}
    assert synthetic_book(snapshot) == book
    assert synthetic_book(snapshot, BookConfig(seed=1)) != book


def test_vanillas_are_listed_contracts(snapshot: MarketSnapshot) -> None:
    """Listed expiries at least a week out, quoted strikes, round lots of 100."""
    slices = {s.expiry: s for s in snapshot.slices}
    vanillas = [p for p in synthetic_book(snapshot) if isinstance(p.terms, VanillaTerms)]
    for p in vanillas:
        assert isinstance(p.terms, VanillaTerms)
        s = slices[p.terms.expiry]
        assert s.expiry_years * 365 >= 7
        assert p.terms.strike in s.strikes
        assert p.quantity % 100 == 0
    assert {p.quantity > 0 for p in vanillas} == {True, False}
    assert {p.terms.option_type for p in vanillas} == set(OptionType)  # type: ignore[union-attr]


def test_exotics_have_sensible_levels(snapshot: MarketSnapshot) -> None:
    book = synthetic_book(snapshot)
    for p in book:
        match p.terms:
            case BarrierTerms(strike=k, barrier=h, barrier_type=kind):
                assert (h < k) if kind.is_down else (h > k)
            case AutocallTerms() as t:
                assert t.initial_spot == snapshot.spot
                assert p.quantity < 0  # notes sold to clients
                assert t.observation_dates[-1] == t.expiry
                assert len(t.observation_dates) % 4 == 0  # quarterly, whole years
            case VanillaTerms():
                pass
