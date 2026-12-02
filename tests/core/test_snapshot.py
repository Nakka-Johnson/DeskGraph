"""MarketSnapshot: immutable, validated, identified by a content hash (D-60)."""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, date, datetime

import pytest

from deskgraph.core.snapshot import ExpirySlice, MarketSnapshot

AS_OF = datetime(2026, 11, 26, 2, 17, 28, tzinfo=UTC)


def slice_(expiry: date = date(2026, 12, 24), **kw: object) -> ExpirySlice:
    fields: dict[str, object] = {
        "expiry": expiry,
        "expiry_years": 0.0787,
        "forward": 718.2,
        "discount_factor": 0.9968,
        "strikes": (700.0, 720.0, 740.0),
        "implied_vols": (0.19, 0.16, 0.14),
        "option_types": ("put", "call", "call"),
    }
    return ExpirySlice(**(fields | kw))  # type: ignore[arg-type]


def snapshot(**kw: object) -> MarketSnapshot:
    fields: dict[str, object] = {
        "ticker": "SPY",
        "as_of": AS_OF,
        "spot": 716.7,
        "slices": (slice_(),),
    }
    return MarketSnapshot(**(fields | kw))  # type: ignore[arg-type]


def test_rate_and_carry_come_from_the_slice() -> None:
    s = slice_()
    assert s.rate == pytest.approx(-math.log(0.9968) / 0.0787)
    # F = S·exp((r − q)T)  =>  q = r − ln(F/S)/T
    assert s.dividend_yield(716.7) == pytest.approx(s.rate - math.log(718.2 / 716.7) / 0.0787)


def two_slice_snapshot() -> MarketSnapshot:
    near = slice_(date(2026, 12, 24), expiry_years=0.08, forward=718.0, discount_factor=0.9968)
    far = slice_(date(2027, 12, 17), expiry_years=1.06, forward=743.0, discount_factor=0.9600)
    return snapshot(slices=(near, far))


def test_term_structure_reproduces_each_slice_exactly() -> None:
    snap = two_slice_snapshot()
    for s in snap.slices:
        assert snap.rate_at(s.expiry_years) == pytest.approx(s.rate, rel=1e-12)
        assert snap.forward_at(s.expiry_years) == pytest.approx(s.forward, rel=1e-12)
        assert snap.dividend_yield_at(s.expiry_years) == pytest.approx(
            s.dividend_yield(snap.spot), rel=1e-12
        )


def test_term_structure_is_linear_in_total_rate_and_carry_between_slices() -> None:
    """−ln DF(t) and ln(F(t)/S) are linear in t between expiries (flat forward rates)."""
    snap = two_slice_snapshot()
    near, far = snap.slices
    t = 0.5 * (near.expiry_years + far.expiry_years)
    total_rate = 0.5 * (near.rate * near.expiry_years + far.rate * far.expiry_years)
    carry = 0.5 * (math.log(near.forward / 716.7) + math.log(far.forward / 716.7))
    assert snap.rate_at(t) * t == pytest.approx(total_rate)
    assert snap.forward_at(t) == pytest.approx(716.7 * math.exp(carry))
    assert snap.dividend_yield_at(t) == pytest.approx(snap.rate_at(t) - carry / t)


def test_term_structure_keeps_the_end_rates_flat_outside_the_slices() -> None:
    snap = two_slice_snapshot()
    near, far = snap.slices
    assert snap.rate_at(0.01) == pytest.approx(near.rate)
    assert snap.dividend_yield_at(0.01) == pytest.approx(near.dividend_yield(716.7))
    assert snap.rate_at(3.0) == pytest.approx(far.rate)
    assert snap.dividend_yield_at(3.0) == pytest.approx(far.dividend_yield(716.7))
    with pytest.raises(ValueError, match="t"):
        snap.rate_at(0.0)
    with pytest.raises(ValueError, match="slices"):
        snapshot(slices=()).forward_at(1.0)


def test_snapshot_id_is_stable_and_changes_with_any_field() -> None:
    base = snapshot()
    assert base.snapshot_id.startswith("sha256:")
    assert base.snapshot_id == snapshot().snapshot_id
    assert base.snapshot_id != snapshot(spot=716.71).snapshot_id
    changed = slice_(implied_vols=(0.19, 0.16, 0.1400001))
    assert base.snapshot_id != snapshot(slices=(changed,)).snapshot_id
    later = AS_OF.replace(minute=18)
    assert base.snapshot_id != snapshot(as_of=later).snapshot_id


def test_snapshots_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot().spot = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"strikes": (700.0, 720.0)}, "same length"),
        ({"strikes": (720.0, 700.0, 740.0)}, "increasing"),
        ({"implied_vols": (0.19, -0.1, 0.14)}, "implied_vols"),
        ({"option_types": ("put", "call", "straddle")}, "option_types"),
        ({"forward": 0.0}, "forward"),
        ({"expiry_years": 0.0}, "expiry_years"),
    ],
)
def test_invalid_slices_are_refused(kw: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        slice_(**kw)  # type: ignore[arg-type]


def test_invalid_snapshots_are_refused() -> None:
    with pytest.raises(ValueError, match="timezone"):
        snapshot(as_of=datetime(2026, 11, 26, 2, 17))
    with pytest.raises(ValueError, match="increasing"):
        snapshot(slices=(slice_(date(2027, 1, 1)), slice_(date(2026, 12, 24))))
    with pytest.raises(ValueError, match="spot"):
        snapshot(spot=-1.0)
