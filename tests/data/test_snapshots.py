"""Building, saving and loading snapshots: content-hashed, insert-only (D-60)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from deskgraph.data.chains import CleanChain, clean_chain, load_raw_chain
from deskgraph.data.rates import treasury_curve
from deskgraph.data.snapshots import (
    SnapshotIntegrityError,
    SnapshotStore,
    build_snapshot,
    snapshot_from,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DAY = date(2026, 11, 25)


def clean() -> CleanChain:
    raw = load_raw_chain("SPY", DAY, root=FIXTURES / "chains")
    return clean_chain(raw, treasury_curve(DAY, root=FIXTURES / "rates", fetch=False))


def test_snapshot_holds_one_slice_per_expiry_from_the_clean_chain() -> None:
    chain = clean()
    snap = snapshot_from(chain)
    assert snap.ticker == "SPY"
    assert snap.spot == 716.7
    assert [s.expiry for s in snap.slices] == sorted(chain.forwards)
    assert sum(len(s.strikes) for s in snap.slices) == chain.frame.height
    for s in snap.slices:
        fit = chain.forwards[s.expiry]
        assert (s.forward, s.discount_factor) == (fit.forward, fit.discount_factor)


def test_the_same_inputs_always_give_the_same_snapshot_id() -> None:
    assert snapshot_from(clean()).snapshot_id == snapshot_from(clean()).snapshot_id


def test_save_then_get_round_trips_exactly(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    chain = clean()
    snap = snapshot_from(chain)
    folder = store.save(snap, chain)
    assert folder.name == snap.snapshot_id.removeprefix("sha256:")
    assert (folder / "chain_clean.parquet").exists()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["snapshot_id"] == snap.snapshot_id
    assert meta["raw_chain_sha256"] == chain.raw.sha256
    assert meta["cleaning"]["version"] == 1
    assert sum(meta["removed"].values()) + meta["n_quotes"] == chain.raw.frame.height
    assert store.get(snap.snapshot_id) == snap


def test_saving_twice_is_harmless_and_never_overwrites(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    chain = clean()
    snap = snapshot_from(chain)
    first = store.save(snap, chain)
    stamp = (first / "snapshot.json").stat().st_mtime_ns
    assert store.save(snap, chain) == first
    assert (first / "snapshot.json").stat().st_mtime_ns == stamp


def test_a_tampered_snapshot_is_refused(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    chain = clean()
    snap = snapshot_from(chain)
    folder = store.save(snap, chain)
    data = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
    data["spot"] = 999.0
    (folder / "snapshot.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotIntegrityError, match="content"):
        store.get(snap.snapshot_id)
    with pytest.raises(LookupError):
        store.get("sha256:" + "0" * 64)


def test_build_snapshot_does_it_all_from_a_captured_day(tmp_path: Path) -> None:
    snap = build_snapshot(
        "SPY",
        DAY,
        chains_root=FIXTURES / "chains",
        rates_root=FIXTURES / "rates",
        store=SnapshotStore(tmp_path),
        fetch_rates=False,
    )
    assert SnapshotStore(tmp_path).get(snap.snapshot_id) == snap
