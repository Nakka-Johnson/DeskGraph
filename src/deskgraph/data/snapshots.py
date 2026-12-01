"""Build, save and load MarketSnapshots (D-60).

A snapshot is built from a cleaned chain (``data.chains``) and saved, insert-only,
under its content hash:

    data/snapshots/<hex id>/snapshot.json       the canonical content, reloaded exactly
    data/snapshots/<hex id>/chain_clean.parquet every cleaned quote with its vol
    data/snapshots/<hex id>/meta.json           provenance: raw file sha256, cleaning
                                                rules and version, rows removed by reason,
                                                parity fit per expiry

Saving the same snapshot again changes nothing; loading recomputes the hash and
refuses content that no longer matches its id (WHEN_IN_DOUBT rule 6).
"""

from __future__ import annotations

import dataclasses
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from deskgraph.core.snapshot import ExpirySlice, MarketSnapshot
from deskgraph.data.chains import RAW_DIR, REPO_ROOT, CleanChain, clean_chain, load_raw_chain
from deskgraph.data.rates import RATES_DIR, treasury_curve

SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"


class SnapshotIntegrityError(RuntimeError):
    """A stored snapshot's content no longer matches its id."""


def snapshot_from(chain: CleanChain) -> MarketSnapshot:
    """One slice per expiry: parity forward, curve discount factor, cleaned vols by strike."""
    slices = []
    for expiry in sorted(chain.forwards):
        rows = chain.frame.filter(pl.col("expiry") == expiry).sort("strike")
        if rows.is_empty():
            continue
        fit = chain.forwards[expiry]
        slices.append(
            ExpirySlice(
                expiry=expiry,
                expiry_years=float(rows["expiry_years"][0]),
                forward=fit.forward,
                discount_factor=fit.discount_factor,
                strikes=tuple(rows["strike"].to_list()),
                implied_vols=tuple(rows["implied_vol"].to_list()),
                option_types=tuple(rows["option_type"].to_list()),
            )
        )
    return MarketSnapshot(
        ticker=chain.raw.ticker,
        as_of=chain.raw.captured_at,
        spot=chain.raw.spot,
        slices=tuple(slices),
    )


class SnapshotStore:
    """Insert-only snapshot files under ``root``, one folder per content hash."""

    def __init__(self, root: Path = SNAPSHOTS_DIR) -> None:
        self.root = root

    def folder(self, snapshot_id: str) -> Path:
        return self.root / snapshot_id.removeprefix("sha256:")

    def save(self, snapshot: MarketSnapshot, chain: CleanChain) -> Path:
        """Write the snapshot once; saving it again leaves the files untouched."""
        folder = self.folder(snapshot.snapshot_id)
        if (folder / "snapshot.json").exists():
            return folder
        folder.mkdir(parents=True, exist_ok=True)
        chain.frame.write_parquet(folder / "chain_clean.parquet")
        meta = {
            "snapshot_id": snapshot.snapshot_id,
            "ticker": snapshot.ticker,
            "as_of": snapshot.as_of.isoformat(),
            "trade_date": chain.raw.trade_date.isoformat(),
            "spot": snapshot.spot,
            "raw_chain_sha256": chain.raw.sha256,
            "cleaning": dataclasses.asdict(chain.config),
            "removed": chain.removed,
            "n_quotes": chain.frame.height,
            "forwards": {
                e.isoformat(): dataclasses.asdict(f) for e, f in sorted(chain.forwards.items())
            },
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        # Written last: its presence marks a complete snapshot.
        (folder / "snapshot.json").write_text(_dump(snapshot), encoding="utf-8")
        return folder

    def get(self, snapshot_id: str) -> MarketSnapshot:
        path = self.folder(snapshot_id) / "snapshot.json"
        if not path.exists():
            raise LookupError(f"no snapshot {snapshot_id} in {self.root}")
        snapshot = _load(path.read_text(encoding="utf-8"))
        if snapshot.snapshot_id != snapshot_id:
            raise SnapshotIntegrityError(
                f"{path}: content hashes to {snapshot.snapshot_id}, not {snapshot_id}"
            )
        return snapshot


def build_snapshot(
    ticker: str,
    trade_date: date,
    *,
    chains_root: Path = RAW_DIR,
    rates_root: Path = RATES_DIR,
    store: SnapshotStore | None = None,
    fetch_rates: bool = True,
) -> MarketSnapshot:
    """Load a captured day, clean it against the Treasury curve, build and save its snapshot."""
    raw = load_raw_chain(ticker, trade_date, root=chains_root)
    curve = treasury_curve(trade_date, root=rates_root, fetch=fetch_rates)
    chain = clean_chain(raw, curve)
    snapshot = snapshot_from(chain)
    (store or SnapshotStore()).save(snapshot, chain)
    return snapshot


def _dump(snapshot: MarketSnapshot) -> str:
    data: dict[str, Any] = {
        "ticker": snapshot.ticker,
        "as_of": snapshot.as_of.isoformat(),
        "spot": snapshot.spot,
        "slices": [
            {
                "expiry": s.expiry.isoformat(),
                "expiry_years": s.expiry_years,
                "forward": s.forward,
                "discount_factor": s.discount_factor,
                "strikes": list(s.strikes),
                "implied_vols": list(s.implied_vols),
                "option_types": list(s.option_types),
            }
            for s in snapshot.slices
        ],
    }
    # json writes floats with repr, so they reload exactly.
    return json.dumps(data, indent=1) + "\n"


def _load(text: str) -> MarketSnapshot:
    data = json.loads(text)
    return MarketSnapshot(
        ticker=data["ticker"],
        as_of=datetime.fromisoformat(data["as_of"]),
        spot=data["spot"],
        slices=tuple(
            ExpirySlice(
                expiry=date.fromisoformat(s["expiry"]),
                expiry_years=s["expiry_years"],
                forward=s["forward"],
                discount_factor=s["discount_factor"],
                strikes=tuple(s["strikes"]),
                implied_vols=tuple(s["implied_vols"]),
                option_types=tuple(s["option_types"]),
            )
            for s in data["slices"]
        ),
    )
