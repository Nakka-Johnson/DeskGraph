"""Cut a small test fixture from one captured chain (M3 step 1).

    uv run python scripts/make_chain_fixture.py SPY 2026-11-25

Keeps every strike of four expiries nearest to 2 weeks, 1, 3 and 12 months, writes
``tests/fixtures/chains/<TICKER>/<DATE>/chain.parquet`` and a ``meta.json`` in the
capture's format with the counts and sha256 recomputed. ``data/raw`` is git-ignored;
this committed sample of public, delayed quotes lets tests run with no network.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
TARGET_DAYS = (14, 30, 91, 365)


def main(ticker: str, trade_date: str) -> None:
    src = ROOT / "data" / "raw" / "chains" / ticker / trade_date
    dst = ROOT / "tests" / "fixtures" / "chains" / ticker / trade_date
    frame = pl.read_parquet(src / "chain.parquet")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    day = date.fromisoformat(trade_date)
    expiries = sorted(frame["expiry"].unique().to_list())
    chosen = sorted({min(expiries, key=lambda e: abs((e - day).days - t)) for t in TARGET_DAYS})
    sample = frame.filter(pl.col("expiry").is_in(chosen))

    dst.mkdir(parents=True, exist_ok=True)
    parquet = dst / "chain.parquet"
    sample.write_parquet(parquet)
    meta |= {
        "n_expiries": len(chosen),
        "n_rows": sample.height,
        "n_calls": sample.filter(pl.col("option_type") == "C").height,
        "n_puts": sample.filter(pl.col("option_type") == "P").height,
        "chain_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        "fixture_of": f"data/raw/chains/{ticker}/{trade_date}, expiries {chosen}",
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", "utf-8")
    print(f"{sample.height} rows, expiries {chosen} -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
