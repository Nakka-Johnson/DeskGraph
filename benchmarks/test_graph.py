"""Incremental against full revaluation through the dependency graph (SPEC component 4).

A book of 1,000 European options on 10 underlyings, 100 each, priced by Black-Scholes
as graph nodes; the book total reads every price. Bumping one underlying's spot
should recompute only its 100 prices and the total.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from itertools import count

from pytest_benchmark.fixture import BenchmarkFixture

from benchmarks._support import Results, timed
from deskgraph.core import black_scholes as bs
from deskgraph.core.instruments import European, OptionType
from deskgraph.core.market import MarketInputs
from deskgraph.graph import Graph, InputFamily, NodeFamily

TICKERS = [f"U{i}" for i in range(10)]
PER_TICKER = 100


@dataclass
class Book:
    graph: Graph
    spot: InputFamily[float]
    price: NodeFamily[float]
    total: NodeFamily[float]
    positions: dict[str, tuple[str, European]]


def build_book() -> Book:
    g = Graph()
    spot: InputFamily[float] = g.input("spot")
    vol: InputFamily[float] = g.input("vol")
    rate: InputFamily[float] = g.input("rate")
    positions = {
        f"{t}-{i}": (t, European(OptionType.CALL if i % 2 else OptionType.PUT,
                                 strike=80.0 + i * 0.4, expiry=0.25 + (i % 8) * 0.25))
        for t in TICKERS
        for i in range(PER_TICKER)
    }  # fmt: skip

    @g.node
    def price(position: str) -> float:
        ticker, inst = positions[position]
        mkt = MarketInputs(g.get(spot(ticker)), g.get(rate()), 0.01, g.get(vol(ticker)))
        return bs.price(inst, mkt)

    @g.node
    def total() -> float:
        return sum(g.get(price(p)) for p in positions)

    for i, t in enumerate(TICKERS):
        g.set(spot(t), 100.0 + i)
        g.set(vol(t), 0.15 + 0.01 * i)
    g.set(rate(), 0.043)
    return Book(g, spot, price, total, positions)


def test_incremental_against_full_revaluation(
    benchmark: BenchmarkFixture, results: Results
) -> None:
    def full() -> float:
        b = build_book()
        return b.graph.get(b.total())

    _, full_seconds = timed(benchmark, full, rounds=5)

    book = build_book()
    book.graph.get(book.total())
    bumps = count(1)

    def incremental() -> float:
        book.graph.set(book.spot("U3"), 103.0 + 0.01 * next(bumps))
        return book.graph.get(book.total())

    # pytest-benchmark allows one benchmark call per test, so time this one by hand.
    times = []
    for _ in range(21):
        start = time.perf_counter()
        incremental()
        times.append(time.perf_counter() - start)
    incremental_seconds = statistics.median(times[1:])  # first call left out as warm-up

    recomputed = [p for p in book.positions if book.graph.computes(book.price(p)) > 1]
    assert {book.positions[p][0] for p in recomputed} == {"U3"}
    assert len(recomputed) == PER_TICKER
    assert all(book.graph.computes(book.price(p)) == 22 for p in recomputed)  # 1 + 21 bumps
    speedup = full_seconds / incremental_seconds
    results["graph_incremental_vs_full"] = {
        "positions": len(book.positions),
        "positions_recomputed_after_one_bump": len(recomputed),
        "full_revaluation_seconds": round(full_seconds, 5),
        "incremental_seconds": round(incremental_seconds, 5),
        "speedup": round(speedup, 1),
    }
    assert speedup > 3  # 100 of 1,000 prices: a large speedup is expected


def test_scenario_on_one_underlying_reuses_the_rest(
    benchmark: BenchmarkFixture, results: Results
) -> None:
    book = build_book()
    g = book.graph
    base_total = g.get(book.total())

    def shocked() -> tuple[float, int]:
        with g.scenario({book.spot("U7"): lambda s: s * 1.05}) as s:
            value = g.get(book.total())
            recomputed = sum(s.computes(book.price(p)) for p in book.positions)
        return value, recomputed

    (value, recomputed), seconds = timed(benchmark, shocked, rounds=5)
    assert value != base_total
    assert recomputed == PER_TICKER
    assert g.get(book.total()) == base_total  # the base never changed
    results["graph_scenario_one_underlying"] = {
        "positions": len(book.positions),
        "positions_recomputed_in_scenario": recomputed,
        "scenario_seconds": round(seconds, 5),
    }
