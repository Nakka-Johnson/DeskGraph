"""Dependency graph: recorded dependencies, dirty flags, caching, scenarios (SPEC component 4)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from deskgraph.graph import CycleError, Graph, InputFamily, NodeFamily, NodeKey, ScenarioError


@pytest.fixture
def g() -> Graph:
    return Graph()


@dataclass
class Book:
    spot: InputFamily[float]
    vol: InputFamily[float]
    price: NodeFamily[float]
    total: NodeFamily[float]
    positions: dict[str, str]

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter((self.spot, self.vol, self.price, self.total, self.positions))


def book(g: Graph) -> Book:
    """Two underlyings, three positions each, priced from spot and vol, and a book total."""
    spot: InputFamily[float] = g.input("spot")
    vol: InputFamily[float] = g.input("vol")
    positions = {f"{t}-{i}": t for t in ("SPY", "QQQ") for i in range(3)}

    @g.node
    def price(position: str) -> float:
        ticker = positions[position]
        return g.get(spot(ticker)) * g.get(vol(ticker)) * (1 + int(position[-1]))

    @g.node
    def total() -> float:
        return sum(g.get(price(p)) for p in positions)

    g.set(spot("SPY"), 680.0)
    g.set(spot("QQQ"), 610.0)
    g.set(vol("SPY"), 0.18)
    g.set(vol("QQQ"), 0.22)
    return Book(spot, vol, price, total, positions)


# --- recorded dependencies, caching, dirty flags -------------------------------------------


def test_get_computes_once_then_serves_the_cache(g: Graph) -> None:
    _, _, price, total, positions = book(g)
    first = g.get(total())
    assert g.get(total()) == first
    assert g.computes(total()) == 1
    assert all(g.computes(price(p)) == 1 for p in positions)


def test_bumping_one_underlying_recomputes_only_its_positions(g: Graph) -> None:
    """SPEC 'done when': bumping one underlying recomputes only its positions."""
    spot, _, price, total, positions = book(g)
    g.get(total())
    g.set(spot("SPY"), 700.0)
    after = g.get(total())
    for p, ticker in positions.items():
        assert g.computes(price(p)) == (2 if ticker == "SPY" else 1), p
    assert g.computes(total()) == 2
    expected = sum(
        (700.0 if t == "SPY" else 610.0) * (0.18 if t == "SPY" else 0.22) * (1 + int(p[-1]))
        for p, t in positions.items()
    )
    assert after == pytest.approx(expected)


def test_setting_an_input_to_its_current_value_invalidates_nothing(g: Graph) -> None:
    spot, _, _, total, _ = book(g)
    g.get(total())
    g.set(spot("SPY"), 680.0)
    g.get(total())
    assert g.computes(total()) == 1


def test_edges_follow_what_was_actually_read(g: Graph) -> None:
    """A branch not taken creates no edge, so changing its input invalidates nothing."""
    flag: InputFamily[bool] = g.input("flag")
    a: InputFamily[float] = g.input("a")
    b: InputFamily[float] = g.input("b")

    @g.node
    def pick() -> float:
        return g.get(a()) if g.get(flag()) else g.get(b())

    g.set(flag(), True)
    g.set(a(), 1.0)
    g.set(b(), 2.0)
    assert g.get(pick()) == 1.0
    g.set(b(), 3.0)  # pick never read b
    assert g.get(pick()) == 1.0
    assert g.computes(pick()) == 1
    g.set(flag(), False)  # now it reads b
    assert g.get(pick()) == 3.0
    g.set(a(), 9.0)  # and no longer a
    g.get(pick())
    assert g.computes(pick()) == 2


def test_nodes_are_keyed_by_family_and_arguments(g: Graph) -> None:
    spot = g.input("spot")
    assert spot("SPY") == NodeKey("spot", ("SPY",))
    assert spot("SPY") != spot("QQQ")
    assert hash(spot("SPY")) == hash(NodeKey("spot", ("SPY",)))


def test_missing_inputs_and_cycles_are_reported(g: Graph) -> None:
    spot = g.input("spot")
    with pytest.raises(KeyError, match=r"spot\('SPY',\)"):
        g.get(spot("SPY"))

    @g.node
    def a() -> float:
        return g.get(b()) + 1

    @g.node
    def b() -> float:
        return g.get(a()) + 1

    with pytest.raises(CycleError, match="a"):
        g.get(a())


def test_only_inputs_can_be_set(g: Graph) -> None:
    @g.node
    def derived() -> float:
        return 1.0

    with pytest.raises(TypeError, match="derived"):
        g.set(derived(), 2.0)


def test_a_failed_compute_caches_nothing(g: Graph) -> None:
    x: InputFamily[float] = g.input("x")

    @g.node
    def inverse() -> float:
        return 1 / g.get(x())

    g.set(x(), 0.0)
    with pytest.raises(ZeroDivisionError):
        g.get(inverse())
    g.set(x(), 4.0)
    assert g.get(inverse()) == 0.25


# --- scenarios ------------------------------------------------------------------------------


def test_scenarios_override_inputs_and_never_change_the_base(g: Graph) -> None:
    """SPEC 'done when': scenarios never change base values."""
    spot, _, _, total, _ = book(g)
    base_total = g.get(total())
    with g.scenario({spot("SPY"): lambda s: s * 1.05}):
        assert g.get(spot("SPY")) == pytest.approx(714.0)
        shocked = g.get(total())
    assert shocked > base_total
    assert g.get(spot("SPY")) == 680.0
    assert g.get(total()) == base_total
    assert g.computes(total()) == 1  # the base was never invalidated


def test_unaffected_nodes_reuse_base_values_in_a_scenario(g: Graph) -> None:
    spot, _, price, total, positions = book(g)
    g.get(total())
    with g.scenario({spot("SPY"): 700.0}) as s:
        g.get(total())
        g.get(total())  # cached within the scenario
        for p, ticker in positions.items():
            assert s.computes(price(p)) == (1 if ticker == "SPY" else 0), p
        assert s.computes(total()) == 1
    assert all(g.computes(price(p)) == 1 for p in positions)


def test_scenarios_nest_and_compose(g: Graph) -> None:
    spot, vol, _, _, _ = book(g)
    with g.scenario({spot("SPY"): lambda s: s * 1.05}):
        with g.scenario({spot("SPY"): lambda s: s * 1.10, vol("SPY"): lambda v: v - 0.05}):
            assert g.get(spot("SPY")) == pytest.approx(680.0 * 1.05 * 1.10)
            assert g.get(vol("SPY")) == pytest.approx(0.13)
        assert g.get(spot("SPY")) == pytest.approx(714.0)
        assert g.get(vol("SPY")) == pytest.approx(0.18)


def test_a_base_change_during_a_scenario_reaches_the_scenario(g: Graph) -> None:
    spot, vol, _, total, _ = book(g)
    with g.scenario({spot("SPY"): lambda s: s * 1.05}):
        before = g.get(total())
        g.base.set(vol("QQQ"), 0.30)
        assert g.get(total()) > before


def test_inputs_cannot_be_set_inside_a_scenario(g: Graph) -> None:
    spot, *_ = book(g)
    with g.scenario({}), pytest.raises(ScenarioError, match=r"g\.base\.set"):
        g.set(spot("SPY"), 1.0)


def test_only_inputs_can_be_overridden(g: Graph) -> None:
    _, _, _, total, _ = book(g)
    with pytest.raises(ScenarioError, match="total"), g.scenario({total(): 1.0}):
        pass


# --- incremental equals from scratch ----------------------------------------------------------


def fresh_total(spots: dict[str, float], vols: dict[str, float]) -> float:
    g = Graph()
    spot, vol, _, total, _ = book(g)
    for t, v in spots.items():
        g.set(spot(t), v)
    for t, v in vols.items():
        g.set(vol(t), v)
    out: float = g.get(total())
    return out


@given(
    st.lists(
        st.tuples(
            st.sampled_from(["spot", "vol", "get"]),
            st.sampled_from(["SPY", "QQQ"]),
            st.floats(0.05, 1000.0),
        ),
        max_size=25,
    )
)
def test_incremental_values_always_equal_a_full_recompute(
    ops: list[tuple[str, str, float]],
) -> None:
    g = Graph()
    spot, vol, _, total, _ = book(g)
    spots, vols = {"SPY": 680.0, "QQQ": 610.0}, {"SPY": 0.18, "QQQ": 0.22}
    for op, ticker, value in ops:
        if op == "spot":
            g.set(spot(ticker), value)
            spots[ticker] = value
        elif op == "vol":
            g.set(vol(ticker), value)
            vols[ticker] = value
        else:
            assert g.get(total()) == fresh_total(spots, vols)
    assert g.get(total()) == fresh_total(spots, vols)
