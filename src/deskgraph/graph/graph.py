"""A small dependency graph with recorded dependencies, dirty flags and scenarios (SPEC 4).

Nodes are keyed functions, SecDB-style (D-69):

    g = Graph()
    spot = g.input("spot")                  # inputs: spot("SPY") is one node

    @g.node
    def forward(ticker: str) -> float:      # derived: forward("SPY") is one node
        return g.get(spot(ticker)) * g.get(growth(ticker))

    g.set(spot("SPY"), 680.0)
    g.get(forward("SPY"))

- A node's key is its family name and arguments; that pair is also its cache key, so
  arguments must be hashable.
- Edges come from what a compute actually reads: every ``g.get`` during a compute is
  recorded, so a branch not taken creates no edge.
- ``set`` stores an input and marks everything downstream dirty (removes it from the
  cache); ``get`` recomputes only what is dirty, caches it and returns it. Setting an
  input to its current value changes nothing.

Scenarios (D-70, D-71) are child layers:

    with g.scenario({spot("SPY"): lambda s: s * 1.05, vol("SPY"): 0.13}):
        g.get(total())                      # shocked; the base is untouched

An override is a value or a function of the parent layer's value. A node that doesn't
depend on any input overridden in a scenario is read from the parent layer, never
recomputed; a node that does is computed once in the scenario and cached there.
Scenarios nest: a scenario's parent is whatever layer was active when it opened. If
the base changes while a scenario is open, the scenario's cache is discarded.

Single-threaded by design in M3 (SPEC 4); thread safety is a later decision.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

type Keys = set[NodeKey[Any]]
"""A set of node keys (an alias: ``_Base.set`` shadows ``set`` in its class body)."""


class CycleError(RuntimeError):
    """A node read itself, directly or through other nodes."""


class ScenarioError(RuntimeError):
    """A scenario was used in a way that could change the base or override a derived node."""


@dataclass(frozen=True, slots=True)
class NodeKey[T]:
    """One node: its family and arguments. Also its cache key."""

    family: str
    args: tuple[Hashable, ...]

    def __repr__(self) -> str:
        return f"{self.family}{self.args!r}"


@dataclass(frozen=True, slots=True)
class InputFamily[T]:
    """Inputs of one kind, one node per argument tuple: ``spot("SPY")``."""

    name: str

    def __call__(self, *args: Hashable) -> NodeKey[T]:
        return NodeKey(self.name, args)


@dataclass(frozen=True, slots=True)
class NodeFamily[T]:
    """Derived nodes computed by one function, one node per argument tuple."""

    name: str
    fn: Callable[..., T]

    def __call__(self, *args: Hashable) -> NodeKey[T]:
        return NodeKey(self.name, args)


@dataclass
class _Frame:
    layer: _Layer
    key: NodeKey[Any]
    reads: Keys = field(default_factory=set)


class _Layer:
    """Shared get/compute logic of the base and of scenarios."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.cache: dict[NodeKey[Any], Any] = {}
        self.deps: dict[NodeKey[Any], Keys] = {}
        self.counts: Counter[NodeKey[Any]] = Counter()

    def computes(self, key: NodeKey[Any]) -> int:
        """How many times this layer has computed ``key`` (for recompute-count tests)."""
        return self.counts[key]

    def input_value(self, key: NodeKey[Any]) -> Any:
        raise NotImplementedError

    def deps_of(self, key: NodeKey[Any]) -> Keys:
        raise NotImplementedError

    def _resolve(self, key: NodeKey[Any]) -> Any:
        """The value of a derived node in this layer (cache, delegate or compute)."""
        raise NotImplementedError

    def get(self, key: NodeKey[Any]) -> Any:
        g = self.graph
        if g._frames:
            g._frames[-1].reads.add(key)  # an edge from the node being computed
        if key.family in g._inputs:
            return self.input_value(key)
        if key.family not in g._nodes:
            raise KeyError(f"unknown node family {key.family!r}")
        return self._resolve(key)

    def _compute(self, key: NodeKey[Any]) -> Any:
        g = self.graph
        if any(f.key == key and f.layer is self for f in g._frames):
            chain = " -> ".join(repr(f.key) for f in g._frames) + f" -> {key!r}"
            raise CycleError(f"cycle: {chain}")
        frame = _Frame(self, key)
        g._frames.append(frame)
        previous, g._active = g._active, self
        try:
            value = g._nodes[key.family].fn(*key.args)
        finally:
            g._active = previous
            g._frames.pop()
        self.counts[key] += 1
        self.cache[key] = value
        self._record(key, frame.reads)
        return value

    def _record(self, key: NodeKey[Any], reads: Keys) -> None:
        self.deps[key] = reads


class _Base(_Layer):
    """The base layer: input values, the main cache and reverse edges for invalidation."""

    def __init__(self, graph: Graph) -> None:
        super().__init__(graph)
        self.inputs: dict[NodeKey[Any], Any] = {}
        self.dependents: dict[NodeKey[Any], Keys] = {}
        self.version = 0

    def set(self, key: NodeKey[Any], value: Any) -> None:
        """Store an input and mark everything downstream of it dirty."""
        if key.family not in self.graph._inputs:
            raise TypeError(f"{key!r} is a derived node; only inputs can be set")
        if key in self.inputs and _same(self.inputs[key], value):
            return
        self.inputs[key] = value
        self.version += 1
        self._invalidate(key)

    def _invalidate(self, key: NodeKey[Any]) -> None:
        stack = list(self.dependents.get(key, ()))
        while stack:
            node = stack.pop()
            if self.cache.pop(node, _MISSING) is not _MISSING:
                stack.extend(self.dependents.get(node, ()))

    def input_value(self, key: NodeKey[Any]) -> Any:
        try:
            return self.inputs[key]
        except KeyError:
            raise KeyError(f"no value set for input {key!r}") from None

    def deps_of(self, key: NodeKey[Any]) -> Keys:
        return self.deps.get(key, set())

    def _resolve(self, key: NodeKey[Any]) -> Any:
        if key in self.cache:
            return self.cache[key]
        return self._compute(key)

    def _record(self, key: NodeKey[Any], reads: Keys) -> None:
        for old in self.deps.get(key, ()):
            self.dependents.get(old, set()).discard(key)
        super()._record(key, reads)
        for dep in reads:
            self.dependents.setdefault(dep, set()).add(key)


class Scenario(_Layer):
    """A child layer with input overrides; see the module docstring."""

    def __init__(self, graph: Graph, parent: _Layer, overrides: dict[NodeKey[Any], Any]) -> None:
        super().__init__(graph)
        self.parent = parent
        self.overrides = overrides
        self._seen_version = graph.base.version
        self._resolved: dict[NodeKey[Any], Any] = {}
        self._affected: dict[NodeKey[Any], bool] = {}

    def _refresh(self) -> None:
        if self.graph.base.version != self._seen_version:
            self.cache.clear()
            self.deps.clear()
            self._resolved.clear()
            self._affected.clear()
            self._seen_version = self.graph.base.version

    def input_value(self, key: NodeKey[Any]) -> Any:
        self._refresh()
        if key not in self.overrides:
            return self.parent.input_value(key)
        if key not in self._resolved:
            override = self.overrides[key]
            self._resolved[key] = (
                override(self.parent.input_value(key)) if callable(override) else override
            )
        return self._resolved[key]

    def deps_of(self, key: NodeKey[Any]) -> Keys:
        return self.deps[key] if key in self.deps else self.parent.deps_of(key)

    def affected(self, key: NodeKey[Any]) -> bool:
        """True if ``key`` depends, transitively, on an input this scenario overrides."""
        self._refresh()
        if key.family in self.graph._inputs:
            return key in self.overrides
        if key not in self._affected:
            self._evaluate_in_parent(key)  # learn its dependencies
            self._affected[key] = any(self.affected(d) for d in self.parent.deps_of(key))
        return self._affected[key]

    def _evaluate_in_parent(self, key: NodeKey[Any]) -> None:
        g = self.graph
        frames, g._frames = g._frames, []  # a parent evaluation is not a read by our node
        try:
            self.parent.get(key)
        finally:
            g._frames = frames

    def _resolve(self, key: NodeKey[Any]) -> Any:
        self._refresh()
        if key in self.cache:
            return self.cache[key]
        if not self.affected(key):
            return self.parent.get(key)
        return self._compute(key)


_MISSING = object()


def _same(a: Any, b: Any) -> bool:
    try:
        return type(a) is type(b) and bool(a == b)
    except (TypeError, ValueError):  # e.g. arrays, whose == is elementwise
        return False


class Graph:
    """Inputs, derived nodes, the base layer and the active scenario stack."""

    def __init__(self) -> None:
        self._inputs: dict[str, InputFamily[Any]] = {}
        self._nodes: dict[str, NodeFamily[Any]] = {}
        self._frames: list[_Frame] = []
        self.base = _Base(self)
        self._active: _Layer = self.base

    def input(self, name: str) -> InputFamily[Any]:
        """Declare an input family; ``family(*args)`` is one input node."""
        self._check_name(name)
        family: InputFamily[Any] = InputFamily(name)
        self._inputs[name] = family
        return family

    def node[T](self, fn: Callable[..., T]) -> NodeFamily[T]:
        """Decorator: a derived node family computed by ``fn``; its name is ``fn.__name__``."""
        self._check_name(fn.__name__)
        family = NodeFamily(fn.__name__, fn)
        self._nodes[fn.__name__] = family
        return family

    def get[T](self, key: NodeKey[T]) -> T:
        """The node's value in the active layer, recomputed only if dirty."""
        value: T = self._active.get(key)
        return value

    def set(self, key: NodeKey[Any], value: Any) -> None:
        """Set an input in the base layer. Inside a scenario, use ``g.base.set`` explicitly."""
        if self._active is not self.base:
            raise ScenarioError(
                "inputs can't be set inside a scenario; override them in the scenario, "
                "or change the base deliberately with g.base.set"
            )
        self.base.set(key, value)

    def computes(self, key: NodeKey[Any]) -> int:
        """How many times the base layer has computed ``key``."""
        return self.base.computes(key)

    @contextmanager
    def scenario(self, overrides: dict[NodeKey[Any], Any]) -> Iterator[Scenario]:
        """A child of the active layer with ``overrides``: values or functions of the parent."""
        for key in overrides:
            if key.family not in self._inputs:
                raise ScenarioError(f"only inputs can be overridden, not {key!r}")
        layer = Scenario(self, self._active, dict(overrides))
        previous, self._active = self._active, layer
        try:
            yield layer
        finally:
            self._active = previous

    def _check_name(self, name: str) -> None:
        if name in self._inputs or name in self._nodes:
            raise ValueError(f"a node family called {name!r} already exists")
