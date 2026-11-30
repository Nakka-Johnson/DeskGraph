"""Enforce the layer rule (decisions D-01, D-05; P-09 confirmed 2026-11-30).

Each package under ``src/deskgraph`` may import only the ``deskgraph`` packages
listed for it in ``ALLOWED``, so the dependency arrows in ARCHITECTURE §2 can't
be broken by accident. The top-level ``deskgraph`` package (version metadata) is
open to all. The AI layer reaches pricing only through the HTTP API.

The checker is tested on snippets first, so a clean scan of the real tree means
something.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import deskgraph

SRC_DIR = Path(deskgraph.__file__).parent

ALLOWED: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "data": frozenset({"data", "core"}),
    "graph": frozenset({"graph", "core"}),
    "risk": frozenset({"risk", "graph", "core", "data"}),
    "api": frozenset({"api", "risk", "graph", "core", "data"}),
    "ai": frozenset({"ai"}),
}


def imported_packages(source: str, module: str) -> list[tuple[int, str]]:
    """``(line, package)`` for every ``deskgraph.<package>`` import in ``source``.

    ``module`` is the dotted name of the file (``deskgraph.api.app``), used to
    resolve relative imports. A bare ``import deskgraph`` yields nothing.
    """
    tree = ast.parse(source)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        names: list[str]
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".")[: -node.level]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module or ""
            # "from deskgraph import core" imports the package named in the alias.
            names = (
                [f"deskgraph.{alias.name}" for alias in node.names]
                if target == "deskgraph"
                else [target]
            )
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[0] == "deskgraph" and len(parts) > 1 and parts[1] in ALLOWED:
                out.append((node.lineno, parts[1]))
    return out


def violations(source: str, module: str) -> list[str]:
    package = module.split(".")[1]
    allowed = ALLOWED[package]
    return [
        f"{module}:{line}: '{package}' may not import 'deskgraph.{imported}'"
        for line, imported in imported_packages(source, module)
        if imported not in allowed
    ]


@pytest.mark.parametrize(
    ("snippet", "module"),
    [
        ("from deskgraph.api.app import create_app", "deskgraph.core.market"),
        ("import deskgraph.ai.rfq", "deskgraph.api.app"),
        ("from deskgraph.core import market", "deskgraph.ai.mcp_server"),
        ("from deskgraph import core", "deskgraph.ai.chat"),
        ("from ...core import market", "deskgraph.ai.rag.search"),
        ("from deskgraph.risk.book import Book", "deskgraph.graph.nodes"),
    ],
)
def test_checker_flags_upward_and_sideways_imports(snippet: str, module: str) -> None:
    assert violations(snippet, module), snippet


@pytest.mark.parametrize(
    ("snippet", "module"),
    [
        ("from deskgraph.core.market import MarketInputs", "deskgraph.api.app"),
        ("from deskgraph import __version__", "deskgraph.api.lineage"),
        ("import deskgraph", "deskgraph.ai.models"),
        ("from deskgraph.ai.models import BedrockModel", "deskgraph.ai.rfq"),
        ("from . import schemas", "deskgraph.api.app"),
        ("from .market import MarketInputs", "deskgraph.core.monte_carlo"),
        ("import numpy as np", "deskgraph.core.monte_carlo"),
    ],
)
def test_checker_allows_downward_imports(snippet: str, module: str) -> None:
    assert violations(snippet, module) == []


def test_every_package_has_a_rule() -> None:
    packages = {p.name for p in SRC_DIR.iterdir() if (p / "__init__.py").exists()}
    assert packages <= ALLOWED.keys(), f"add a rule for {packages - ALLOWED.keys()}"


def test_source_tree_follows_the_layer_rule() -> None:
    found: list[str] = []
    for path in sorted(SRC_DIR.rglob("*.py")):
        relative = path.relative_to(SRC_DIR.parent).with_suffix("")
        parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
        if len(parts) < 2:  # deskgraph/__init__.py itself
            continue
        module = ".".join(parts)
        found += violations(path.read_text("utf-8"), module)
    assert found == [], "\n".join(found)
