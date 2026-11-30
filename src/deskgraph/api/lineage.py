"""Lineage: what every API response carries so its numbers can be reproduced.

Reproduction rule (ARCHITECTURE §7): check out ``git_sha``, load the inputs that
``snapshot_id`` names, re-run ``method`` with ``seed`` and ``n_paths``, and the
number is identical. It holds because core is pure, randomness is seeded and
passed in, and ``snapshot_id`` is a content hash of the market inputs.

``engine_version`` is the package version; ``git_sha`` comes from ``GIT_SHA``
(set when a container is built) or from the git checkout in development.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

import deskgraph

PricingMethod = Literal["black_scholes", "monte_carlo"]

Clock = Callable[[], datetime]
"""Returns the current time, timezone-aware. Injected so tests control time."""


def utc_now() -> datetime:
    return datetime.now(UTC)


class Lineage(BaseModel):
    """Everything needed to reproduce one result.

    ``seed`` and ``n_paths`` are None for closed-form prices, which use no
    randomness. ``request_id`` ties the result to the audit log.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    engine_version: str
    git_sha: str
    method: PricingMethod
    seed: int | None
    n_paths: int | None
    created_at: datetime
    request_id: str


@dataclass(frozen=True, slots=True)
class EngineInfo:
    """Code identity stamped on every result."""

    engine_version: str
    git_sha: str


def engine_info(env: Mapping[str, str] | None = None) -> EngineInfo:
    """Engine version from package metadata; git SHA from ``GIT_SHA``, else git, else "unknown"."""
    values = os.environ if env is None else env
    sha = values.get("GIT_SHA") or _git_head() or "unknown"
    return EngineInfo(engine_version=deskgraph.__version__, git_sha=sha)


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None
