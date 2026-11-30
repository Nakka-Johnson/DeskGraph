"""Engine info for lineage: version from package metadata, git SHA from the build or git."""

from __future__ import annotations

import re

import deskgraph
from deskgraph.api.lineage import engine_info


def test_git_sha_from_the_build_environment_wins() -> None:
    info = engine_info({"GIT_SHA": "feedbeef"})
    assert info.git_sha == "feedbeef"
    assert info.engine_version == deskgraph.__version__


def test_git_sha_falls_back_to_the_checkout() -> None:
    # Tests run from a git checkout, so HEAD is a 40-character SHA.
    assert re.fullmatch(r"[0-9a-f]{40}", engine_info({}).git_sha)
