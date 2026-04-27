"""Shared pytest fixtures and slow-test gating.

The `--runslow` flag opts in to tests marked `@pytest.mark.slow` (mirror walks,
real icechunk builds). Default `pytest -q` runs the fast suite only.
"""

from __future__ import annotations

from pathlib import Path

import pytest


MIRROR_ROOT = Path("/work/ab0995/a270088/AIMIP/minio_copy/ai-mip")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run tests marked @pytest.mark.slow (mirror walks, real builds)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(scope="session")
def mirror_root() -> Path:
    if not MIRROR_ROOT.exists():
        pytest.skip(f"AIMIP local mirror not found at {MIRROR_ROOT}")
    return MIRROR_ROOT


# Note: the session-scoped `poc_store` fixture (Tasks 5/6/8) will be added in Task 5
# once aimip_catalog.build is implemented. Keep this file focused on what exists today.
