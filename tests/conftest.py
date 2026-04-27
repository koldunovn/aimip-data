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


# ---------------------------------------------------------------------------
# Shared session-scoped POC store fixture used by Tasks 5 (build), 6
# (IcechunkSource driver), and 8 (end-to-end). Built once per pytest session
# from real cBottle data, then reused so we're asserting against a single
# baseline across modules.
# ---------------------------------------------------------------------------

# Canonical POC group: small, single-file Amon variables on the unstructured
# `i` grid — enough variety to catch bugs without burning S3 read time.
POC_INSTITUTION = "NVIDIA"
POC_SOURCE = "cBottle-1-3"
POC_EXPERIMENT = "aimip"
POC_VARIANT = "r1i1p4f1"
POC_TABLE = "Amon"
POC_GRID = "gn"


@pytest.fixture(scope="session")
def poc_files(mirror_root: Path):
    """Source Facets making up the POC group."""
    from aimip_catalog.facets import parse_aimip_path
    from aimip_catalog.scan import StoreKey, group_by_store, scan_mirror

    facets = scan_mirror(mirror_root, parser=parse_aimip_path)
    groups = group_by_store(facets)
    key = StoreKey(
        POC_INSTITUTION, POC_SOURCE, POC_EXPERIMENT, POC_VARIANT, POC_TABLE, POC_GRID
    )
    files = groups.get(key)
    if not files:
        pytest.skip(f"POC group not present in mirror: {key}")
    return files


@pytest.fixture(scope="session")
def poc_built(tmp_path_factory: pytest.TempPathFactory, poc_files) -> dict:
    """Build both formats (icechunk + kerchunk parquet) for the POC group once per session.

    Returns ``build_one_store``'s output — ``{"icechunk": Path, "parquet": Path}``.
    Slow.
    """
    from aimip_catalog.build import build_one_store
    from aimip_catalog.scan import StoreKey

    key = StoreKey(
        POC_INSTITUTION, POC_SOURCE, POC_EXPERIMENT, POC_VARIANT, POC_TABLE, POC_GRID
    )
    dest_root = tmp_path_factory.mktemp("aimip_poc_root")
    return build_one_store(key, poc_files, dest_root)


@pytest.fixture(scope="session")
def poc_store(poc_built):
    """Path to the icechunk repo for the POC group (backward-compat fixture)."""
    return poc_built["icechunk"]


@pytest.fixture(scope="session")
def poc_json(poc_built):
    """Path to the kerchunk JSON sidecar for the POC group."""
    return poc_built["json"]
