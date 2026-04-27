"""Fast unit tests for aimip_intake_icechunk.IcechunkSource.

These tests are self-contained — they don't import aimip_catalog. The slow
integration tests (build + open via the catalog YAML tree) live in the
parent repo's tests/ directory because they depend on aimip_catalog.build
to construct the POC store fixture.
"""

from __future__ import annotations

from pathlib import Path

import icechunk
import pytest

from aimip_intake_icechunk import IcechunkSource


def test_icechunk_source_metadata() -> None:
    """name/container/version are set so intake YAML driver loading works."""
    assert IcechunkSource.name == "icechunk"
    assert IcechunkSource.container == "xarray"
    assert IcechunkSource.version  # truthy version string


def test_make_storage_local_path(tmp_path: Path) -> None:
    src = IcechunkSource(urlpath=str(tmp_path))
    assert isinstance(src._make_storage(), icechunk.Storage)


def test_make_storage_local_file_url(tmp_path: Path) -> None:
    src = IcechunkSource(urlpath=f"file://{tmp_path}")
    assert isinstance(src._make_storage(), icechunk.Storage)


def test_make_storage_s3_url() -> None:
    src = IcechunkSource(urlpath="s3://example-bucket/some/prefix")
    assert isinstance(src._make_storage(), icechunk.Storage)


def test_default_virtual_chunk_auth_is_anonymous_aimip() -> None:
    """Out of the box, the driver authorises anonymous reads of s3://ai-mip/."""
    src = IcechunkSource(urlpath="/tmp/whatever")
    assert src.virtual_chunk_auth == {"s3://ai-mip/": None}


def test_user_can_override_virtual_chunk_auth() -> None:
    src = IcechunkSource(
        urlpath="/tmp/whatever",
        virtual_chunk_auth={"s3://other-bucket/": None},
    )
    assert src.virtual_chunk_auth == {"s3://other-bucket/": None}


def test_user_can_override_s3_options() -> None:
    src = IcechunkSource(
        urlpath="s3://my-bucket/repo",
        s3_options={
            "endpoint_url": "https://s3.amazonaws.com",
            "anonymous": False,
            "force_path_style": False,
        },
    )
    assert src.s3_options["endpoint_url"] == "https://s3.amazonaws.com"
    assert src.s3_options["anonymous"] is False


def test_open_nonexistent_path_raises_file_not_found(tmp_path: Path) -> None:
    """Clean error message for the "wrong path / not a repo" common case."""
    src = IcechunkSource(urlpath=str(tmp_path / "does_not_exist"))
    with pytest.raises(FileNotFoundError, match="could not open icechunk"):
        src._open_dataset()
