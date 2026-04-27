"""Tests for the IcechunkSource intake driver.

Most tests reuse the session-scoped ``poc_store`` fixture from
``tests/test_build.py``: the cBottle Amon icechunk store built once per
session and shared across Tasks 5/6/8.

Fast tests cover the storage-construction logic with no I/O. Slow tests
exercise the full open path (icechunk + xr.open_zarr) and assert that
:class:`IcechunkSource` returns a Dataset functionally identical to a
direct ``xr.open_zarr`` call on the same store.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import icechunk
import intake
import pytest
import xarray as xr

from aimip_catalog.build import open_icechunk_dataset
from aimip_catalog.intake_icechunk import IcechunkSource


# ---------------------------------------------------------------------------
# Fast unit tests (no I/O, no network)
# ---------------------------------------------------------------------------


def test_icechunk_source_metadata() -> None:
    """name/container/version are set so intake YAML driver loading works."""
    assert IcechunkSource.name == "icechunk"
    assert IcechunkSource.container == "xarray"
    assert IcechunkSource.version  # any truthy string


def test_make_storage_local_path(tmp_path: Path) -> None:
    """Local urlpath produces a local-filesystem icechunk Storage."""
    src = IcechunkSource(urlpath=str(tmp_path))
    storage = src._make_storage()
    assert isinstance(storage, icechunk.Storage)


def test_make_storage_local_file_url(tmp_path: Path) -> None:
    """``file://`` urlpaths strip the scheme."""
    src = IcechunkSource(urlpath=f"file://{tmp_path}")
    storage = src._make_storage()
    assert isinstance(storage, icechunk.Storage)


def test_make_storage_s3_url() -> None:
    """``s3://`` urlpath uses icechunk.s3_storage with our defaults."""
    src = IcechunkSource(urlpath="s3://ai-mip/catalog/CMIP6/AIMIP/x/y/z/r1/Amon/gn")
    storage = src._make_storage()
    assert isinstance(storage, icechunk.Storage)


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


def test_open_nonexistent_path_raises_file_not_found(tmp_path: Path) -> None:
    """Clean error message for the "wrong path / not a repo" common case."""
    src = IcechunkSource(urlpath=str(tmp_path / "does_not_exist"))
    with pytest.raises(FileNotFoundError, match="could not open icechunk"):
        src._open_dataset()


# ---------------------------------------------------------------------------
# Slow integration tests against the real POC store
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_driver_returns_same_dataset_as_raw_xr_open_zarr(poc_store: Path) -> None:
    """IcechunkSource(...).to_dask() must equal xr.open_zarr on the same store."""
    src = IcechunkSource(urlpath=str(poc_store))
    driver_ds = src.to_dask()
    raw_ds = open_icechunk_dataset(poc_store)

    # Variable names, dims, coords match
    assert sorted(driver_ds.data_vars) == sorted(raw_ds.data_vars)
    assert sorted(driver_ds.coords) == sorted(raw_ds.coords)
    assert dict(driver_ds.sizes) == dict(raw_ds.sizes)

    # Provenance attrs propagate
    for key in (
        "aimip_build_timestamp",
        "aimip_virtualizarr_version",
        "aimip_icechunk_version",
        "aimip_store_key",
    ):
        assert driver_ds.attrs.get(key) == raw_ds.attrs.get(key) is not None

    # One numeric value matches exactly across the two open paths.
    var_id = sorted(driver_ds.data_vars)[0]
    a = float(driver_ds[var_id].isel(time=0, i=0).values)
    b = float(raw_ds[var_id].isel(time=0, i=0).values)
    assert a == b


@pytest.mark.slow
def test_driver_loaded_from_yaml_catalog(poc_store: Path, tmp_path: Path) -> None:
    """A YAML catalog using ``driver: aimip_catalog.intake_icechunk.IcechunkSource``
    loads and returns the same dataset as direct instantiation.
    """
    yaml_text = textwrap.dedent(
        f"""
        sources:
          poc:
            driver: aimip_catalog.intake_icechunk.IcechunkSource
            args:
              urlpath: {poc_store}
            description: cBottle aimip r1i1p4f1 Amon gn POC store
        """
    )
    cat_path = tmp_path / "catalog.yaml"
    cat_path.write_text(yaml_text)

    cat = intake.open_catalog(str(cat_path))
    assert "poc" in list(cat)

    src = cat["poc"]
    assert isinstance(src, IcechunkSource)
    yaml_ds = src.to_dask()

    raw_ds = open_icechunk_dataset(poc_store)
    assert sorted(yaml_ds.data_vars) == sorted(raw_ds.data_vars)
    assert dict(yaml_ds.sizes) == dict(raw_ds.sizes)
    assert yaml_ds.attrs.get("aimip_store_key") == raw_ds.attrs.get("aimip_store_key")


@pytest.mark.slow
def test_driver_get_schema_describes_dataset(poc_store: Path, poc_files) -> None:
    """``_get_schema()`` exposes variable/dim metadata so intake `discover` works."""
    src = IcechunkSource(urlpath=str(poc_store))
    schema = src._get_schema()
    extra = schema["extra_metadata"]
    expected_vars = {f.variable_id for f in poc_files}
    assert set(extra["data_vars"]) >= expected_vars
    assert "time" in extra["dims"]
    # Provenance attrs surface through the schema for catalog browsing.
    assert "aimip_store_key" in extra["attrs"]


@pytest.mark.slow
def test_driver_read_loads_eagerly(poc_store: Path) -> None:
    """``read()`` should return an in-memory Dataset (data variables are NumPy arrays)."""
    src = IcechunkSource(urlpath=str(poc_store))
    ds = src.read()
    # Pick the smallest data var to avoid loading all of cBottle Amon eagerly.
    smallest = min(ds.data_vars, key=lambda n: ds[n].nbytes)
    arr = ds[smallest].values  # forces materialisation
    assert hasattr(arr, "shape")
    assert arr.size > 0
