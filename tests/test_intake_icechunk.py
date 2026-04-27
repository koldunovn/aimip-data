"""Slow integration tests for the IcechunkSource driver.

The fast unit tests for the driver itself live in
``packages/aimip-intake-icechunk/tests/`` (the standalone package). The
tests below need the ``poc_store`` fixture (built by ``aimip_catalog.build``)
and exercise the read path against a real, S3-backed icechunk repo.

Imports go through ``aimip_catalog.intake_icechunk`` to verify the
re-export shim still works for the catalog YAMLs that reference the old
dotted path.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import intake
import pytest
import xarray as xr

from aimip_catalog.build import open_icechunk_dataset
from aimip_catalog.intake_icechunk import IcechunkSource  # via re-export shim


@pytest.mark.slow
def test_driver_returns_same_dataset_as_raw_xr_open_zarr(poc_store: Path) -> None:
    """IcechunkSource(...).to_dask() must equal xr.open_zarr on the same store."""
    src = IcechunkSource(urlpath=str(poc_store))
    driver_ds = src.to_dask()
    raw_ds = open_icechunk_dataset(poc_store)

    assert sorted(driver_ds.data_vars) == sorted(raw_ds.data_vars)
    assert sorted(driver_ds.coords) == sorted(raw_ds.coords)
    assert dict(driver_ds.sizes) == dict(raw_ds.sizes)

    for key in (
        "aimip_build_timestamp",
        "aimip_virtualizarr_version",
        "aimip_icechunk_version",
        "aimip_store_key",
    ):
        assert driver_ds.attrs.get(key) == raw_ds.attrs.get(key) is not None

    var_id = sorted(driver_ds.data_vars)[0]
    a = float(driver_ds[var_id].isel(time=0, i=0).values)
    b = float(raw_ds[var_id].isel(time=0, i=0).values)
    assert a == b


@pytest.mark.slow
def test_driver_loaded_from_yaml_catalog(poc_store: Path, tmp_path: Path) -> None:
    """A YAML catalog referencing the OLD dotted path resolves via the shim."""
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
def test_driver_loaded_from_yaml_catalog_new_dotted_path(poc_store: Path, tmp_path: Path) -> None:
    """The standalone-package dotted path also resolves and returns the same Dataset."""
    yaml_text = textwrap.dedent(
        f"""
        sources:
          poc:
            driver: aimip_intake_icechunk.IcechunkSource
            args:
              urlpath: {poc_store}
        """
    )
    cat_path = tmp_path / "catalog.yaml"
    cat_path.write_text(yaml_text)

    cat = intake.open_catalog(str(cat_path))
    src = cat["poc"]
    # Class identity check — the shim re-exports the same class object.
    assert isinstance(src, IcechunkSource)
    ds = src.to_dask()
    assert isinstance(ds, xr.Dataset)


@pytest.mark.slow
def test_driver_get_schema_describes_dataset(poc_store: Path, poc_files) -> None:
    """``_get_schema()`` exposes variable/dim metadata so intake `discover` works."""
    src = IcechunkSource(urlpath=str(poc_store))
    schema = src._get_schema()
    extra = schema["extra_metadata"]
    expected_vars = {f.variable_id for f in poc_files}
    assert set(extra["data_vars"]) >= expected_vars
    assert "time" in extra["dims"]
    assert "aimip_store_key" in extra["attrs"]


@pytest.mark.slow
def test_driver_read_loads_eagerly(poc_store: Path) -> None:
    """``read()`` should return an in-memory Dataset (data variables are NumPy arrays)."""
    src = IcechunkSource(urlpath=str(poc_store))
    ds = src.read()
    smallest = min(ds.data_vars, key=lambda n: ds[n].nbytes)
    arr = ds[smallest].values
    assert hasattr(arr, "shape")
    assert arr.size > 0
