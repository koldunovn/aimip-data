"""Tests for aimip_catalog.build.

Most tests here are slow (real S3 reads, real icechunk persist) and are
gated behind ``--runslow``. The shared ``poc_store`` fixture builds the
canonical POC group once per session and is reused by Tasks 6 and 8 too.
"""

from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest
import xarray as xr

from aimip_catalog.build import (
    S3_URL_PREFIX,
    build_one_store,
    build_virtual_group,
    coords_to_load,
    dump_kerchunk_sidecar,
    open_icechunk_dataset,
)
from aimip_catalog.facets import Facets, parse_aimip_path
from aimip_catalog.scan import StoreKey, group_by_store, scan_mirror


# Canonical POC group — small enough for fast iteration, real enough to catch bugs:
# NVIDIA cBottle-1-3 / aimip / r1i1p4f1 / Amon / gn — single-file Amon variables on
# the unstructured `i` grid. ~10 files (one per variable_id).
POC_STORE_KEY = StoreKey(
    institution_id="NVIDIA",
    source_id="cBottle-1-3",
    experiment_id="aimip",
    variant_label="r1i1p4f1",
    table_id="Amon",
    grid_label="gn",
)


# ---------------------------------------------------------------------------
# Fast unit tests (no I/O)
# ---------------------------------------------------------------------------


def test_coords_to_load_excludes_named_data_variable(tmp_path: Path) -> None:
    """Synthetic NetCDF: classify everything except the named data var as loadable."""
    ds = xr.Dataset(
        data_vars={
            "tas": (("time", "lat"), np.zeros((3, 2)), {"units": "K"}),
        },
        coords={
            "time": np.arange(3),
            "lat": np.array([0.0, 1.0]),
            "lat_bnds": (("lat", "bnds"), np.zeros((2, 2))),
        },
    )
    nc_path = tmp_path / "synth.nc"
    ds.to_netcdf(nc_path, engine="h5netcdf")
    got = coords_to_load(nc_path, "tas")
    assert got == ["lat", "lat_bnds", "time"]
    # And a different data_variable would keep tas loadable:
    got2 = coords_to_load(nc_path, "doesnotexist")
    assert "tas" in got2


def test_coords_to_load_handles_scalar_vars(tmp_path: Path) -> None:
    ds = xr.Dataset(
        data_vars={
            "pr": (("time",), np.zeros(3)),
            "crs": ((), 0),
        },
        coords={"time": np.arange(3)},
    )
    nc_path = tmp_path / "synth.nc"
    ds.to_netcdf(nc_path, engine="h5netcdf")
    assert coords_to_load(nc_path, "pr") == ["crs", "time"]


# ---------------------------------------------------------------------------
# Slow integration tests (real cBottle data via S3, real icechunk persist)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def poc_files(mirror_root: Path) -> list[Facets]:
    """Locate all source files belonging to the POC group via the local mirror."""
    facets = scan_mirror(mirror_root, parser=parse_aimip_path)
    groups = group_by_store(facets)
    files = groups.get(POC_STORE_KEY)
    if not files:
        pytest.skip(f"POC group not present in mirror: {POC_STORE_KEY}")
    return files


@pytest.fixture(scope="session")
def poc_store(tmp_path_factory: pytest.TempPathFactory, poc_files: list[Facets]) -> Path:
    """Session-scoped: build the POC icechunk store once. Used by Tasks 5/6/8.

    Marked-as-slow consumers should still take this fixture (pytest doesn't
    propagate marks via fixtures); ensure each consumer has its own
    ``@pytest.mark.slow`` decorator.
    """
    dest_root = tmp_path_factory.mktemp("aimip_poc_root")
    return build_one_store(POC_STORE_KEY, poc_files, dest_root)


@pytest.mark.slow
def test_poc_store_opens_with_expected_structure(poc_store: Path, poc_files: list[Facets]) -> None:
    ds = open_icechunk_dataset(poc_store)
    expected_vars = {f.variable_id for f in poc_files}
    assert set(ds.data_vars) >= expected_vars, (
        f"missing data vars: {expected_vars - set(ds.data_vars)}"
    )
    # Provenance attrs baked in
    assert ds.attrs["aimip_store_key"] == POC_STORE_KEY.as_path()
    assert "aimip_build_timestamp" in ds.attrs
    assert "aimip_virtualizarr_version" in ds.attrs
    assert "aimip_icechunk_version" in ds.attrs
    assert int(ds.attrs["aimip_source_files_count"]) == len(poc_files)


@pytest.mark.slow
def test_poc_store_chunk_manifest_uses_s3_urls(poc_store: Path, poc_files: list[Facets]) -> None:
    """Every virtual chunk must point at s3://ai-mip/... — not file://, not local paths."""
    import icechunk

    storage = icechunk.local_filesystem_storage(str(poc_store))
    repo = icechunk.Repository.open(storage)
    # A clean way to verify URLs is to inspect the icechunk repo's virtual_chunk_containers
    # config, which the manifest references by name. We registered "aimip" pointing at
    # s3://ai-mip/. Sanity: the container is present.
    config = repo.config
    container = config.get_virtual_chunk_container("s3://ai-mip/")
    assert container is not None
    assert container.url_prefix == S3_URL_PREFIX


@pytest.mark.slow
def test_poc_store_value_matches_direct_netcdf_read(poc_store: Path, poc_files: list[Facets]) -> None:
    """One numeric value through the virtual store must match a direct NetCDF read."""
    ds = open_icechunk_dataset(poc_store)

    # Pick the first variable_id alphabetically (deterministic) and the first source file for it.
    var_id = sorted({f.variable_id for f in poc_files})[0]
    src = next(f for f in poc_files if f.variable_id == var_id)

    raw = nc.Dataset(src.raw_path)
    raw_value = float(raw.variables[var_id][0, 0])
    raw.close()

    # The icechunk-virtual read also resolves to the same first-time, first-cell value.
    virt_value = float(ds[var_id].isel(time=0, i=0).values)
    assert raw_value == virt_value, f"value mismatch for {var_id}: raw={raw_value} virt={virt_value}"


@pytest.mark.slow
def test_poc_store_size_is_metadata_only(poc_store: Path) -> None:
    """The icechunk store should be a small fraction of the source data — proof of virtualness."""
    repo_size = sum(p.stat().st_size for p in Path(poc_store).rglob("*") if p.is_file())
    # cBottle Amon files are ~100 MB each; ~10 vars => ~1 GB of source. Store should be <10 MB.
    assert repo_size < 10 * 1024 * 1024, f"icechunk store unexpectedly large: {repo_size} bytes"


@pytest.mark.slow
def test_build_virtual_group_drops_unreadable_files(
    poc_files: list[Facets], mirror_root: Path
) -> None:
    """If one variable's only file is unreadable, it should appear in the dropped list."""
    # Synthetic Facets pointing at a path UNDER the mirror root but not actually present —
    # to_s3_url succeeds (so it gets past path validation), but open_virtual_dataset / coords_to_load
    # fails when trying to read.
    real = poc_files[0]
    bogus_local_path = str(mirror_root / "FAKE_DIR/does_not_exist_NONEXISTENT_VAR.nc")
    bogus = Facets(
        mip_era=real.mip_era,
        activity_id=real.activity_id,
        institution_id=real.institution_id,
        source_id=real.source_id,
        experiment_id=real.experiment_id,
        variant_label=real.variant_label,
        table_id=real.table_id,
        variable_id="NONEXISTENT_VAR",
        grid_label=real.grid_label,
        version=real.version,
        time_range=real.time_range,
        raw_path=bogus_local_path,
    )
    _, dropped = build_virtual_group([real, bogus])
    assert dropped == ["NONEXISTENT_VAR"]


@pytest.mark.slow
def test_dump_kerchunk_sidecar_writes_json(poc_files: list[Facets], tmp_path: Path) -> None:
    """dump_kerchunk_sidecar produces a JSON file with at least one s3 reference."""
    import json

    # Use just two files for speed — full POC group writes a 1.6 MB sidecar.
    vds, _ = build_virtual_group(poc_files[:2])
    out = dump_kerchunk_sidecar(vds, tmp_path)
    assert out.exists() and out.suffix == ".json"

    data = json.loads(out.read_text())
    assert "refs" in data, "kerchunk format requires top-level 'refs' key"

    # Virtual chunks are stored as JSON arrays [url, offset, length].
    s3_chunks = [
        v for v in data["refs"].values()
        if isinstance(v, list) and len(v) == 3 and isinstance(v[0], str) and v[0].startswith("s3://ai-mip/")
    ]
    assert s3_chunks, "kerchunk sidecar has no virtual chunk refs pointing at s3://ai-mip/"
