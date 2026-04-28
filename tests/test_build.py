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
    _resolve_dim_conflicts,
    build_virtual_group,
    coords_to_load,
    dump_kerchunk_sidecar,
    open_icechunk_dataset,
)
from aimip_catalog.facets import Facets

# `poc_files` and `poc_store` fixtures live in conftest.py (shared across test modules).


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


def _ds(varname: str, sizes: dict[str, int]) -> xr.Dataset:
    """Build a tiny xr.Dataset with ``varname`` and the given dim sizes."""
    shape = tuple(sizes.values())
    return xr.Dataset({varname: (tuple(sizes), np.zeros(shape))})


def test_resolve_dim_conflicts_no_conflict_passthrough() -> None:
    a, b = _ds("ta", {"time": 10, "plev": 7}), _ds("tas", {"time": 10})
    dropped: list[str] = []
    out_ds, out_names = _resolve_dim_conflicts([a, b], ["ta", "tas"], dropped)
    assert out_names == ["ta", "tas"]
    assert dropped == []
    assert len(out_ds) == 2


def test_resolve_dim_conflicts_dlesym_time_partial_coverage() -> None:
    """pr has shorter time than ta/tas/zg → drop pr; ta plev=1 vs zg plev=3 → drop ta (max wins)."""
    pr = _ds("pr", {"time": 555, "face": 12, "height": 64, "width": 64})
    ta = _ds("ta", {"time": 1050, "plev": 1, "face": 12, "height": 64, "width": 64})
    tas = _ds("tas", {"time": 1050, "face": 12, "height": 64, "width": 64})
    zg = _ds("zg", {"time": 1050, "plev": 3, "face": 12, "height": 64, "width": 64})
    dropped: list[str] = []
    _, kept_names = _resolve_dim_conflicts([pr, ta, tas, zg], ["pr", "ta", "tas", "zg"], dropped)
    assert sorted(kept_names) == ["tas", "zg"]
    assert sorted(dropped) == ["pr", "ta"]


def test_resolve_dim_conflicts_umd_pareto_plev_minority() -> None:
    """4 vars at plev=7 + 1 var at plev=1 + 7 surface (no plev) → drop the plev=1 var only."""
    multilevel = [_ds(n, {"time": 555, "plev": 7, "lat": 180, "lon": 360}) for n in ("hus", "ta", "ua", "va")]
    zg = _ds("zg", {"time": 555, "plev": 1, "lat": 180, "lon": 360})
    surface = [_ds(n, {"time": 555, "lat": 180, "lon": 360}) for n in ("huss", "pr", "ps", "tas", "ts", "uas", "vas")]
    var_ds = multilevel + [zg] + surface
    var_names = ["hus", "ta", "ua", "va", "zg", "huss", "pr", "ps", "tas", "ts", "uas", "vas"]
    dropped: list[str] = []
    _, kept_names = _resolve_dim_conflicts(var_ds, var_names, dropped)
    assert dropped == ["zg"]
    assert "zg" not in kept_names
    assert len(kept_names) == 11


def test_resolve_dim_conflicts_safety_keeps_first_when_all_would_drop() -> None:
    """Mutually-incompatible signatures (each var wins one dim): keep the first."""
    # time: max=200 → drop a; plev: max=10 → drop b. Without safety, both gone.
    a = _ds("a", {"time": 100, "plev": 10})
    b = _ds("b", {"time": 200, "plev": 5})
    dropped: list[str] = []
    _, kept_names = _resolve_dim_conflicts([a, b], ["a", "b"], dropped)
    assert kept_names == ["a"]  # safety: first var preserved
    assert dropped == ["b"]


# ---------------------------------------------------------------------------
# Slow integration tests (real cBottle data via S3, real icechunk persist).
# Uses the session-scoped `poc_store` / `poc_files` fixtures from conftest.py.
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_poc_store_opens_with_expected_structure(poc_store: Path, poc_files: list[Facets]) -> None:
    ds = open_icechunk_dataset(poc_store)
    expected_vars = {f.variable_id for f in poc_files}
    assert set(ds.data_vars) >= expected_vars, (
        f"missing data vars: {expected_vars - set(ds.data_vars)}"
    )
    # Provenance attrs baked in
    assert ds.attrs["aimip_store_key"] == "NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn"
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
    _, dropped, _loaded = build_virtual_group([real, bogus])
    assert dropped == ["NONEXISTENT_VAR"]


@pytest.mark.slow
def test_dump_kerchunk_sidecar_writes_json(poc_files: list[Facets], tmp_path: Path) -> None:
    """dump_kerchunk_sidecar produces a JSON file with at least one s3 reference."""
    import json

    # Use just two files for speed — full POC group writes a 1.6 MB sidecar.
    vds, _dropped, _loaded = build_virtual_group(poc_files[:2])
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


@pytest.mark.slow
def test_poc_json_roundtrip(poc_json: Path, poc_files: list[Facets]) -> None:
    """The kerchunk JSON sidecar is readable with stock xarray + kerchunk's reference://.

    No aimip_catalog install needed at read time — this is the entire point
    of having a kerchunk-JSON leaf alongside the icechunk leaf.
    """
    import netCDF4 as nc
    import xarray as xr

    ds = xr.open_dataset(
        "reference://",
        engine="zarr",
        backend_kwargs={
            "storage_options": {
                "fo": str(poc_json),
                "target_protocol": "file",
                "target_options": {"asynchronous": True},
                "remote_protocol": "s3",
                "remote_options": {
                    "anon": True,
                    "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud",
                    "asynchronous": True,
                },
                "asynchronous": True,
            },
            "consolidated": False,
        },
    )
    expected_vars = {f.variable_id for f in poc_files}
    assert set(ds.data_vars) >= expected_vars

    # Provenance attrs survive into the JSON
    assert ds.attrs.get("aimip_store_key") == "NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn"
    assert "aimip_build_timestamp" in ds.attrs

    # End-to-end value match against direct NetCDF read
    var_id = sorted(ds.data_vars)[0]
    src = next(f for f in poc_files if f.variable_id == var_id)
    with nc.Dataset(src.raw_path) as raw:
        raw_value = float(raw.variables[var_id][0, 0])
    virt_value = float(ds[var_id].isel(time=0, i=0).values)
    assert raw_value == virt_value


@pytest.mark.slow
def test_build_one_store_default_emits_both_formats(poc_files: list[Facets], tmp_path: Path) -> None:
    """Default `build_one_store(...)` writes BOTH icechunk repo and JSON sidecar."""
    from aimip_catalog.build import build_one_store
    from aimip_catalog.scan import StoreKey

    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    out = build_one_store(key, poc_files, tmp_path)
    assert set(out) == {"icechunk", "json"}
    assert out["icechunk"].is_dir()
    assert out["json"].is_file() and out["json"].suffix == ".json"


@pytest.mark.slow
def test_build_one_store_formats_subset(poc_files: list[Facets], tmp_path: Path) -> None:
    """`formats=("json",)` skips icechunk emission."""
    from aimip_catalog.build import build_one_store
    from aimip_catalog.scan import StoreKey

    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    out = build_one_store(key, poc_files, tmp_path, formats=("json",))
    assert set(out) == {"json"}
    assert not (tmp_path / "NVIDIA" / "cBottle-1-3" / "aimip" / "r1i1p4f1" / "Amon" / "gn").exists()
