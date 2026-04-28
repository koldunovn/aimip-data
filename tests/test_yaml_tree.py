"""Tests for aimip_catalog.yaml_tree.

Fast tests use synthetic groups and verify YAML structure + intake
navigation without any network or real data. The slow integration test
re-uses the live ``poc_built`` fixture from ``conftest.py`` and verifies
both leaf paths (kerchunk JSON + icechunk) round-trip end-to-end through
the emitted catalog tree.
"""

from __future__ import annotations

from pathlib import Path

import intake
import intake_xarray
import pytest
import yaml

from aimip_catalog.facets import Facets, ReferenceFacets
from aimip_catalog.intake_icechunk import IcechunkSource
from aimip_catalog.scan import StoreKey
from aimip_catalog.yaml_tree import emit_reference_tree, emit_tree


def _facets(*, variable_id: str = "tas", **overrides) -> Facets:
    base = dict(
        mip_era="CMIP6",
        activity_id="AIMIP",
        institution_id="Ai2",
        source_id="ACE2-1-ERA5",
        experiment_id="aimip",
        variant_label="r1i1p1f1",
        table_id="Amon",
        variable_id=variable_id,
        grid_label="gn",
        version="v20251130",
        time_range=("197810", "202412"),
        raw_path="/fake/path.nc",
    )
    base.update(overrides)
    return Facets(**base)


def _touch_json_sidecars(catalog_root: Path, groups: dict[StoreKey, list[Facets]]) -> None:
    """Create empty ``<group>.json`` files so emit_tree emits the kerchunk leaf.

    Real builds skip the JSON sidecar for ZEP003-affected groups (large + OOM
    risk); emit_tree mirrors that by checking file existence. Tests with
    synthetic groups create placeholder files so both leaves are emitted.
    """
    for key in groups:
        p = catalog_root / key.as_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".json").touch()


def _make_synthetic_groups() -> dict[StoreKey, list[Facets]]:
    """Three leaves across two institutions, all in one experiment."""
    g: dict[StoreKey, list[Facets]] = {}
    # Ai2 / ACE2-1-ERA5 / aimip / r1i1p1f1 / Amon / gn — multiple variables
    k1 = StoreKey("Ai2", "ACE2-1-ERA5", "aimip", "r1i1p1f1", "Amon", "gn")
    g[k1] = [
        _facets(variable_id="tas", raw_path="/m/Ai2/.../tas.nc"),
        _facets(variable_id="hus", raw_path="/m/Ai2/.../hus.nc"),
    ]
    # Same Ai2 leaf node, different grid (-> sibling source in same leaf YAML)
    k2 = StoreKey("Ai2", "ACE2-1-ERA5", "aimip", "r1i1p1f1", "Amon", "gr")
    g[k2] = [_facets(variable_id="tas", grid_label="gr", raw_path="/m/Ai2/.../tas_gr.nc")]
    # Different institution -> separate branch all the way down
    k3 = StoreKey("Google", "NeuralGCM", "aimip", "r1i1p1f1", "Amon", "gn")
    g[k3] = [
        _facets(
            institution_id="Google",
            source_id="NeuralGCM",
            variable_id="ta",
            raw_path="/m/Google/.../ta.nc",
        ),
    ]
    return g


# ---------------------------------------------------------------------------
# Fast unit tests
# ---------------------------------------------------------------------------


def test_emit_tree_writes_expected_files(tmp_path: Path) -> None:
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    counts = emit_tree(groups, tmp_path, store_root="file:///fake/store_root")
    # 3 leaves (one per (institution, source, exp, variant, table) — the two
    # Ai2 groups share a leaf because they only differ by grid)
    assert counts["leaf"] == 2
    # Intermediates: CMIP6 root + AIMIP + 2 institutions + 2 sources + 2 exps
    # + 2 variants + 0 tables (the leaf YAML contains the table-level entries).
    # The exact count depends on hierarchy depth; assert it's positive and
    # the right files exist.
    assert (tmp_path / "CMIP6" / "catalog.yaml").exists()
    assert (tmp_path / "CMIP6" / "AIMIP" / "catalog.yaml").exists()
    assert (tmp_path / "CMIP6" / "AIMIP" / "Ai2" / "catalog.yaml").exists()
    assert (tmp_path / "CMIP6" / "AIMIP" / "Ai2" / "ACE2-1-ERA5" / "aimip"
            / "r1i1p1f1" / "Amon" / "catalog.yaml").exists()
    assert (tmp_path / "CMIP6" / "AIMIP" / "Google" / "NeuralGCM" / "aimip"
            / "r1i1p1f1" / "Amon" / "catalog.yaml").exists()


def test_emit_tree_leaf_has_two_sources_per_grid(tmp_path: Path) -> None:
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    emit_tree(groups, tmp_path, store_root="file:///fake/root")
    leaf = yaml.safe_load(
        (tmp_path / "CMIP6" / "AIMIP" / "Ai2" / "ACE2-1-ERA5" / "aimip"
         / "r1i1p1f1" / "Amon" / "catalog.yaml").read_text()
    )
    sources = leaf["sources"]
    # Two grids (gn + gr), each with both kerchunk + icechunk leaves
    assert set(sources) == {"gn", "gn_icechunk", "gr", "gr_icechunk"}
    # gn (default) is kerchunk
    assert sources["gn"]["driver"] == "intake_xarray.xzarr.ZarrSource"
    assert sources["gn"]["args"]["urlpath"] == "reference://"
    fo = sources["gn"]["args"]["backend_kwargs"]["storage_options"]["fo"]
    assert fo.endswith("/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/gn.json")
    # gn_icechunk (alternate) uses our custom driver
    assert sources["gn_icechunk"]["driver"] == "aimip_catalog.intake_icechunk.IcechunkSource"
    assert sources["gn_icechunk"]["args"]["urlpath"].endswith(
        "/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/gn"
    )


def test_emit_tree_leaf_metadata_is_auto_derived(tmp_path: Path) -> None:
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    emit_tree(groups, tmp_path, store_root="file:///fake/root")
    leaf = yaml.safe_load(
        (tmp_path / "CMIP6" / "AIMIP" / "Ai2" / "ACE2-1-ERA5" / "aimip"
         / "r1i1p1f1" / "Amon" / "catalog.yaml").read_text()
    )
    md_gn = leaf["sources"]["gn"]["metadata"]
    assert md_gn["variables"] == ["hus", "tas"]
    assert md_gn["source_files_count"] == 2
    assert md_gn["mip_era"] == "CMIP6"
    assert md_gn["activity_id"] == "AIMIP"
    assert md_gn["grid_label"] == "gn"
    assert md_gn["version"] == "v20251130"
    assert md_gn["time_range"] == ["197810", "202412"]


def test_intake_navigation_returns_expected_drivers(tmp_path: Path) -> None:
    """Loading the root YAML and navigating to a leaf returns correctly-typed sources."""
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    emit_tree(groups, tmp_path, store_root="file:///fake/store_root")
    cat = intake.open_catalog(str(tmp_path / "CMIP6" / "catalog.yaml"))
    # cat['CMIP6']['AIMIP']... — actually CMIP6 IS the root catalog
    sub = cat["AIMIP"]["Ai2"]["ACE2-1-ERA5"]["aimip"]["r1i1p1f1"]["Amon"]
    # gn (kerchunk leaf): ZarrSource
    gn = sub["gn"]
    assert isinstance(gn, intake_xarray.xzarr.ZarrSource)
    # gn_icechunk: our custom IcechunkSource
    gn_ick = sub["gn_icechunk"]
    assert isinstance(gn_ick, IcechunkSource)


def test_emit_tree_idempotent(tmp_path: Path) -> None:
    """Re-running emit_tree with same args overwrites cleanly, no diff."""
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    emit_tree(groups, tmp_path, store_root="file:///fake/root")

    # Snapshot every emitted file
    snapshot1 = {
        str(p.relative_to(tmp_path)): p.read_text()
        for p in tmp_path.rglob("catalog.yaml")
    }
    emit_tree(groups, tmp_path, store_root="file:///fake/root")
    snapshot2 = {
        str(p.relative_to(tmp_path)): p.read_text()
        for p in tmp_path.rglob("catalog.yaml")
    }
    assert snapshot1 == snapshot2


def test_emit_tree_s3_store_root(tmp_path: Path) -> None:
    """When store_root is s3://, target_protocol/options switch to s3 + DKRZ endpoint."""
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    emit_tree(groups, tmp_path, store_root="s3://ai-mip/catalog")
    leaf = yaml.safe_load(
        (tmp_path / "CMIP6" / "AIMIP" / "Ai2" / "ACE2-1-ERA5" / "aimip"
         / "r1i1p1f1" / "Amon" / "catalog.yaml").read_text()
    )
    so = leaf["sources"]["gn"]["args"]["backend_kwargs"]["storage_options"]
    assert so["fo"] == "s3://ai-mip/catalog/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/gn.json"
    assert so["target_protocol"] == "s3"
    assert so["target_options"]["anon"] is True
    assert so["target_options"]["endpoint_url"] == "https://s3.eu-dkrz-1.dkrz.cloud"
    # target_options must NOT set asynchronous=True for s3-target: that pattern
    # raises "Loop is not running" from a plain Python script. Sync target +
    # async remote is the working combination.
    assert "asynchronous" not in so["target_options"]
    assert so["remote_options"]["asynchronous"] is True
    # No top-level asynchronous either — it would propagate to the
    # reference-fs's own loop and re-trigger the issue.
    assert "asynchronous" not in so
    # icechunk leaf urlpath also picks up s3:// prefix
    assert leaf["sources"]["gn_icechunk"]["args"]["urlpath"] == (
        "s3://ai-mip/catalog/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/gn"
    )


def test_emit_tree_skips_kerchunk_leaf_when_json_absent(tmp_path: Path) -> None:
    """When a group's <name>.json sidecar doesn't exist (Phase 2C ZEP003 case),
    emit_tree omits the kerchunk leaf and emits only the icechunk leaf."""
    groups = _make_synthetic_groups()
    # Touch JSON for the Google group only; Ai2 leaves get no JSON, so its
    # leaf YAML should have only `<grid>_icechunk` entries.
    google_groups = {k: v for k, v in groups.items() if k.institution_id == "Google"}
    _touch_json_sidecars(tmp_path, google_groups)
    counts = emit_tree(groups, tmp_path, store_root="file:///fake/root")
    assert counts["kerchunk_skipped"] >= 2  # the two Ai2 grids

    # Ai2 leaf: only icechunk leaves
    ai2_leaf = yaml.safe_load(
        (tmp_path / "CMIP6" / "AIMIP" / "Ai2" / "ACE2-1-ERA5" / "aimip"
         / "r1i1p1f1" / "Amon" / "catalog.yaml").read_text()
    )
    assert set(ai2_leaf["sources"]) == {"gn_icechunk", "gr_icechunk"}

    # Google leaf: both kerchunk + icechunk
    google_leaf = yaml.safe_load(
        (tmp_path / "CMIP6" / "AIMIP" / "Google" / "NeuralGCM" / "aimip"
         / "r1i1p1f1" / "Amon" / "catalog.yaml").read_text()
    )
    assert set(google_leaf["sources"]) == {"gn", "gn_icechunk"}


def test_emit_tree_intermediate_uses_template_dir(tmp_path: Path) -> None:
    """Intermediate YAMLs reference children via {{ CATALOG_DIR }} templates."""
    groups = _make_synthetic_groups()
    _touch_json_sidecars(tmp_path, groups)
    emit_tree(groups, tmp_path, store_root="file:///fake/root")
    aimip_yaml = yaml.safe_load(
        (tmp_path / "CMIP6" / "AIMIP" / "catalog.yaml").read_text()
    )
    assert "Ai2" in aimip_yaml["sources"]
    assert "Google" in aimip_yaml["sources"]
    # Each entry uses {{ CATALOG_DIR }} for relocatability
    assert "{{ CATALOG_DIR }}" in aimip_yaml["sources"]["Ai2"]["args"]["path"]
    assert aimip_yaml["sources"]["Ai2"]["driver"] == "intake.catalog.local.YAMLFileCatalog"


# ---------------------------------------------------------------------------
# Slow integration test: emit a one-leaf tree against the real POC build
# ---------------------------------------------------------------------------


def _ref_facets(**overrides) -> ReferenceFacets:
    base = dict(
        source_id="ERA5",
        frequency="mon",
        variable_id="tas",
        version="v1",
        time_range=("1978", "2024"),
        raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon_1deg/native6_ERA5_an_v1_Amon_tas_1978-2024.nc",
    )
    base.update(overrides)
    return ReferenceFacets(**base)


def test_emit_reference_tree_writes_per_source_yamls(tmp_path: Path) -> None:
    refs = [
        _ref_facets(variable_id="tas", raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon/ERA5_tas_mon_full_sfc_1940-2024.nc"),
        _ref_facets(variable_id="hus", raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon_1deg/native6_ERA5_an_v1_Amon_hus_1978-2024.nc"),
        _ref_facets(
            source_id="GPCP-SG", variable_id="pr", version="2.3", time_range=("1979", "2024"),
            raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/GPCP-SG/OBS_GPCP-SG_atmos_2.3_Amon_pr_1979-2024.nc",
        ),
    ]
    counts = emit_reference_tree(refs, tmp_path, data_root_url="s3://ai-mip")
    assert counts["leaf"] == 2  # one per source
    assert counts["intermediate"] == 1  # observations/catalog.yaml

    obs_root = tmp_path / "observations"
    assert (obs_root / "catalog.yaml").exists()
    assert (obs_root / "ERA5" / "catalog.yaml").exists()
    assert (obs_root / "GPCP-SG" / "catalog.yaml").exists()

    era5 = yaml.safe_load((obs_root / "ERA5" / "catalog.yaml").read_text())
    sources = era5["sources"]
    assert "mon_tas" in sources and "mon_hus" in sources
    # Each leaf is intake_xarray's NetCDFSource pointing at s3://ai-mip/ERA5/...
    tas = sources["mon_tas"]
    assert tas["driver"] == "intake_xarray.netcdf.NetCDFSource"
    assert tas["args"]["urlpath"].startswith("s3://ai-mip/ERA5/")
    assert tas["args"]["urlpath"].endswith(".nc")
    assert tas["args"]["storage_options"] == {
        "anon": True,
        "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud",
    }


def test_emit_reference_tree_local_data_root(tmp_path: Path) -> None:
    """When data_root_url is file://, no storage_options block (anonymous-S3 specific)."""
    refs = [
        _ref_facets(
            raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon/foo.nc",
        ),
    ]
    emit_reference_tree(refs, tmp_path, data_root_url="file:///work/ab0995/a270088/AIMIP/minio_copy/ai-mip")
    era5 = yaml.safe_load((tmp_path / "observations" / "ERA5" / "catalog.yaml").read_text())
    leaf = next(iter(era5["sources"].values()))
    assert leaf["args"]["urlpath"].startswith("file:///work/")
    assert "storage_options" not in leaf["args"]


def test_emit_reference_tree_collision_handling(tmp_path: Path) -> None:
    """Two refs with the same (frequency, variable_id) get distinct entry names."""
    refs = [
        _ref_facets(variable_id="tas", raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon/file_a.nc"),
        _ref_facets(variable_id="tas", raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon_1deg/file_b.nc"),
    ]
    emit_reference_tree(refs, tmp_path, data_root_url="s3://ai-mip")
    era5 = yaml.safe_load((tmp_path / "observations" / "ERA5" / "catalog.yaml").read_text())
    assert set(era5["sources"]) == {"mon_tas", "mon_tas_1"}


def test_emit_reference_tree_intake_navigation(tmp_path: Path) -> None:
    refs = [
        _ref_facets(variable_id="tas", raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ERA5/mon/foo.nc"),
        _ref_facets(
            source_id="GPCP-SG", variable_id="pr",
            raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/GPCP-SG/x.nc",
        ),
    ]
    emit_reference_tree(refs, tmp_path, data_root_url="s3://ai-mip")
    cat = intake.open_catalog(str(tmp_path / "observations" / "catalog.yaml"))
    assert sorted(cat) == ["ERA5", "GPCP-SG"]
    # Drill into ERA5; each leaf is a NetCDFSource (we don't open it — that'd hit s3)
    era5 = cat["ERA5"]
    assert "mon_tas" in list(era5)
    leaf = era5["mon_tas"]
    assert isinstance(leaf, intake_xarray.NetCDFSource)


@pytest.mark.slow
def test_emit_reference_tree_real_mirror(mirror_root: Path, tmp_path: Path) -> None:
    """Live mirror -> reference catalog -> open one ERA5 file via the catalog."""
    from aimip_catalog.facets import parse_reference_path
    from aimip_catalog.scan import scan_mirror

    refs = scan_mirror(mirror_root, parser=parse_reference_path)
    counts = emit_reference_tree(
        refs, tmp_path, data_root_url=f"file://{mirror_root}"
    )
    assert counts["leaf"] == 2  # ERA5 + GPCP-SG
    cat = intake.open_catalog(str(tmp_path / "observations" / "catalog.yaml"))
    era5 = cat["ERA5"]
    # Pick the first variable; load via intake_xarray.NetCDFSource and verify it's a Dataset
    first_name = sorted(era5)[0]
    ds = era5[first_name].to_dask()
    import xarray as xr
    assert isinstance(ds, xr.Dataset)
    assert len(ds.data_vars) >= 1


@pytest.mark.slow
def test_emit_tree_end_to_end_with_real_poc_store(
    tmp_path: Path, poc_built: dict, poc_files: list[Facets]
) -> None:
    """Build the POC group, emit a single-leaf tree pointing at it, navigate via
    intake all the way to a leaf, and verify both leaves open as Datasets.
    """
    import xarray as xr

    # poc_built["icechunk"] sits at <root>/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn
    # poc_built["json"] sits at <root>/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn.json
    # Walk back to the root that is "<...>" (the parent of NVIDIA).
    icechunk_path: Path = poc_built["icechunk"]
    store_root_local = icechunk_path.parents[5]  # 6 levels up: NVIDIA → ... → root
    assert (store_root_local / "NVIDIA").is_dir()

    # Build a groups dict with just the POC store key
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    groups = {key: poc_files}

    catalog_root = tmp_path / "catalog"
    emit_tree(
        groups, catalog_root,
        store_root=f"file://{store_root_local}",
        json_check_root=store_root_local,
    )

    cat = intake.open_catalog(str(catalog_root / "CMIP6" / "catalog.yaml"))
    leaf = cat["AIMIP"]["NVIDIA"]["cBottle-1-3"]["aimip"]["r1i1p4f1"]["Amon"]

    # Both leaves should be loadable
    ds_kerchunk = leaf["gn"].to_dask()
    ds_icechunk = leaf["gn_icechunk"].to_dask()
    assert isinstance(ds_kerchunk, xr.Dataset)
    assert isinstance(ds_icechunk, xr.Dataset)

    # Same store_key in both sets of attrs
    assert ds_kerchunk.attrs["aimip_store_key"] == key.as_path()
    assert ds_icechunk.attrs["aimip_store_key"] == key.as_path()

    # Same variables across both views
    assert sorted(ds_kerchunk.data_vars) == sorted(
        v for v in ds_icechunk.data_vars if v in ds_kerchunk.data_vars
    )

    # One numeric value matches across the two read paths
    var = sorted(ds_kerchunk.data_vars)[0]
    a = float(ds_kerchunk[var].isel(time=0, i=0).values)
    b = float(ds_icechunk[var].isel(time=0, i=0).values)
    assert a == b
