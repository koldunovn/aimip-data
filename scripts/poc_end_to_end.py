#!/usr/bin/env python3
"""End-to-end proof-of-concept for the AIMIP catalog pipeline.

Scans the local mirror, picks the canonical POC group (NVIDIA / cBottle-1-3 /
aimip / r1i1p4f1 / Amon / gn), builds it in both formats (icechunk +
kerchunk JSON), emits a single-leaf YAML catalog tree, opens it via
``intake.open_catalog`` and navigates the classic-Intake hierarchy to load
both leaves. Prints a sanity check comparing one numeric value to a direct
NetCDF read.

Run::

    mamba run -n aimip-virt python scripts/poc_end_to_end.py
    mamba run -n aimip-virt python scripts/poc_end_to_end.py --root /tmp/my_poc

The function :func:`run_poc` is also imported by ``tests/test_end_to_end.py``
so the test harness exercises the same code path the human runs.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import intake
import netCDF4 as nc
import xarray as xr

from aimip_catalog.build import build_one_store
from aimip_catalog.facets import parse_aimip_path
from aimip_catalog.scan import StoreKey, group_by_store, scan_mirror
from aimip_catalog.yaml_tree import emit_tree


MIRROR_ROOT = Path("/work/ab0995/a270088/AIMIP/minio_copy/ai-mip")
POC_KEY = StoreKey(
    institution_id="NVIDIA",
    source_id="cBottle-1-3",
    experiment_id="aimip",
    variant_label="r1i1p4f1",
    table_id="Amon",
    grid_label="gn",
)


@dataclass(frozen=True)
class PocResult:
    """What :func:`run_poc` returns. Used by the test for assertions."""

    catalog_root: Path
    store_root: Path
    icechunk_path: Path
    json_path: Path
    kerchunk_dataset: xr.Dataset
    icechunk_dataset: xr.Dataset
    expected_variables: list[str]
    sample_variable: str
    sample_value_kerchunk: float
    sample_value_icechunk: float
    sample_value_raw_netcdf: float


def run_poc(root: Path) -> PocResult:
    """Run the full POC pipeline under ``root``.

    Layout under ``root``::

        store/    <- icechunk repos + kerchunk JSON sidecars (emitted by build_one_store)
        catalog/  <- YAML tree (emitted by emit_tree)
    """
    root = Path(root)
    store_root = root / "store"
    catalog_root = root / "catalog"
    if root.exists():
        shutil.rmtree(root)
    store_root.mkdir(parents=True)
    catalog_root.mkdir(parents=True)

    print(f"[1/5] scan_mirror({MIRROR_ROOT})")
    facets = scan_mirror(MIRROR_ROOT, parser=parse_aimip_path)
    groups = group_by_store(facets)
    if POC_KEY not in groups:
        raise RuntimeError(f"POC group not found in mirror: {POC_KEY}")
    poc_files = groups[POC_KEY]
    expected_vars = sorted({f.variable_id for f in poc_files})
    print(f"      POC group has {len(poc_files)} files / {len(expected_vars)} variables")

    print(f"[2/5] build_one_store(...)  (icechunk + kerchunk JSON)")
    paths = build_one_store(POC_KEY, poc_files, store_root)
    print(f"      icechunk: {paths['icechunk']}")
    print(f"      json:     {paths['json']}")

    print(f"[3/5] emit_tree(...)  store_root=file://{store_root}")
    # POC layout intentionally splits store and catalog roots; pass
    # json_check_root so emit_tree finds the JSON sidecars at the actual
    # build location (production has these co-located so the default works).
    counts = emit_tree(
        {POC_KEY: poc_files}, catalog_root,
        store_root=f"file://{store_root}",
        json_check_root=store_root,
    )
    print(f"      wrote {counts['intermediate']} intermediate + {counts['leaf']} leaf YAMLs")

    print(f"[4/5] intake.open_catalog → cat[AIMIP][NVIDIA]...[gn] / [gn_icechunk]")
    cat = intake.open_catalog(str(catalog_root / "CMIP6" / "catalog.yaml"))
    leaf = cat["AIMIP"]["NVIDIA"]["cBottle-1-3"]["aimip"]["r1i1p4f1"]["Amon"]
    ds_kerchunk = leaf["gn"].to_dask()
    ds_icechunk = leaf["gn_icechunk"].to_dask()
    print(f"      kerchunk leaf: {len(ds_kerchunk.data_vars)} data_vars; "
          f"sizes={dict(ds_kerchunk.sizes)}")
    print(f"      icechunk leaf: {len(ds_icechunk.data_vars)} data_vars; "
          f"sizes={dict(ds_icechunk.sizes)}")

    print(f"[5/5] sanity-check one numeric value vs direct NetCDF")
    sample_var = expected_vars[0]
    src = next(f for f in poc_files if f.variable_id == sample_var)
    val_kerchunk = float(ds_kerchunk[sample_var].isel(time=0, i=0).values)
    val_icechunk = float(ds_icechunk[sample_var].isel(time=0, i=0).values)
    with nc.Dataset(src.raw_path) as raw:
        val_raw = float(raw.variables[sample_var][0, 0])
    print(f"      {sample_var}[0,0]:  raw_netcdf={val_raw}  "
          f"kerchunk={val_kerchunk}  icechunk={val_icechunk}")

    if not (val_raw == val_kerchunk == val_icechunk):
        raise AssertionError(
            f"value mismatch: raw={val_raw} kerchunk={val_kerchunk} icechunk={val_icechunk}"
        )

    return PocResult(
        catalog_root=catalog_root,
        store_root=store_root,
        icechunk_path=paths["icechunk"],
        json_path=paths["json"],
        kerchunk_dataset=ds_kerchunk,
        icechunk_dataset=ds_icechunk,
        expected_variables=expected_vars,
        sample_variable=sample_var,
        sample_value_kerchunk=val_kerchunk,
        sample_value_icechunk=val_icechunk,
        sample_value_raw_netcdf=val_raw,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/tmp/aimip_poc"),
        help="Workdir for store + catalog (default: /tmp/aimip_poc)",
    )
    args = parser.parse_args(argv)

    result = run_poc(args.root)

    print()
    print("==== Kerchunk JSON leaf (stock-tools, no aimip_catalog needed at read time) ====")
    print(result.kerchunk_dataset)
    print()
    print("==== Icechunk leaf (transactional, native Zarr v3 via IcechunkSource) ====")
    print(result.icechunk_dataset)
    print()
    print(f"all three read paths agree: {result.sample_variable}[0,0] = {result.sample_value_raw_netcdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
