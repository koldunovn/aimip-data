# aimip-data

Tooling to build and serve a virtual catalog of the [AIMIP](https://s3.eu-dkrz-1.dkrz.cloud/) S3 archive (`ai-mip` bucket) using **VirtualiZarr** as the metadata layer.

The catalog is **published and live** at `s3://ai-mip/catalog/`. End users do **not** need to install this repo — see the [access guide](docs/aimip-catalog-access.md) and [tour notebook](notebooks/aimip_catalog_tour.ipynb).

Each per-`(source_id, experiment_id, variant_label, table_id, grid_label)` group is exposed in **two formats**, side-by-side:

- **Kerchunk JSON** (default leaf, `<grid>`) — readable with stock `xarray` + `intake-xarray` + `kerchunk`. **No aimip-specific install needed.**
- **Icechunk** (alternate leaf, `<grid>_icechunk`) — native Zarr v3, transactional. Requires the standalone driver: `pip install aimip-intake-icechunk` ([PyPI](https://pypi.org/project/aimip-intake-icechunk/), [source](https://github.com/koldunovn/aimip-intake-icechunk)).

In both formats, data variables are virtual references to the raw NetCDFs on S3 (zero-copy); coordinate / bounds variables are baked in for cheap metadata access.

For `~90` of the 239 stores (Ai2 day, DLESyM, Google day, ArchesWeather Gen-V2 `aimip-era5-p2k` day) only the icechunk leaf is published — see [known limitations § ZEP003](docs/known_limitations.md#zep003-variable-length-chunks-and-the-loadrechunk-retry).

## Quickstart

```bash
# end-user install for both access paths
pip install xarray intake intake-xarray kerchunk fsspec s3fs zarr jinja2 h5netcdf icechunk aimip-intake-icechunk
```

```python
import intake

cat = intake.open_catalog("s3://ai-mip/catalog/CMIP6/catalog.yaml")

# kerchunk JSON path (149 stores have it)
ds = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn'].to_dask()

# icechunk path (works for all 239 stores; required for the 90 ZEP003 ones)
ds = cat['AIMIP']['Ai2']['ACE2-1-ERA5']['aimip']['r1i1p1f1']['day']['gn_icechunk'].to_dask()
```

The two notebooks under [`notebooks/`](notebooks/) cover the rest end-to-end:
- [`aimip_catalog_tour.ipynb`](notebooks/aimip_catalog_tour.ipynb) — comprehensive walkthrough including per-model peculiarities
- [`aimip_catalog_vs_classical.ipynb`](notebooks/aimip_catalog_vs_classical.ipynb) — timed comparison vs raw `s3fs + open_mfdataset`

## Reference / observations

ERA5 + GPCP-SG live under a sibling root using stock `NetCDFSource`:

```python
cat = intake.open_catalog("s3://ai-mip/catalog/observations/catalog.yaml")
era5 = cat['ERA5']['mon_tas'].to_dask()
```

## Build it yourself (developers)

```bash
mamba env create -f environment.yml
mamba run -n aimip-virt pip install -e .

# AI catalog (per-institution serial loop, with --resume for incremental updates)
for inst in Ai2 ArchesWeather DLESyM Google NVIDIA UMD-PARETO; do
  mamba run -n aimip-virt aimip-build --scope ai --filter "$inst" --resume
done

# Reference catalog (no virtualization, just stock NetCDFSource entries)
mamba run -n aimip-virt aimip-build --scope reference

# Re-emit YAMLs with production S3 URLs (no rebuild)
mamba run -n aimip-virt aimip-build --scope ai --emit-only --store-url-root s3://ai-mip/catalog
mamba run -n aimip-virt aimip-build --scope reference --store-url-root s3://ai-mip
```

## Documentation

- [Catalog access guide](docs/aimip-catalog-access.md) — end-user install + access patterns + per-model peculiarities + troubleshooting. **Start here if you only want to read the catalog.**
- [Usage guide](docs/usage.md) — DRS hierarchy + leaf types + more code examples.
- [Known limitations](docs/known_limitations.md) — chunking caveats, ZEP003 retry, dim-conflict resolver, multi-version dedupe, kerchunk parquet bugs, S3 update workflow.
- [Phase 1 plan](docs/plans/completed/2026-04-27-aimip-virtualizarr.md) — design history and decisions (archived).
