# aimip-data

Tooling to build and serve a virtual catalog of the [AIMIP](https://s3.eu-dkrz-1.dkrz.cloud/) S3 archive (`ai-mip` bucket) using **VirtualiZarr** as the metadata layer.

Each per-`(source_id, experiment_id, variant_label, table_id, grid_label)` group is exposed in **two formats**, side-by-side:

- **Kerchunk JSON** (default leaf, `<grid>`) — readable with stock `xarray` + `intake-xarray` + `kerchunk`. **No aimip-specific install needed.**
- **Icechunk** (alternate leaf, `<grid>_icechunk`) — native Zarr v3, transactional. Requires the `IcechunkSource` driver from this package (or the standalone `aimip-intake-icechunk` package post-Phase-2-split).

In both formats, data variables are virtual references to the raw NetCDFs on S3 (zero-copy); coordinate / bounds variables are baked in for cheap metadata access.

## Quickstart

```python
import intake

cat = intake.open_catalog("s3://ai-mip/catalog/CMIP6/catalog.yaml")
ds  = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn'].to_dask()
print(ds)
```

That's it for the default kerchunk-JSON path — works with `pip install xarray intake intake-xarray kerchunk`. No `aimip_catalog` import required.

For the icechunk leaf:

```python
cat = intake.open_catalog("s3://ai-mip/catalog/CMIP6/catalog.yaml")
ds_ick = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn_icechunk'].to_dask()
```

This requires `pip install aimip_catalog` (or the lighter `aimip-intake-icechunk` after Phase 2 split).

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

- [Usage guide](docs/usage.md) — full DRS hierarchy, both leaf types, more examples.
- [Known limitations](docs/known_limitations.md) — chunking caveats, multi-version dedupe, the parquet→JSON pivot, update workflow.
- [Phase 1 plan](docs/plans/completed/2026-04-27-aimip-virtualizarr.md) — design history and decisions (completed).
