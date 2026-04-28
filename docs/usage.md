# Usage guide

Two catalog roots live side-by-side under `s3://ai-mip/catalog/`:

- `s3://ai-mip/catalog/CMIP6/catalog.yaml` — AI-model output (Ai2, ArchesWeather, DLESyM, Google, NVIDIA, UMD-PARETO)
- `s3://ai-mip/catalog/observations/catalog.yaml` — reference data (ERA5, GPCP-SG)

## AI catalog: hierarchical CMIP6 DRS

Navigate exactly the canonical CMIP6 facets:

```text
cat['AIMIP'][institution_id][source_id][experiment_id][variant_label][table_id][<grid> | <grid>_icechunk]
```

For example:

```python
import intake

cat = intake.open_catalog("s3://ai-mip/catalog/CMIP6/catalog.yaml")

# default kerchunk-JSON leaf
ds = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn'].to_dask()
print(ds.data_vars)
# ['clivi', 'crs', 'hus', 'huss', 'pr', 'prw', 'ps', 'psl', 'rlut',
#  'rsds', 'rsut', 'ta', 'tas', 'time_bnds', 'ts', 'ua', 'uas', 'va', 'vas', 'zg']

# alternate icechunk leaf (requires aimip_catalog or aimip-intake-icechunk)
ds_ick = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn_icechunk'].to_dask()
```

Each leaf is a complete, multi-variable `xarray.Dataset` for one ensemble member. Browse by walking the tree (`list(cat['AIMIP'])`, `list(cat['AIMIP']['NVIDIA'])`, …).

### Leaf metadata

Every leaf carries auto-derived metadata visible without opening the store:

```python
src = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn']
print(src.metadata)
# {'store_key': 'NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn',
#  'mip_era': 'CMIP6', 'activity_id': 'AIMIP', 'institution_id': 'NVIDIA',
#  'source_id': 'cBottle-1-3', 'experiment_id': 'aimip',
#  'variant_label': 'r1i1p4f1', 'table_id': 'Amon', 'grid_label': 'gn',
#  'version': 'v20260323', 'time_range': ['197810', '202412'],
#  'variables': ['clivi', 'hus', ...], 'source_files_count': 18}
```

### Provenance attrs

Every persisted store carries `aimip_*` global attributes recording the build:

```python
ds.attrs['aimip_store_key']                # 'NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn'
ds.attrs['aimip_build_timestamp']          # ISO 8601 UTC at build time
ds.attrs['aimip_source_files_count']       # 18
ds.attrs['aimip_dropped_variables']        # '' if none
ds.attrs['aimip_virtualizarr_version']     # '2.6.0'
ds.attrs['aimip_icechunk_version']         # '2.0.3'
ds.attrs['aimip_catalog_version']          # '0.1.0.dev0'
```

## Reference catalog (ERA5 + GPCP-SG)

Sibling tree, simpler structure (each entry is one NetCDF):

```python
cat = intake.open_catalog("s3://ai-mip/catalog/observations/catalog.yaml")
list(cat)                # ['ERA5', 'GPCP-SG']
list(cat['ERA5'])        # ['mon_tas', 'mon_huss', ..., 'mon_tas_1', ...]  (38 entries)
ds = cat['ERA5']['mon_tas'].to_dask()
```

Entries are keyed `<frequency>_<variable_id>` with `_1`, `_2` suffixes when ERA5 publishes the same variable at multiple resolutions (e.g. `mon` and `mon_1deg`).

## Required reader-side dependencies

| Catalog leaf | Required deps |
|---|---|
| Default kerchunk JSON (`<grid>`) | `xarray`, `intake`, `intake-xarray`, `kerchunk` |
| Alternate icechunk (`<grid>_icechunk`) | above + `icechunk` + [`aimip-intake-icechunk`](https://pypi.org/project/aimip-intake-icechunk/) |
| Reference (`observations/...`) | `xarray`, `intake`, `intake-xarray`, `s3fs` (for s3:// access) |

All anonymous; no AWS credentials needed.

## Without intake (one-liner per store)

If you don't want to install intake, the same data is reachable directly:

```python
# Kerchunk JSON
import xarray as xr
ds = xr.open_dataset(
    "reference://", engine="zarr",
    backend_kwargs={
        "storage_options": {
            "fo": "s3://ai-mip/catalog/CMIP6/AIMIP/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn.json",
            "target_protocol": "s3",
            "target_options": {"anon": True, "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud", "asynchronous": True},
            "remote_protocol": "s3",
            "remote_options": {"anon": True, "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud", "asynchronous": True},
            "asynchronous": True,
        },
        "consolidated": False,
    },
)

# Icechunk
import icechunk
storage = icechunk.s3_storage(
    bucket="ai-mip",
    prefix="catalog/CMIP6/AIMIP/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn",
    endpoint_url="https://s3.eu-dkrz-1.dkrz.cloud",
    anonymous=True, force_path_style=True,
)
repo = icechunk.Repository.open(
    storage, authorize_virtual_chunk_access={"s3://ai-mip/": None}
)
ds = xr.open_zarr(repo.readonly_session("main").store, zarr_format=3, consolidated=False)
```

## Updating the catalog

The catalog is rebuilt incrementally when source data changes — see [known_limitations.md § Update workflow](known_limitations.md#update-workflow).
