# Accessing the AIMIP virtual catalog

The AIMIP virtual catalog is a cloud-native, lazy-load index over the AIMIP NetCDF archive on `s3://ai-mip/`. It exposes every group of related files as a single `xarray.Dataset` via either kerchunk JSON (stock-zarr clients) or icechunk (AIMIP-aware clients). Anonymous read access; no account or AWS credentials required.

This guide covers:

1. [What's in the catalog](#whats-in-the-catalog)
2. [Required packages](#required-packages)
3. [Reading data — three patterns](#reading-data--three-patterns)
4. [Per-model peculiarities](#per-model-peculiarities)
5. [Provenance attrs](#provenance-attrs)
6. [Troubleshooting](#troubleshooting)

---

## What's in the catalog

Two parallel intake catalogs live under `s3://ai-mip/catalog/`:

| Path | Scope | Entries (2026-04-28) |
|---|---|---|
| `s3://ai-mip/catalog/CMIP6/catalog.yaml` | AI-model output | 239 stores |
| `s3://ai-mip/catalog/observations/catalog.yaml` | ERA5 + GPCP-SG reference | ~40 NetCDF leaves |

The AI catalog follows the canonical CMIP6 DRS hierarchy:

```text
cat['AIMIP'][institution_id][source_id][experiment_id][variant_label][table_id][<grid> | <grid>_icechunk]
```

Each leaf is a complete merged Dataset for one ensemble member (e.g. `Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/gn` is one icechunk store, opened as a single `xr.Dataset`).

Available institutions and source IDs:

| `institution_id` | `source_id`(s) | Notes |
|---|---|---|
| `Ai2` | `ACE2-1-ERA5` | regular lat/lon |
| `ArchesWeather` | `ArchesWeather-V2`, `ArchesWeatherGen-V2` | regular lat/lon |
| `DLESyM` | `DLESyM` | healpix-like grid (`face`, `height`, `width`) |
| `Google` | `NeuralGCM`, `NeuralGCM-HRD` | regular lat/lon |
| `NVIDIA` | `cBottle-1-3` | unstructured (`i` axis) |
| `UMD-PARETO` | `MD-1p5` | regular lat/lon |

Experiments: `aimip` (control), `aimip-p2k`, `aimip-p4k` (perturbed-SST), plus `aimip-era5-p2k` for ArchesWeatherGen-V2.

---

## Required packages

Two access paths, two dependency sets.

### Path 1 — kerchunk JSON (stock zarr)

For Amon-frequency data and most day-frequency providers. Works with stock xarray + zarr; no AIMIP-specific code.

```bash
pip install xarray intake intake-xarray kerchunk fsspec s3fs zarr jinja2 h5netcdf
```

> `jinja2` is needed because the catalog YAMLs use `{{ CATALOG_DIR }}` templating; `intake` doesn't pull it automatically. `h5netcdf` is for the observations sibling catalog (raw NetCDFs).

### Path 2 — icechunk (required for some day-frequency groups)

A subset of day-frequency stores cannot be expressed as pure kerchunk references and exist only as icechunk repos. To read those (and as a more performant alternative to kerchunk JSON for any group), install:

```bash
pip install xarray intake intake-xarray icechunk aimip-intake-icechunk jinja2 h5netcdf
```

`aimip-intake-icechunk` is a small intake driver (separate package on PyPI: https://pypi.org/project/aimip-intake-icechunk/) that handles the icechunk-specific open arguments (anonymous virtual chunk access, DKRZ S3 endpoint with `force_path_style=True`).

> **Which groups are icechunk-only?** ~90 of 239 stores — primarily `Ai2/ACE2-1-ERA5/.../day/gn`, `DLESyM/.../{Amon,day}/gn`, and `Google/.../day/gn`. The catalog hides this detail: when only the icechunk leaf exists, intake exposes only `<grid>_icechunk` (no `<grid>` sibling). Trying to navigate to a missing kerchunk leaf returns a clear "not found" error.

---

## Reading data — three patterns

### A. Via intake (recommended)

```python
import intake

cat = intake.open_catalog("s3://ai-mip/catalog/CMIP6/catalog.yaml")

# default: kerchunk JSON leaf
ds = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn'].to_dask()

# alternate: icechunk leaf (or the only leaf for ZEP003-affected groups)
ds = cat['AIMIP']['Ai2']['ACE2-1-ERA5']['aimip']['r1i1p1f1']['day']['gn_icechunk'].to_dask()
```

Browse hierarchically:

```python
list(cat['AIMIP'])                                  # ['Ai2', 'ArchesWeather', ...]
list(cat['AIMIP']['NVIDIA'])                        # ['cBottle-1-3']
list(cat['AIMIP']['NVIDIA']['cBottle-1-3'])         # experiments
```

Leaf metadata is auto-derived and visible without opening the store:

```python
src = cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn']
print(src.metadata)
# {'store_key': 'NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn',
#  'mip_era': 'CMIP6', 'activity_id': 'AIMIP', 'institution_id': 'NVIDIA',
#  'source_id': 'cBottle-1-3', ..., 'variables': ['clivi', 'hus', ...],
#  'time_range': ['197810', '202412'], 'source_files_count': 18}
```

### B. Without intake — kerchunk JSON one-liner

```python
import xarray as xr

ds = xr.open_dataset(
    "reference://", engine="zarr",
    backend_kwargs={
        "storage_options": {
            "fo": "s3://ai-mip/catalog/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn.json",
            "target_protocol": "s3",
            "target_options": {
                "anon": True,
                "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud",
            },
            "remote_protocol": "s3",
            "remote_options": {
                "anon": True,
                "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud",
                "asynchronous": True,
            },
        },
        "consolidated": False,
    },
)
```

`remote_options` must have `asynchronous=True` (chunk fetches are async); `target_options` must NOT (the JSON sidecar is read synchronously). Setting `asynchronous=True` on `target_options` works under Jupyter but raises `RuntimeError: Loop is not running` from a plain Python script.

### C. Without intake — icechunk one-liner

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="ai-mip",
    prefix="catalog/CMIP6/AIMIP/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/day/gn",
    endpoint_url="https://s3.eu-dkrz-1.dkrz.cloud",
    anonymous=True,
    force_path_style=True,
)

config = icechunk.RepositoryConfig.default()
config.set_virtual_chunk_container(
    icechunk.VirtualChunkContainer(
        url_prefix="s3://ai-mip/",
        store=icechunk.s3_store(
            endpoint_url="https://s3.eu-dkrz-1.dkrz.cloud",
            anonymous=True,
            s3_compatible=True,
            force_path_style=True,
        ),
        name="aimip",
    )
)
repo = icechunk.Repository.open(
    storage, config=config,
    authorize_virtual_chunk_access={"s3://ai-mip/": None},
)
ds = xr.open_zarr(
    repo.readonly_session("main").store, zarr_format=3, consolidated=False,
)
```

Three details that matter:

- **`force_path_style=True`** at both layers (`s3_storage` and the inner `s3_store`). The DKRZ S3 endpoint is MinIO/Ceph-style and rejects virtual-host-style URLs.
- **`authorize_virtual_chunk_access={"s3://ai-mip/": None}`** — required at `Repository.open()` time, not just `create()`. Forgetting it produces a misleading "missing chunk" error on first read, not at open time.
- **`zarr_format=3, consolidated=False`** — icechunk uses zarr v3 and does not produce a `.zmetadata` consolidated file.

---

## Per-model peculiarities

### Ai2 / ACE2-1-ERA5

- Regular `(time, lat, lon)` and `(time, plev, lat, lon)` grids.
- All `day/gn` stores are **icechunk-only** (kerchunk JSON sidecar is skipped). Use `gn_icechunk`.
- Variables in `day/gn` stores are stored as real zarr chunks (not virtual references). Slightly larger metadata footprint but better random access.

### ArchesWeather / ArchesWeather-V2 + ArchesWeatherGen-V2

- Path layout omits the `vYYYYMMDD` version segment that other providers have. Catalog encodes this as `version='vNoversion'` — visible in leaf metadata, no functional impact.
- **ArchesWeatherGen-V2** has a nested experiment layout: `aimip-era5/aimip-p2k/<member>/...` (9 path segments). The catalog encodes this as a compound `experiment_id='aimip-era5-p2k'` (3 such files in 1 store).
- **ArchesWeatherGen-V2 `aimip-era5-p2k/r1i1p1f1/day/gn`** drops `vas` (different time extent than the other vars in the same group).

### DLESyM / DLESyM

- **Healpix-like grid**: dimensions are `(time, face=12, height=64, width=64)` plus optional `plev`. There is no `(lat, lon)` representation in the catalog; you'd need a regridder downstream if you want regular grid output.
- **Every DLESyM store drops `pr` and `ta`** from the merged Dataset:
  - `pr` covers a shorter time range than the other variables (one fewer source file). Available raw at `s3://ai-mip/DLESyM/DLESyM/<exp>/<member>/<table>/pr/...`.
  - `ta` is published at a single pressure level (plev=1) while `zg` is at three levels (plev=3); the merge keeps `zg`. Available raw at `s3://ai-mip/DLESyM/DLESyM/<exp>/<member>/<table>/ta/...`.
- The dropped variable names are recorded in `ds.attrs['aimip_dropped_variables']`. To work with `pr` or `ta` for a DLESyM run, open the raw NetCDFs directly via s3fs.

### Google / NeuralGCM + NeuralGCM-HRD

- Regular `(time, lat, lon)` and `(time, plev, lat, lon)` grids.
- All `day/gn` stores are **icechunk-only**. Use `gn_icechunk`.
- **Some members have variable drops** due to incomplete coverage on the source mirror (some files genuinely missing for some variables in some members). Most affected: NeuralGCM-HRD `day` — drops vary 1–5 vars per member. Always check `ds.attrs['aimip_dropped_variables']` before assuming a Google day run is complete.
- Google providers republish files under newer version stamps without removing the old ones. The catalog deduplicates: latest `vYYYYMMDD` wins. The catalog's leaf `metadata['version']` shows which version was selected.

### NVIDIA / cBottle-1-3

- **Unstructured grid**: dimension `i` (a single 1D index over healpix-12 cells), plus the standard `(lat, lon)` lookup arrays as auxiliary coords.
- Path layout has 3 redundant top-level segments (`NVIDIA/CMIP6/AIMIP/NVIDIA/cBottle-1-3/...`). The catalog strips them: `institution_id='NVIDIA'`, `source_id='cBottle-1-3'`. Raw paths are unchanged.
- Some grids are labeled `gn1` (alternate native grid) alongside `gn`.

### UMD-PARETO / MD-1p5

- Regular `(time, lat, lon)` and `(time, plev, lat, lon)` grids on a 1° regridded output (`grid_label='gr'`, not `gn`).
- **Path normalization**: raw uses `aimip-2k` / `aimip-4k`; the catalog uses the canonical `aimip-p2k` / `aimip-p4k`. Cross-referencing raw paths against the catalog: expect this rename on the UMD-PARETO branch only.
- **Every Amon store drops `zg`**. UMD-PARETO publishes `zg` at a single plev=1 (500 hPa only) while `hus`/`ta`/`ua`/`va` are at plev=7 — the conflicting plev sizes can't merge into one Dataset. `zg` raw is at `s3://ai-mip/UMD-PARETO/MD-1p5/<exp>/<member>/Amon/zg/...`.

### ERA5 (observations sibling catalog)

- Open the sibling catalog at `s3://ai-mip/catalog/observations/catalog.yaml`.
- Each entry is one NetCDF (no merge). Keys are `<frequency>_<variable_id>`, with `_1` / `_2` suffixes when ERA5 publishes the same variable at multiple resolutions (e.g. `mon_tas` and `mon_tas_1` for native vs 1°).
- Anonymous s3fs access; no kerchunk/icechunk involved.

### GPCP-SG (observations sibling catalog)

- Single-variable observational reference, also under `s3://ai-mip/catalog/observations/catalog.yaml`.

---

## Provenance attrs

Every persisted store carries `aimip_*` global attributes. Inspect them before relying on a store:

```python
ds.attrs['aimip_store_key']             # canonical CMIP6 path
ds.attrs['aimip_build_timestamp']       # ISO 8601 UTC
ds.attrs['aimip_source_files_count']    # how many raw NetCDFs were merged
ds.attrs['aimip_dropped_variables']     # comma-separated; '' if none
ds.attrs['aimip_loaded_variables']      # vars stored as real zarr (not virtual) — '' if all virtual
ds.attrs['aimip_virtualizarr_version']  # build-time package versions
ds.attrs['aimip_icechunk_version']
ds.attrs['aimip_catalog_version']
```

`aimip_dropped_variables` is the one to check most often: any non-empty value means at least one variable from the source group was excluded from this Dataset to make `xr.merge` succeed across heterogeneous variables (see the per-model notes above).

---

## Troubleshooting

**`InvalidBucketName` from S3 layer.** You forgot `force_path_style=True`. The DKRZ endpoint is MinIO/Ceph; virtual-host-style addressing fails.

**`Reference-FS's target filesystem must have same value of asynchronous`** when reading kerchunk JSON. The required pattern is `target_options` *without* `asynchronous` (sync read of the JSON sidecar) plus `remote_options` *with* `asynchronous=True` (async chunk fetches). Setting both to sync hits this error; setting both to async hits `RuntimeError: Loop is not running` from a plain script.

**`RuntimeError: Loop is not running`** when reading kerchunk JSON. You set `asynchronous=True` on `target_options` or at the top level of `storage_options`. Remove those — only `remote_options.asynchronous` should be `True`.

**Missing chunk / "chunk not found" on first read of an icechunk store.** Forgot `authorize_virtual_chunk_access={"s3://ai-mip/": None}` at `Repository.open()` time. The error appears at first read, not at open.

**`ZarrUserWarning: Numcodecs codecs are not in the Zarr version 3 specification`.** Cosmetic — comes from chunked compression codecs that pre-date the zarr v3 spec freeze. Reads work; safe to filter:
```python
import warnings
warnings.filterwarnings("ignore", message="Numcodecs codecs are not in")
```

**One variable I want is missing from the merged Dataset.** Check `ds.attrs['aimip_dropped_variables']`. If it's listed there, the catalog excluded it because of a dim-size conflict during cross-variable merge (see per-model notes). The raw NetCDF files still exist on `s3://ai-mip/` at the canonical CMIP6 DRS path; open them directly with `xarray.open_dataset` over s3fs.

**A variable feels slow to slice on `time`.** Some source NetCDFs use HDF5 *contiguous* storage (no internal chunking) — virtualizarr surfaces them as one virtual chunk per variable per file. Slicing one timestep fetches the whole variable. Cost is bandwidth, not correctness. The catalog does not rewrite source data.

**A whole variable comes back as a numpy array, not dask, even though the store is large.** That variable is in `ds.attrs['aimip_loaded_variables']` — it's stored as real zarr chunks rather than virtual references (a workaround for a current zarr limitation around variable-length chunks). Same `xarray` API, slightly larger storage cost; will revert to virtual when the underlying zarr feature stabilises.
