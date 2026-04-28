# Known limitations

Things you should know before relying on the AIMIP virtual catalog.

## Contiguous HDF5 chunking forces full-array reads

Many AIMIP source NetCDFs are written with HDF5 `contiguous` storage (no internal chunking). VirtualiZarr surfaces them as-is — a single virtual chunk per variable per file. Practical consequence: if you slice one timestep of a 555-timestep variable from such a file, the entire variable is fetched from S3.

We don't rewrite the data (raw archive is sacred), and the per-store provenance attrs let you tell at a glance: variables with `chunks=contiguous` in the underlying NetCDF will appear as 1-chunk virtual arrays. Cost is bandwidth, not correctness.

## ZEP003 (variable-length chunks) and the load+rechunk retry

**The problem.** Providers whose multi-file `day` data has files of
differing time extents (e.g. one ~15-month spin-up + per-year files of
365/366 days) hit a hard zarr-python limitation: virtual chunks have
different shapes along the concat axis, but the zarr spec requires all
chunks to be the same size. [ZEP003 (Variable-Length Chunks)](https://zarr.dev/zeps/draft/ZEP0003.html)
is the spec change that would relax this; not yet stable in zarr-python.

Affected on the live mirror (verified 2026-04-27):
- **Ai2 `day`** (60 stores): contiguous HDF5 storage + variable file lengths
- **Google `day`** (most of 60 stores): chunk-time=12 doesn't divide
  457/365/366 evenly, so the last chunk in each file is a different size
- **ArchesWeather Gen-V2 `aimip-era5-p2k` `day`** (1 store): plus a
  separate `xr.merge` time-coord mismatch

`Amon` groups are unaffected (one file per variable, no concat). DLESyM
`day` succeeds (each variable has only one file). ArchesWeather V2 / Gen
`day` succeeds because internal chunks are size-1 along time (uniform
across files).

**The fix (Phase 2C, automatic).** `build_virtual_group` catches the
"inconsistent chunk shapes" error per-variable and **retries with the
data variable promoted to `loadable_variables`** -- VirtualiZarr's own
[FAQ-recommended workaround](https://virtualizarr.readthedocs.io/en/stable/faq.html).
The variable is read into memory (or dask), `xr.concat` succeeds, and
the persist step writes that variable as **real zarr chunks** rather
than virtual references. Other variables in the same group remain
virtual.

Each store records which variables were promoted in the
`aimip_loaded_variables` global attribute. `aimip_dropped_variables`
records anything that failed both the virtual and load+rechunk attempts.

**Cost.** The promoted variables are no longer zero-copy:

- icechunk store grows by roughly the raw size of the loaded variables
  (zstd-compressed). Measured on Ai2 `day / r1i1p1f1 / gn`: 7.2 GB store
  vs 8.3 GB raw — actually smaller because zstd compresses better than
  HDF5's default. Build time ~55 s for 11 variables x 2 files.
- **The kerchunk JSON sidecar is skipped entirely** for any group where
  even one variable was loaded. Reason: `to_kerchunk(format="json")`
  base64-inlines the loaded data and forces in-memory materialisation
  (~32 GB RSS spike on Ai2 day). Output would be ~11 GB, ~1.4x raw,
  and produces no meaningful "stock-tools" benefit since the data is
  no longer virtual anyway. Consumers of ZEP003-affected groups need
  the icechunk leaf (`<grid>_icechunk`), which means
  `pip install aimip-intake-icechunk`.
- `emit_tree` checks `<group>.json` file existence and skips the
  kerchunk leaf in the YAML for groups that don't have one. Catalog
  navigation: ZEP003-affected groups expose only `<grid>_icechunk`,
  not `<grid>`.

Across the affected ~53 groups, icechunk-side cost is roughly
50-100 GB of (newly-zstd-compressed) data. Build time per affected
group: ~1 minute.

**When ZEP003 lands** (or affected providers republish with proper
uniform chunks), the retry path stops triggering on the next `--resume`
run; affected groups go back to fully-virtual references and the
kerchunk JSON leaf reappears for them. No code change needed.

## Cross-variable dim-size heterogeneity → minority variables dropped

Within one CMIP6-style group `(provider, source_id, experiment, member, table, grid, version)` some providers ship variables with conflicting dim sizes:

- **DLESyM Amon/day**: `pr` covers a shorter time range than the other variables (one fewer source file). After per-variable concat: `pr` time=555 vs others time=1050.
- **UMD-PARETO Amon**: `zg` is published at a single pressure level (500 hPa, plev=1) while `hus`/`ta`/`ua`/`va` are 7-level (plev=7).
- **ArchesWeather Gen-V2 day**: `vas` has a different time extent than the rest of the group.

`xr.merge` cannot reconcile same-named dim with disagreeing sizes (`join="override"` only tolerates float-precision drift in coord *values*; size mismatches raise `AlignmentError`). To preserve "one icechunk store per CMIP6 group" semantics, `build.build_virtual_group` runs a conflict resolver before the merge: for each conflicting dim, it picks the size held by the most variables (tiebreak: larger size — preserves more data) and drops the minority. Dropped variable names are recorded in the `aimip_dropped_variables` global attr.

Net effect on the affected groups: DLESyM drops `pr` and `ta`, UMD-PARETO Amon drops `zg`, ArchesWeather Gen-V2 day drops `vas`. The dropped data still exists as raw NetCDF on the mirror — only the unified store excludes it. A future improvement would be to publish dropped variables as a sibling store, but the current catalog does not.

## No cross-grid concatenation

Heterogeneous grids inside one model (e.g. NVIDIA cBottle's unstructured `i` axis vs. Ai2's regular `(lat, lon)` vs. DLESyM's healpix-like `face/height/width`) are kept in separate stores. There is no global "all data on one common grid" view; the store granularity ends at `grid_label`.

## ArchesWeather V2 has no version segment

Path layout is `ArchesWeather/ArchesWeather-V2/<exp>/<variant>/<table>/<var>/<grid>/<file>.nc` — eight segments, no `vYYYYMMDD` between `<grid>` and `<file>` like all other providers have. Catalog encodes this as `version="vNoversion"`. Visible in leaf metadata; no functional impact.

## ArchesWeatherGen-V2 nested experiments → compound experiment_id

ArchesWeatherGen-V2 has 4 top-level "experiment-like" directories. Three are normal (`aimip`, `aimip-p2k`, `aimip-p4k`), but `aimip-era5/` contains a *nested* sub-experiment dir: `aimip-era5/aimip-p2k/<variant>/...` — i.e. a 9-segment layout, unique to this model (13 files affected as of 2026-04-27).

The catalog encodes these as a compound `experiment_id`:

| Path | Catalog `experiment_id` |
|---|---|
| `aimip-era5/aimip-p2k/...` | `aimip-era5-p2k` |
| `aimip-era5/aimip-p4k/...` | `aimip-era5-p4k` (if added later) |
| `aimip-era5/aimip/...`     | `aimip-era5` (if added later) |

This keeps all 13 files in scope without introducing a CMIP6 `sub_experiment_id` axis (which would cascade through the StoreKey, YAML tree depth, and intake navigation).

## Multi-version files are deduplicated; latest wins

Some providers — notably Google (NeuralGCM + NeuralGCM-HRD) — republish files under a newer `vYYYYMMDD` stamp without removing the older version. As of 2026-04-27, the local mirror has 390 chunk-level duplicates across 29 stores.

`group_by_store` runs `dedupe_latest_version` by default. The "latest" rule:

- A real `vYYYYMMDD` always beats `vNoversion` placeholders.
- Among real versions, lexicographic order = chronological.

**Implication:** the same `(institution, source, exp, variant, table, grid)` group's file list can change over time without any new data appearing — just an older copy being superseded by a newer copy. The `--resume` mtime check picks this up automatically.

## `aimip-2k` / `aimip-4k` get normalized to `aimip-p2k` / `aimip-p4k`

UMD-PARETO uses `aimip-2k` and `aimip-4k` in their on-disk paths (other providers use `aimip-p2k` / `aimip-p4k`). The catalog's `experiment_id` is the canonical `aimip-p{2,4}k` form. **The raw S3 paths are unchanged** — only the catalog-side facets and YAML hierarchy paths show the normalized name.

If you're cross-referencing AIMIP raw paths against the catalog, expect the normalization on the UMD-PARETO branch only.

## NVIDIA path cruft is stripped catalog-side

NVIDIA's raw paths look like `NVIDIA/CMIP6/AIMIP/NVIDIA/cBottle-1-3/...` — three redundant segments before the actual `source_id`. The catalog's `institution_id` is `NVIDIA` (path[0]) and `source_id` is `cBottle-1-3` (path[4]); the cruft is silently dropped from the catalog hierarchy.

## DLESyM source dir doubled

`DLESyM/DLESyM/<exp>/...`. Catalog uses `institution_id="DLESyM"` and `source_id="DLESyM"`; the doubling is preserved at the StoreKey level (deliberately, since both raw segments do say "DLESyM") and produces clean YAML paths.

## `crs` and other 0-d scalars are missing from the kerchunk leaf

CMIP6 files often include the scalar grid_mapping variable `crs` (zero dimensions). Kerchunk parquet **and the dict format underlying our JSON sidecar** can serialize it, but kerchunk's PARQUET writer drops it. This catalog uses JSON, which keeps `crs` — but if you ever switch the kerchunk leaf to parquet, expect scalars to be missing. Grid-mapping info typically also lives in data-var attrs (`grid_mapping_name`).

## Why kerchunk JSON, not parquet?

The brainstorm and initial plan called for kerchunk **parquet** — smaller (5×) and column-store-friendly. In practice, kerchunk parquet doesn't work end-to-end in this version stack (kerchunk 0.2.10, fastparquet 2025.12.0, fsspec/s3fs 2026.3.0, NumPy 2.4.3):

1. **Write side:** `vds.vz.to_kerchunk(format="parquet")` defaults to fastparquet, which raises `ValueError: Unable to avoid copy while creating an array as requested.` on NumPy 2.x. Workaround: drive `LazyReferenceMapper.create(engine="pyarrow")` directly.
2. **Read side:** even after the pyarrow workaround, reads fail. `engine="kerchunk"` raises `TypeError: argument of type 'numpy.float64' is not iterable`. The `reference://` URL pattern hits async/sync mismatches between local-file (sync) and s3-chunk (async) filesystems. Forcing `asynchronous=True` everywhere gets past `open` but value fetches still raise `TypeError: object of type 'numpy.float64' has no len()`.

Kerchunk JSON works end-to-end with a **target-sync, remote-async** combination: `target_options` (the JSON sidecar read) is plain `{anon, endpoint_url}`; `remote_options` (the chunk fetches) gets `asynchronous=True`; the top-level `storage_options` does NOT set `asynchronous`. Setting `asynchronous=True` on the target or at the top level works in Jupyter but raises `RuntimeError: Loop is not running` from a plain Python script — which is what end users actually run.

~3 MiB per store × 239 stores ≈ ~760 MiB of metadata for the AI catalog — manageable. If a future kerchunk/fastparquet release fixes the parquet path, switching is one helper-function change in `aimip_catalog.build`.

The build env keeps `fastparquet` installed in case anyone wants to revisit; harmless when unused.

## S3 sync inconsistency window

The post-completion publish step (`mc mirror --remove`) deletes stale catalog files before adding the new ones; clients reading the catalog during that window can hit half-deleted leaves. Acceptable for v1's small audience. A future enhancement would dual-publish to a versioned prefix (`s3://ai-mip/catalog/v2026-04-27/...`) and atomically swap a `latest` symlink/redirect.

## No surgical incremental updates yet

`aimip-build --resume` rebuilds **the whole group** when any source file in it has a newer `mtime` than the last build's `t_end`. For a 100-file `day` group with one new yearly file added, this rewrites the entire icechunk repo and parquet sidecar.

The cost is "rerun for that group" — typically seconds to minutes, not hours. A Phase 2 enhancement could open the existing icechunk repo and append-only commit just the new chunks (icechunk's transactional model supports this), preserving full time-travel history of catalog changes.

## Update workflow

When new source data lands in `s3://ai-mip/`:

```bash
# 1. Refresh the local mirror (mtimes propagate)
mc mirror s3://ai-mip/ /work/ab0995/a270088/AIMIP/minio_copy/ai-mip/ --overwrite

# 2. Rebuild only changed/new groups (--resume skips unchanged)
aimip-build --scope ai --resume
aimip-build --scope reference

# 3. Re-emit YAMLs with production URLs (cheap, no rebuild)
aimip-build --scope ai --emit-only --store-url-root s3://ai-mip/catalog
aimip-build --scope reference --store-url-root s3://ai-mip

# 4. Sync the catalog back to S3 (briefly inconsistent window during --remove)
mc mirror /work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog/ s3://ai-mip/catalog/ --remove
```

The full archive build (cold, no resume) is bounded by S3 metadata reads; budget several hours for ~239 stores. With `--resume` after a refresh, only changed groups get rebuilt — usually minutes total.

## MPI-M is excluded

`MPI-M/MPI-ESM1-2-LR` (50 files, conventional CMIP6 amip submission) is *not* an AIMIP submission and is excluded from both catalogs.
