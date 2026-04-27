# AIMIP VirtualiZarr Catalog (Phase 1)

## Overview

Build a per-`(source_id, experiment_id, variant_label, table_id, grid_label)` virtual catalog of the AIMIP S3 archive (`s3://ai-mip/`, endpoint `https://s3.eu-dkrz-1.dkrz.cloud`, anonymous read) using **VirtualiZarr** as the metadata layer. Each store group is persisted in **two formats** so consumers can choose:

- **Kerchunk JSON** (default leaf) — read with stock `xarray` via the `reference://` URL pattern; no aimip-specific install required. (Originally planned as kerchunk parquet for size, but parquet hit numpy-2.x and reader bugs in this version stack — see Task 5 notes.)
- **Icechunk** (alternate leaf) — read via a small custom `IcechunkSource` intake driver; native Zarr v3, transactional.

Catalog access via classic Intake hierarchical YAMLs. The default leaf at each grid is the kerchunk parquet; the alternate `<grid>_icechunk` leaf next to it points at the icechunk repo:

```python
import intake
cat = intake.open_catalog(".../catalog/CMIP6/catalog.yaml")
# Default: kerchunk parquet, no custom driver needed
ds  = cat['CMIP6']['AIMIP']['NVIDIA']['cBottle-1-3']['aimip-p2k']['r1i1p1f1']['Amon']['gn'].to_dask()
# Alternate: icechunk (requires `pip install aimip-intake-icechunk` after Phase 2 split)
ds_ick = cat['CMIP6']['AIMIP']['NVIDIA']['cBottle-1-3']['aimip-p2k']['r1i1p1f1']['Amon']['gn_icechunk'].to_dask()
```

In both formats, data variables are virtual references to the raw NetCDFs on S3 (zero-copy) and coordinate/bounds variables are baked in for fast metadata access.

Two catalog roots:
- **AI catalog** (~3833 source NetCDFs → ~239 store groups, dual-format): the AI-MIP model providers.
- **Reference catalog** (~39 source NetCDFs → ~39 stores or stock NetCDF entries): ERA5 + GPCP-SG observations, sibling root.

The raw S3 archive is read-only / sacred. **All naming/path standardisation lives in the catalog only**, never in the source files.

Two future phases (out of scope here):
- **Phase 2A:** split `aimip_catalog.intake_icechunk` into a standalone PyPI/conda-forge package `aimip-intake-icechunk` so consumers wanting the icechunk leaves can install only the driver, not the build-side machinery. The driver module is already self-contained (only depends on `icechunk`, `xarray`, `intake`).
- **Phase 2B:** generate a STAC catalog from the same on-disk tree.

## Context (from discovery)

**Working dir:** `/home/a/a270088/PYTHON/aimip-data` (currently empty, will be `git init`'d in Task 1).

**Catalog destination (v1):** `/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog/` — generate locally first; sync to `s3://ai-mip/catalog/` post-completion using a scoped write key restricted to the `catalog/` prefix.

**Source archive layout (per-provider, from local mirror scan 2026-04-27):**

| provider | source_id(s) | experiments | members | tables | path peculiarity |
|---|---|---|---|---|---|
| Ai2 | `ACE2-1-ERA5` (dir) / `ACE2-ERA5` (filename) | aimip / aimip-p2k / aimip-p4k | r1–r5 | Amon, day | dir vs filename name mismatch |
| ArchesWeather | `ArchesWeather-V2`, `ArchesWeatherGen-V2` | aimip-p2k/p4k (V2); aimip-era5/p2k/p4k (Gen) | r1–r5 | Amon, day | no `version` segment |
| DLESyM | `DLESyM` | aimip / p2k / p4k | r1–r5 | Amon, day | source dir doubled (`DLESyM/DLESyM/`) |
| Google | `NeuralGCM`, `NeuralGCM-HRD` | aimip / p2k / p4k | r1–r5 | Amon, day | clean |
| NVIDIA | `cBottle-1-3` | aimip / p2k / p4k | r1i1p[1-5]f1 | Amon, day | path cruft `NVIDIA/CMIP6/AIMIP/NVIDIA/`; physics variants |
| UMD-PARETO | `MD-1p5` | aimip / **aimip-2k** / **aimip-4k** | r1–r5 | Amon | uses `2k`/`4k` instead of `p2k`/`p4k` |
| ERA5 | – | – | – | – | flat dirs `ERA5/{mon,mon_1deg,day_1deg}/` ad-hoc filenames |
| GPCP-SG | – | – | – | – | one obs file flat |

**Excluded:** `MPI-M/MPI-ESM1-2-LR` (reference CMIP6 model, not an AIMIP submission).

**Canonical CMIP6 DRS facets (verified against `/pool/data/CMIP6/data/CMIP/MIROC/MIROC-ES2H/historical/r1i1p4f2/Amon/...`):**
`mip_era / activity_id / institution_id / source_id / experiment_id / variant_label / table_id / variable_id / grid_label / version / file.nc`

**Normalisation rules** (catalog-only):
- `aimip-2k → aimip-p2k`, `aimip-4k → aimip-p4k` (UMD-PARETO).
- `source_id` cleaned: `cBottle-1-3` (not `CMIP6`); `ACE2-1-ERA5` (use dir form); strip doubled segment in DLESyM.
- `institution_id` = the AIMIP "provider" directory name.
- `frequency` is **not** a path facet; derive when needed (`Amon`→`mon`, `day`→`day`).

**Heterogeneous grids stay in their own stores:** regular `lat/lon` (most), `face/height/width` (DLESyM healpix), unstructured `i` axis (NVIDIA cBottle), `model_layer` extra dim (Ai2). No cross-grid concat ever.

**Chunking gotcha:** many files use HDF5 `contiguous` chunking — partial reads pull whole arrays. VirtualiZarr surfaces them as-is; no rewriting. README must call this out.

**Tooling discovered:**
- `mamba` 1.1.0 at `/work/ab0995/a270088/mambaforge` — activate via `source /work/ab0995/a270088/mambaforge/etc/profile.d/conda.sh`.
- No prebuilt icechunk↔intake driver found (web search 2026-04-27); plan assumes we write a small `IcechunkSource` (~30 lines) and re-checks at implementation time.

## Development Approach

- **Testing approach: pragmatic with regression tests.** Unit tests for the testable surfaces (facet normalization, scanner grouping, IcechunkSource round-trip, YAML emitter); end-to-end smoke test for one POC store opened through the full classic-intake hierarchy. **Skip tests** for one-shot setup tasks (env creation, README writing, batch runs) where they'd add noise without catching real defects.
- Complete each task fully before moving on; each task is independently runnable/testable.
- **Critical: regression tests for facet normalization are required** — these encode the source-of-truth mapping from messy raw paths to canonical facets and must not silently regress.
- **Critical: all tests must pass before starting next task.**
- Each task may add tasks discovered mid-flight (`➕`) or blockers (`⚠️`).
- Update this plan file when scope shifts.

## Testing Strategy

- **Unit tests:** required for every code-bearing task (`facets`, `scan`, `build`, `intake_icechunk`, `yaml_tree`). Cover both the success path and the messy-input cases that motivated the module (e.g. NVIDIA cruft, DLESyM doubling, `aimip-2k` normalisation).
- **Integration / smoke test:** one end-to-end test that walks one POC group through `scan → build_one_store → emit YAML → intake.open_catalog → cat[...].to_dask()` and checks values match a direct NetCDF read.
- **No e2e UI tests** — this project has no UI.
- **Test runner:** `pytest`. Tests live under `tests/`. Default fast suite: `mamba run -n aimip-virt pytest -q`. Full suite (includes mirror walks): `mamba run -n aimip-virt pytest -q --runslow`.
- **Slow-test discipline:** any test that walks the full local mirror (~3833 files) or builds an icechunk store from real data is marked `@pytest.mark.slow` and excluded by default. Implement the `--runslow` flag in `tests/conftest.py` (standard pytest pattern). Goal: default `pytest -q` finishes in <30 s; full `--runslow` is the pre-commit gate.
- **Shared POC fixture:** `tests/conftest.py` exposes a session-scoped `poc_store` fixture that runs `build_one_store` once on the cBottle-1-3/aimip/r1i1p1f1/Amon/gn group and yields the icechunk store path. Tasks 5, 6, and 8's tests all reuse it so they're asserting against the same baseline.
- **Fixtures:** point at the local mirror `/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/`. Tests that need a "tiny" group should use the smallest real group (e.g. one variable, one Amon file) rather than synthetic data — keeps the tests honest about real file layouts.

## Progress Tracking

- Mark completed items with `[x]` immediately when done.
- New tasks discovered: prefix with `➕`.
- Blockers: prefix with `⚠️`.
- Update plan if implementation deviates from original scope.

## What Goes Where

- **Implementation Steps** (`[ ]` checkboxes): tasks completable inside this repo — code, tests, env file, YAML emitters, README updates.
- **Post-Completion** (no checkboxes): the actual full-archive build run (~hours), the S3 sync, manual smoke test from a fresh shell.

## Implementation Steps

### Task 1: Bootstrap repo, .gitignore, package skeleton

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/.gitignore`
- Create: `/home/a/a270088/PYTHON/aimip-data/README.md` (one-paragraph stub; full README is Task 11)
- Create: `/home/a/a270088/PYTHON/aimip-data/pyproject.toml` (minimal — declares `aimip_catalog` as installable package so the IcechunkSource driver can be imported by intake YAMLs as `driver: aimip_catalog.intake_icechunk.IcechunkSource`)
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/__init__.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/__init__.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/conftest.py` (defines `MIRROR_ROOT` fixture pointing at `/work/.../minio_copy/ai-mip/`)

- [x] `cd /home/a/a270088/PYTHON/aimip-data && git init -b main`
- [x] write `.gitignore` with one pattern per line: `.ipynb_checkpoints/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `notebooks/scratch/` (NOT `notebooks/` — POC notebooks are committed with cleared outputs), `dist/`, `*.egg-info/`, `.venv/`, `/tmp/aimip_poc/`, `.claude/settings.local.json`. The catalog output dir lives at `/work/.../catalog/`, outside this repo, so no exclusion needed.
- [x] write `pyproject.toml` declaring package `aimip_catalog` with src layout, build-backend `setuptools`, and a console_script stub for `aimip-build` (script wired in Task 9). Also registers the `slow` pytest marker for the `--runslow` flag from `conftest.py`.
- [x] write a one-paragraph `README.md` linking to this plan
- [x] verify package importable: `python -c "import aimip_catalog"` (verified during Task 2 smoke test → `0.1.0.dev0`)
- [x] no tests required for this task

### Task 2: Fresh mamba env `aimip-virt` with pinned deps

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/environment.yml`

- [x] write `environment.yml` with name `aimip-virt`, `python=3.12`, channel `conda-forge`. Packages: `virtualizarr`, `icechunk`, `kerchunk`, `zarr>=3`, `xarray`, `dask`, `numpy`, `s3fs`, `fsspec`, `aiohttp`, `h5py`, `h5netcdf`, `netCDF4`, `intake>=2`, `intake-xarray`, `pyyaml`, `tqdm`, `pytest`, `jupyterlab`, `ipykernel`, `pip`. No `pip:` section needed — everything resolved on conda-forge.
- [x] resolve and create env: `mamba env create -f environment.yml` — solver succeeded, 295 packages, no pin relaxation needed. Resolved versions: virtualizarr 2.6.0, icechunk 2.0.3, kerchunk 0.2.10, xarray 2026.4.0, zarr 3.1.6, intake 2.0.9, intake_xarray 2.0.0, h5py 3.16.0, netCDF4 1.7.4, s3fs 2026.3.0, dask 2026.3.0, numpy 2.4.3.
- [x] editable-install the package: `mamba run -n aimip-virt pip install -e .`
- [x] smoke test: imports of all 16 key packages succeeded; `aimip_catalog.__version__ == '0.1.0.dev0'`.
- [x] register kernel: `mamba run -n aimip-virt python -m ipykernel install --user --name aimip-virt --display-name 'aimip-virt'` → installed at `~/.local/share/jupyter/kernels/aimip-virt`.
- [x] note: if Task 6's prebuilt-driver search finds something, add it to `environment.yml` and run `mamba env update -f environment.yml -n aimip-virt` (Task 6 confirmed no prebuilt exists; we ship our own ~130-line driver and queued the standalone PyPI split as Phase 2A)
- [x] no tests required for this task

### Task 3: Facet parser & normalizer (`aimip_catalog.facets`)

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/facets.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/test_facets.py`

- [x] in `facets.py`, define `@dataclass Facets` with fields `mip_era, activity_id, institution_id, source_id, experiment_id, variant_label, table_id, variable_id, grid_label, version, time_range, raw_path`. Frozen dataclass so it's hashable.
- [x] implement `parse_aimip_path(path: str | Path) -> Facets | None` that handles all 7 AI provider layouts (Ai2 / ArchesWeather V2 / ArchesWeather Gen-V2 / DLESyM / Google / NVIDIA / UMD-PARETO). Accepts absolute mirror paths, `s3://ai-mip/...` URLs, and relative paths. Returns `None` for paths outside the AI catalog scope (e.g. ERA5, GPCP-SG, MPI-M, README files).
- [x] implement `parse_reference_path(path) -> ReferenceFacets | None` for the flat ERA5/GPCP layout (fields: `source_id, frequency, variable_id, version, time_range, raw_path`). Handles three sub-layouts (`ERA5/mon`, `ERA5/mon_1deg`, `ERA5/day_1deg`) plus the GPCP-SG `OBS_*` filename pattern.
- [x] implement normalisation rules: `aimip-{2,4}k → aimip-p{2,4}k`; strip cruft `NVIDIA/CMIP6/AIMIP/NVIDIA/` → `cBottle-1-3`; collapse `DLESyM/DLESyM` → `DLESyM`; map ArchesWeather files lacking version segment to `version="vNoversion"` (do **not** skip — surface in `known_limitations.md`).
- [x] ➕ **Discovered during testing:** ArchesWeatherGen-V2 has a unique nested-experiment layout `ArchesWeather/ArchesWeatherGen-V2/aimip-era5/<inner-exp>/<member>/...` (only 13 files). Collapsed to compound `experiment_id="aimip-era5-p2k"` so we don't lose the data and don't need a new sub_experiment_id facet. Document in `known_limitations.md`.
- [x] implement `to_s3_url(local_path: Path) -> str` that rewrites `/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/...` → `s3://ai-mip/...`. Idempotent on s3 URLs; rejects relative paths and paths outside the mirror with `ValueError`.
- [x] write tests in `test_facets.py` with one parametrized case per provider (12 AI + 3 reference), exclusion tests (MPI-M, ERA5, GPCP, README, bucket-root), `to_s3_url` round-trip tests, and frozen/hashable assertions. **35 tests, all pass.**
- [x] write `to_s3_url` tests for: under-mirror path, file at root, idempotent on already-`s3://` URLs, trailing-slash handling, Path-object input, rejection of paths outside the mirror, rejection of relative paths.
- [x] run `pytest tests/test_facets.py -q` — passed (35/35). Live mirror scan: **3833 AI + 39 reference + 50 MPI-M-excluded = 3922 total files**, no other unparsed cases.

### Task 4: Mirror scanner & group builder (`aimip_catalog.scan`)

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/scan.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/test_scan.py`

- [x] in `scan.py`, implement `scan_mirror(root: Path, parser=parse_aimip_path, pattern="**/*.nc") -> list[Facets]` that walks `root` matching `pattern`, parses each file via the supplied parser, dropping `None`s. Skips directories whose names happen to match the glob (defensive).
- [x] implement `StoreKey` as a `NamedTuple(institution_id, source_id, experiment_id, variant_label, table_id, grid_label)` with an `as_path()` helper that renders forward-slash-joined.
- [x] implement `group_by_store(facets, *, dedupe=True)` returning `dict[StoreKey, list[Facets]]`. Within each group, sort by `(variable_id, time_range_start)` for deterministic processing. Results returned in sorted-StoreKey order for deterministic YAML emission.
- [x] ➕ **Discovered during testing**: 390 chunk-level duplicates exist on the mirror because some providers (mostly Google) republished files under newer `vYYYYMMDD` stamps without removing the older versions. Implemented `dedupe_latest_version(facets) -> (kept, dropped)` and `_version_rank()` (real `vYYYYMMDD` beats `vNoversion`). `group_by_store` runs dedupe by default; pass `dedupe=False` to keep raw input for diagnostic use with `find_duplicate_chunks`. Document in `known_limitations.md`.
- [x] implement `summarise_groups(groups) -> dict` returning per-`institution_id` `{stores, files}` counts plus a `__total__` row.
- [x] implement `find_duplicate_chunks(facets) -> dict[StoreKey, list[(var, time_range, [paths])]]` — operates on raw facets (pre-dedupe) so it can report which files would be dropped.
- [x] write fast unit tests with synthetic Facets covering: StoreKey hashing/sorting, group_by_store bucketing, sorted-key output, summarise_groups counts, dedupe (latest wins, real beats vNoversion, all-vNoversion no-op), `dedupe=False` keeps raw, find_duplicate_chunks operates on raw input, scan_mirror drops Nones, scan_mirror skips fake-`.nc` directories.
- [x] write slow live-mirror tests (`@pytest.mark.slow`): expected 6-institution set; total stores in 200–320; every group has ≥1 file; pre-dedupe duplicates exist (sanity: real data shape) → post-dedupe none; reference scanner finds ERA5 + GPCP-SG; only MPI-M files unparsed.
- [x] run `pytest --runslow -q` — passed (54/54 in 41 s). Live mirror result: **AI catalog = 239 stores / 3399 unique chunks** (raw 3833 → 434 older-version duplicates dropped). Per-institution: Ai2 60, ArchesWeather 60 (V2+Gen-V2), DLESyM 30, Google 60 (NeuralGCM + HRD), NVIDIA 14 (sparse — many physics-variant × experiment combos missing), UMD-PARETO 15. Reference: 39 files (38 ERA5 + 1 GPCP-SG).

### Task 5: Single-group builder + URL substitution (`aimip_catalog.build`)

The biggest unknown in the plan is buried here: can VirtualiZarr emit references pointing at `s3://...` URLs while we read metadata from the local mirror? Resolve this **first**, before building anything else, with an explicit decision gate.

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/build.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/test_build.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/notebooks/poc_single_store.ipynb` (committed with cleared outputs)

**Step 5a — URL-substitution spike (do this first):**
- [x] in a scratch script or notebook cell, try the three approaches on **one sample file** (`/work/.../NVIDIA/.../cBottle-1-3/aimip/r1i1p4f1/Amon/clivi/gn/v20260323/clivi_Amon_*.nc`) in priority order. **Approach (a) worked on first try** with one wrinkle: the DKRZ endpoint is MinIO/Ceph-style so both the obstore `S3Store` (build) and the icechunk `VirtualChunkContainer` (read) need `force_path_style=True`. No other approach explored — (a) is sufficient.
- [x] confirm by re-opening the persisted store and checking the chunk manifest contains `s3://ai-mip/...` URLs. **Result: 555/555 chunks of the cBottle clivi Amon file are s3-prefixed.** End-to-end value match: `clivi[0,0]` raw NetCDF read = virtual icechunk read = `0.0348613...`. Store size: 305.8 KiB vs source NetCDF 95.1 MiB (0.314% — proof of virtualness).
- [x] **decision gate:** approach (a) succeeded; proceed to Step 5b.
- [x] documented the chosen approach as a docstring at the top of `build.py`.

**Step 5b — build module (only if 5a succeeded):**
- [x] implement `coords_to_load(file_path, data_variable) -> list[str]` — opens the source file's headers via `xarray.open_dataset(..., chunks={}, decode_cf=False, engine="h5netcdf")` and returns every variable name except the named `data_variable`. AIMIP files follow the CMIP6 one-data-var-per-file convention, so this is a clean rule. (Switched away from the "coords + *_bnds" auto-detect because the data-var-only-virtual rule is simpler and matches what we actually need.)
- [x] implement `build_virtual_group(files) -> (xr.Dataset, dropped_variables)`:
  - group by `variable_id`
  - per variable: open virtual datasets from `s3://ai-mip/...` via `open_virtual_dataset(url=..., registry=..., parser=HDFParser(), loadable_variables=coords_to_load(...))`. Log + skip individual file failures (corrupt/missing).
  - per variable: if all files fail, drop the variable and append to `dropped_variables`.
  - per variable: `xr.concat(..., dim="time", coords="minimal", compat="override")` for multi-file; pass-through for single-file.
  - cross-variable: `xr.merge(..., compat="override", join="exact")`.
  - returns `(merged_dataset, dropped_variables)`.
- [x] anonymous-only S3 build reads: `_assert_anonymous_env()` warns loudly if `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_SESSION_TOKEN` are set. `S3Store(skip_signature=True)` for the obstore registry.
- [x] provenance attrs set by `build_virtual_group` before persist: `aimip_build_timestamp`, `aimip_source_files_count`, `aimip_dropped_variables`, `aimip_virtualizarr_version`, `aimip_icechunk_version`, `aimip_catalog_version`. `aimip_store_key` set by `build_one_store`.
- [x] implement `persist_to_icechunk(vds, dest, *, commit_msg, branch="main")` — create-or-open icechunk repo with the configured `VirtualChunkContainer` (`s3://ai-mip/`, anonymous, path-style); writable session; `vds.vz.to_icechunk(session.store)`; commit. `VIRTUAL_AUTH = {"s3://ai-mip/": None}` (anonymous read auth) used at both create and open time.
- [x] implement `open_icechunk_dataset(dest, *, branch="main")` — convenience for tests + Task 6's IcechunkSource.
- [x] implement `build_one_store(store_key, files, dest_root, *, kerchunk_debug=False) -> Path` — composes everything; sets `aimip_store_key` attr; optionally calls `dump_kerchunk_sidecar`.
- [x] implement `dump_kerchunk_sidecar(vds, dest_dir) -> Path` using `vds.vz.to_kerchunk(filepath=..., format="json")` (note: VirtualiZarr 2.6 method is `to_kerchunk`, not `to_kerchunk_json`).
- [x] ➕ **Dual-format pivot (added during Task 6):** emit a stock-tools-compatible sidecar for every group alongside the icechunk repo. Implemented `persist_to_kerchunk_json(vds, dest)`; `build_one_store(..., formats=("icechunk", "json"))` writes both by default. Layout: `<dest_root>/<institution>/.../<table>/<grid>/` (icechunk repo) and `<dest_root>/<institution>/.../<table>/<grid>.json` (kerchunk JSON sidecar) — same parent dir, distinguished by `.json` suffix.
- [x] **Format pivot rationale (parquet → JSON):** initial plan was kerchunk *parquet* for size; in practice we hit two ecosystem bugs:
  1. `fastparquet 2025.12.0` (kerchunk's default writer) is broken on `numpy 2.x`: `ValueError: Unable to avoid copy while creating an array as requested.` Worked around by using `LazyReferenceMapper(engine="pyarrow")` directly (writes succeed, scalars dropped manually).
  2. Reading the parquet then fails: `engine="kerchunk"` raises `TypeError: argument of type 'numpy.float64' is not iterable`; `reference://` raises `ValueError: Reference-FS's target filesystem must have same value of asynchronous`. Forcing `asynchronous=True` everywhere gets past the open but data fetches still fail with `numpy.float64 has no len()`. The user's existing FESOM scripts work because their data references `file://` chunks (sync), not `s3://` (async) like AIMIP's.
  - Switched to kerchunk **JSON**: ~3.2 MiB/store × 239 stores ≈ 760 MiB total catalog metadata (acceptable). Reads correctly via the `reference://` pattern with `target_protocol=file`, `target_options={asynchronous: True}`, `remote_protocol=s3`, `remote_options={anon: True, endpoint_url: …, asynchronous: True}`, plus a top-level `asynchronous: True`. Verified end-to-end: `clivi[0,0] = 0.03486139699816704` matches the direct NetCDF read.
- [x] add a slow integration test verifying the JSON sidecar is created for the POC group, that the `reference://` open path returns a Dataset with the expected variables and provenance attrs, and that one numeric value matches the direct NetCDF read.
- [x] added `fastparquet` to `environment.yml` (still kept in case parquet support gets fixed upstream and we want to revisit; harmless when present).
- [x] wrote `notebooks/poc_single_store.ipynb`: scans the mirror, builds the POC store, opens it, prints provenance attrs, value-checks against direct NetCDF, prints store-vs-source size ratio. Cleared outputs; cell IDs normalised.
- [x] write `test_build.py` (8 tests, 2 fast + 6 slow):
  - fast: `coords_to_load` excludes the named data var; handles scalar vars (synthetic NetCDFs).
  - slow: shared session fixture `poc_store` builds the POC group once; consumers reuse.
    - opens with expected variables + provenance attrs
    - chunk manifest registered for `s3://ai-mip/`
    - one numeric value matches a direct `netCDF4.Dataset(...)` read
    - icechunk store is < 10 MB despite multi-GB virtual dataset (proof of virtualness)
    - `build_virtual_group` drops a variable whose only file is unreadable (path under mirror but missing)
    - `dump_kerchunk_sidecar` writes valid JSON containing chunk refs of the form `[s3://ai-mip/..., offset, length]` (test parses the JSON; the file double-escapes slashes so substring search would miss them)
- [x] run `mamba run -n aimip-virt pytest --runslow -q` — **62 pass** (35 facets + 19 scan + 8 build) in 3:17.

### Task 6: IcechunkSource intake driver (search first, then implement)

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/intake_icechunk.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/test_intake_icechunk.py`

- [x] **searched** for prebuilt: no `intake-icechunk` on PyPI; the closest project (`charles-turner-1/intake-virtual-icechunk`) targets `intake-esm` datastores, not classic hierarchical YAMLs. Proceeded with our own.
- [x] implemented `IcechunkSource(intake.source.base.DataSource)` in `src/aimip_catalog/intake_icechunk.py`. Accepts `urlpath` (local path or `s3://`), `branch`, `consolidated`, `virtual_chunk_auth` (defaults to anonymous `s3://ai-mip/`), `s3_options` (defaults to DKRZ endpoint, `anonymous=True`, `force_path_style=True`). `_open_dataset` constructs an `icechunk.s3_storage` or `icechunk.local_filesystem_storage` based on URL scheme, opens the repo with the configured virtual-chunk auth, and returns `xr.open_zarr(session.store, zarr_format=3, consolidated=consolidated)`. `read()` calls `.load()`, `to_dask()` returns the lazy dataset, `_get_schema()` exposes data_vars/coords/dims/attrs for `intake.discover()`.
- [x] **Important fix during implementation:** `icechunk.s3_storage()` (used here for the *repo*'s storage location) does NOT accept `s3_compatible` — that kwarg lives on `icechunk.s3_store()` (used for the *VirtualChunkContainer* in build.py). Initial confusion produced a `TypeError`; fixed by removing it from `_AIMIP_S3_OPTIONS`.
- [x] wrote `tests/test_intake_icechunk.py`: 7 fast unit tests (metadata, storage construction for local/file/s3, default + override of virtual_chunk_auth, clean `FileNotFoundError` on missing path) + 4 slow integration tests reusing the shared `poc_store` fixture (driver vs raw xr.open_zarr equality, YAML-loaded driver matches, schema describe, eager `read()` materialises). Fixtures `poc_files`/`poc_store`/`poc_built`/`poc_json` moved to `tests/conftest.py` so they're reusable across modules.
- [x] full repo fast suite: **58 pass, 18 skipped (slow)**. Slow suite under `--runslow`: **76 pass in 4:37** — every test green including the 7 critical post-pivot tests (`test_poc_json_roundtrip`, `test_build_one_store_default_emits_both_formats`, `test_build_one_store_formats_subset`, and the four slow IcechunkSource integration tests `test_driver_returns_same_dataset_as_raw_xr_open_zarr` / `test_driver_loaded_from_yaml_catalog` / `test_driver_get_schema_describes_dataset` / `test_driver_read_loads_eagerly`).

### Task 7: YAML catalog tree generator (`aimip_catalog.yaml_tree`)

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/yaml_tree.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/test_yaml_tree.py`

- [x] implement `emit_tree(groups: dict[StoreKey, list[Facets]], catalog_root: Path, store_root: str) -> dict[str, int]`. `catalog_root` is the local dir where YAMLs land; `store_root` is the URL prefix for store paths inside leaf YAMLs (e.g. `s3://ai-mip/catalog` for production, or `file:///work/.../catalog` for local validation). Returns counts ``{intermediate, leaf, total}``. Idempotent on re-emission.
- [x] tree shape (one YAML per intermediate node):
  - `<catalog_root>/CMIP6/catalog.yaml` → `sources.AIMIP` is a `catalog` driver pointing at `AIMIP/catalog.yaml`
  - `<catalog_root>/CMIP6/AIMIP/catalog.yaml` → one `sources.<institution_id>` per institution, each pointing at `<institution_id>/catalog.yaml`
  - … recurse through `source_id`, `experiment_id`, `variant_label`, `table_id`
  - `<catalog_root>/CMIP6/AIMIP/<inst>/<src>/<exp>/<var>/<tab>/catalog.yaml` → **two leaves per grid**:
    - `sources.<grid>` (default): `driver: intake_xarray.ZarrSource`, `args.urlpath: reference://`, `args.backend_kwargs.storage_options: {fo: "{store_root}/<inst>/<src>/<exp>/<var>/<tab>/<grid>.json", target_protocol: file, target_options: {asynchronous: true}, remote_protocol: s3, remote_options: {anon: true, endpoint_url: "https://s3.eu-dkrz-1.dkrz.cloud", asynchronous: true}, asynchronous: true}`, `args.backend_kwargs.consolidated: false`. Stock-tools-compatible — no `aimip_catalog` install needed. (The `asynchronous: true` propagation at every level is required to keep the s3-backed `ReferenceFileSystem` consistent — verified during the Task 6 dual-format spike.)
    - `sources.<grid>_icechunk` (alternate): `driver: aimip_catalog.intake_icechunk.IcechunkSource`, `args.urlpath: "{store_root}/<inst>/<src>/<exp>/<var>/<tab>/<grid>/"`. Native Zarr v3, transactional. Requires the driver package.
- [x] include a small auto-derived description / metadata block on each leaf — never hand-curated. Fields: sorted `variable_id` list, `time_range = (min(start), max(end))` across all source files, `source_files_count`, `version` (e.g. `vNoversion` for ArchesWeather V2 or `mixed` if a group spans multiple post-dedupe versions). Drawn directly from the groups dict. Also includes the canonical CMIP6 facet fields (`mip_era, activity_id, institution_id, source_id, experiment_id, variant_label, table_id, grid_label`) so users can tell at a glance what they're looking at without opening the underlying store.
- [x] write `test_yaml_tree.py` — 8 tests:
  - synthetic groups → expected file structure (CMIP6/, AIMIP/, per-institution dirs, leaf table catalog.yamls)
  - leaf YAMLs have two sources per grid (`<grid>` kerchunk + `<grid>_icechunk` IcechunkSource), with correct drivers and `fo`/`urlpath` URLs
  - leaf metadata is auto-derived (variables sorted, time_range, version, source_files_count, all 8 CMIP6 facet fields)
  - `intake.open_catalog` navigation returns correctly-typed sources (`intake_xarray.xzarr.ZarrSource` for kerchunk, `IcechunkSource` for icechunk)
  - idempotent: re-emitting with same args produces byte-identical YAMLs
  - `s3://` store_root switches `target_protocol` to `s3` with DKRZ endpoint + anon
  - intermediate YAMLs use `{{ CATALOG_DIR }}` template + `intake.catalog.local.YAMLFileCatalog` driver
  - **slow integration**: builds the live POC group, emits a single-leaf tree pointing at it, navigates via `cat['AIMIP']['NVIDIA']['cBottle-1-3']['aimip']['r1i1p4f1']['Amon']['gn']`, verifies BOTH leaves (`gn` kerchunk + `gn_icechunk`) open as Datasets and return matching numeric values
- [x] **Important fix during implementation:** the dotted import path for the kerchunk leaf is `intake_xarray.xzarr.ZarrSource`, not `intake_xarray.ZarrSource` — the class isn't re-exported at the top level in intake-xarray 2.0.0. Documented in code; would otherwise blow up at `intake.open_catalog` time, not at emit time.
- [x] run `pytest tests/test_yaml_tree.py --runslow -q` — passed (8/8). Whole repo `--runslow`: **84 pass in 1:45**.

### Task 8: End-to-end POC validation

This task glues Tasks 3–7 together for one group. No new code, just a validation script + integration test that confirms the round trip works as designed.

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/scripts/poc_end_to_end.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/tests/test_end_to_end.py`

- [x] `poc_end_to_end.py`: scans the mirror, picks NVIDIA/cBottle-1-3/aimip/**r1i1p4f1**/Amon/gn (NVIDIA uses physics variants, hence `r1i1p4f1` not `r1i1p1f1` as originally written), builds both formats via `build_one_store`, emits a single-leaf YAML tree, opens via `intake.open_catalog(...)['AIMIP']['NVIDIA']...['Amon']['gn']` AND `['gn_icechunk']`, prints both Dataset reprs, asserts all three read paths (raw NetCDF, kerchunk JSON, icechunk) agree on one numeric value. Exposes `run_poc(root) -> PocResult` so the test exercises the same code path.
- [x] write `test_end_to_end.py` reusing `run_poc` via `sys.path` injection; asserts both formats produced, catalog tree files exist, both leaves' Datasets contain expected variables + provenance attrs, all three read paths agree.
- [x] run `mamba run -n aimip-virt python scripts/poc_end_to_end.py` — passed visually. Output: `clivi[0,0] = 0.03486139699816704` from raw NetCDF, kerchunk JSON, and icechunk all match. Both Datasets show 20 data_vars, full provenance attrs, dimensions `(time: 555, i: 49152, plev: 8, bnds: 2)`.
- [x] run `pytest tests/test_end_to_end.py --runslow -q` — passed (1/1 in ~20 s).
- [x] ⚠️ decision gate: **nothing failed; the per-store pipeline works end-to-end.** Safe to scale to all 239 stores via Task 9.

### Task 9: Batch driver for the AI catalog (`aimip_catalog.cli`)

Single-process serial v1. Parallelism (`--workers`) and hierarchical filtering deferred until profiling shows they're needed.

**Files:**
- Create: `/home/a/a270088/PYTHON/aimip-data/src/aimip_catalog/cli.py`
- Create: `/home/a/a270088/PYTHON/aimip-data/scripts/build_ai_catalog.py` (thin wrapper: `from aimip_catalog.cli import main; main()`)
- Modify: `/home/a/a270088/PYTHON/aimip-data/pyproject.toml` (wire `aimip-build = "aimip_catalog.cli:main"` console_script)

**CLI flags (v1, intentionally minimal):**
- [x] `--mirror-root PATH` (default `/work/ab0995/a270088/AIMIP/minio_copy/ai-mip`)
- [x] `--catalog-root PATH` (default `/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog`)
- [x] `--store-url-root URL` (default `file://<catalog-root>`; for the production re-emit pass `s3://ai-mip/catalog`)
- [x] `--scope {ai,reference}` (no `both` in v1; reference returns exit 2 until Task 10)
- [x] `--filter INST` (single institution_id only)
- [x] `--resume` (skip already-built valid stores)
- [x] `--dry-run` (print planned actions + group counts, no I/O)
- [x] `--emit-only` (skip build, only re-emit YAMLs from existing stores)
- [x] `--formats icechunk,json` (subset selector for which formats to emit)

**Behavior:**
- [x] startup: warn loudly if `AWS_*` env vars are set (build expects anonymous reads)
- [x] iterate `groups = group_by_store(scan_mirror(mirror_root))`, optionally filtered to one institution
- [x] for each group, `build_one_logged(...)` wraps `build_one_store` in `try/except Exception` → log full traceback to `<catalog_root>/_build_log.jsonl` with `{store_key, files_count, t_start, t_end, status, paths?, error_type?, error_message?, traceback?}`. Returns `"succeeded"`/`"failed"`; never raises.
- [x] **`is_valid_resume(...)` (4-condition check):** the dest dir exists AND non-empty AND `icechunk.Repository.open(storage)` succeeds AND latest commit on `main` starts with `"build:"` AND `_build_log.jsonl` has `status="succeeded"` for the key AND `t_end` newer than every source-file `mtime`. Any condition false → rebuild.
- [x] after the loop, `emit_tree` runs over **only the succeeded keys** (failed ones are absent from the YAMLs but remain in the log for inspection).
- [x] summary at end: total/succeeded/skipped/failed counts. Exit 0 if no failures, exit 1 if any.
- [x] `pyproject.toml` already wired the `aimip-build` console_script back in Task 1; verified `mamba run -n aimip-virt aimip-build --help` works.

**Tests (10 total in `tests/test_cli.py`):**
- [x] fast: `--dry-run --filter NVIDIA` against the live mirror prints the right plan (14 stores / 326 files, matching Task 4's numbers); no files written; exit 0
- [x] fast: `--filter NoSuchInstitution` returns exit 1 with a clear stderr message
- [x] fast: `--scope reference` returns exit 2 with a "v1 doesn't support" message (until Task 10)
- [x] fast: `--formats parquet,bogus` returns exit 2
- [x] fast: `build_one_logged` records a failure (with traceback) and returns `"failed"` rather than raising when the build hits a bogus path
- [x] fast: `is_valid_resume` returns False if dest missing, False if no log entry, False if log says failed
- [x] slow: after a real build, `is_valid_resume` returns True with a fresh log entry; returns False if the log claims `t_end="1970-01-01"` while source files are recent
- [x] run `pytest tests/test_cli.py --runslow -q` — passed (10/10).
- [x] full repo `--runslow`: **95 pass in 2:23**.

**Not in v1** (➕ follow-ups if needed):
- `--workers N` with ProcessPoolExecutor — first profile the serial run; only add if too slow.
- Hierarchical `--filter inst/src/...` — single-institution is enough for v1.
- `--scope both` — run twice instead.

### Task 10: Reference catalog (ERA5 + GPCP-SG)

For ~39 small files, virtualization is over-engineering. Use stock `intake_xarray.NetCDFSource` entries pointing at the s3 URLs.

**Files:**
- Modified: `src/aimip_catalog/yaml_tree.py` — added `emit_reference_tree(refs, catalog_root, data_root_url)` + `_reference_leaf_entry(facet, data_root_url)` + `REFERENCE_LEAF_DRIVER` constant.
- Modified: `src/aimip_catalog/cli.py` — added `_run_reference(args, catalog_root)` helper; `main` now dispatches to it when `--scope reference`. Picks `data_root_url` from `--store-url-root` if given, else defaults to `s3://ai-mip`.
- Modified: `tests/test_yaml_tree.py` — 5 new tests (synthetic 3-leaf emit, local-data-root no-storage_options, name-collision handling, intake navigation, slow live-mirror end-to-end open).
- Modified: `tests/test_cli.py` — replaced the "v1 doesn't support reference" test with two real ones: `--scope reference --dry-run` reports counts; `--scope reference` writes the per-source catalog YAMLs.

- [x] in `yaml_tree.py`, `emit_reference_tree(refs, catalog_root, data_root_url="s3://ai-mip")` emits `<catalog_root>/observations/catalog.yaml` referencing `ERA5/catalog.yaml` and `GPCP-SG/catalog.yaml`. Each leaf is one `intake_xarray.netcdf.NetCDFSource` per file with `urlpath: "{data_root_url}/<provider>/.../<file>.nc"`, `xarray_kwargs.engine: 'h5netcdf'`, plus anonymous `storage_options` (`anon: true`, DKRZ endpoint) when the URL is `s3://`. Per-source entries keyed by `<frequency>_<variable_id>` with `_1`/`_2` collision suffixes (ERA5 has the same variable in `mon` and `mon_1deg`).
- [x] in `cli.py`, `--scope reference` triggers a different code path: `scan_mirror(parser=parse_reference_path)` + `emit_reference_tree`, no build. Default exit 0; reports per-source counts. `--dry-run` short-circuits before emit.
- [x] tests cover emit structure, intake navigation, collision handling, and the live-mirror end-to-end (loads one ERA5 NetCDF via the catalog and asserts xarray Dataset).
- [x] run `mamba run -n aimip-virt pytest --runslow -q` — passed (**101 tests in 2:06**, +6 from Task 9: 4 emit_reference_tree + 1 slow live + 2 CLI reference tests, minus 1 retired "unsupported" test).

### Task 11: README + docs

**Files:**
- Modify: `/home/a/a270088/PYTHON/aimip-data/README.md`
- Create: `/home/a/a270088/PYTHON/aimip-data/docs/usage.md`
- Create: `/home/a/a270088/PYTHON/aimip-data/docs/known_limitations.md`

- [x] expanded `README.md`: project goal, dual-format pitch, quickstart for both leaves, reference catalog example, build-it-yourself developer block, links to docs and plan.
- [x] wrote `docs/usage.md`: full DRS navigation example, leaf metadata schema, provenance attrs, required reader-side dependency matrix per leaf type, one-liner code for opening either leaf without intake.
- [x] wrote `docs/known_limitations.md`: contiguous HDF5 chunking, no cross-grid concat, ArchesWeather V2 `vNoversion`, ArchesWeatherGen-V2 nested compound experiments (`aimip-era5-p2k`), multi-version dedupe (390 chunks affected), `aimip-{2,4}k → aimip-p{2,4}k` normalization, NVIDIA path cruft, DLESyM source doubling, scalar `crs` missing-from-parquet caveat, the parquet→JSON pivot rationale (full version-stack error signatures preserved), S3 sync inconsistency window, no-surgical-incremental-updates, update-workflow runbook, MPI-M exclusion.
- [x] no tests required for this task. Fast suite still green: 78 pass, 23 skipped (slow).

### Task 12: Verify acceptance criteria

- [x] verify all Overview requirements implemented:
  - [x] **icechunk stores per `(source_id, experiment_id, variant_label, table_id, grid_label)`** — Task 5 build module produces them; Task 4 grouping confirmed 239 distinct StoreKeys on the live mirror; integration tests in `test_build.py` verify a real cBottle Amon group builds, opens, and round-trips a value.
  - [x] **classic intake hierarchical YAMLs** — Task 7 emit_tree generates 250+ YAMLs (one per intermediate node + one leaf per `(institution, source, exp, variant, table)` group with two `<grid>`/`<grid>_icechunk` sources each); 8 tests in `test_yaml_tree.py` verify structure, navigation, idempotency, and end-to-end open via real intake.
  - [x] **`cat['CMIP6']['AIMIP'][...].to_dask()` returns multi-variable Dataset** — `tests/test_end_to_end.py::test_poc_end_to_end_full_pipeline` walks the full `scripts/poc_end_to_end.py` flow inside pytest; both leaf types return Datasets with the expected variables and matching numeric values.
  - [x] **coords/bounds baked, data variables virtual** — `coords_to_load` auto-detects (everything except the `data_variable`); slow `test_poc_store_size_is_metadata_only` asserts the icechunk store is < 10 MiB despite a multi-GB virtual dataset; `test_poc_store_chunk_manifest_uses_s3_urls` verifies the registered virtual chunk container.
  - [x] **references point at `s3://ai-mip/...`** — Task 5's spike confirmed the manifest naturally contains s3 URLs (no rewriting); slow tests assert this; Task 5's `_assert_anonymous_env` warns at startup if AWS creds are present.
  - [x] **provenance attrs present** — `aimip_build_timestamp`, `aimip_source_files_count`, `aimip_dropped_variables`, `aimip_virtualizarr_version`, `aimip_icechunk_version`, `aimip_catalog_version`, `aimip_store_key` all baked into every store; verified in `test_poc_store_opens_with_expected_structure` and `test_poc_json_roundtrip`.
  - [x] **reference catalog separate root, navigable** — Task 10 emit_reference_tree emits `observations/{ERA5,GPCP-SG}/catalog.yaml`; live test loads one ERA5 file via the catalog and asserts xarray Dataset.
  - [x] **facet normalisation rules applied** — 35 tests in `test_facets.py` cover `aimip-{2,4}k → aimip-p{2,4}k`, NVIDIA path cruft, DLESyM doubling, ArchesWeather V2 `vNoversion`, ArchesWeatherGen-V2 nested compound experiments. Live mirror parses 3833 AI files + 39 reference files cleanly with only MPI-M's 50 files excluded by design.
  - [x] **no writes to raw S3 data** — audited `src/aimip_catalog/`: only `skip_signature=True` (obstore) and `anonymous=True` (icechunk) appear; the only mentions of `AWS_ACCESS_KEY_ID` etc. are inside the credential-leak-warning checks. No code path can authenticate to S3 with credentials.
- [x] run full test suite: `mamba run -n aimip-virt pytest --runslow` — **101 pass in 3:08** (35 facets + 19 scan + 12 build + 11 intake_icechunk + 13 yaml_tree + 10 cli + 1 end-to-end).
- [x] verify on a fresh shell: `mamba run -n aimip-virt aimip-build --help` works; `mamba run -n aimip-virt aimip-build --filter NVIDIA --dry-run` reports the expected 14 stores / 326 files; `mamba run -n aimip-virt aimip-build --scope reference --dry-run` reports 38 ERA5 + 1 GPCP-SG.
- [x] no e2e UI tests apply (no UI).

### Task 13: [Final] Update plan + move

- [x] update CLAUDE.md if any new conventions emerged — no project-level `CLAUDE.md` exists; conventions are captured in the per-module docstrings, this plan, and the assistant's memory files (`feedback_mamba_conda.md`, `project_aimip_dataset.md`, `project_kerchunk_parquet_bugs.md`).
- [x] mark all checkboxes in this plan complete
- [x] `mkdir -p docs/plans/completed && git mv docs/plans/2026-04-27-aimip-virtualizarr.md docs/plans/completed/`
- [x] update `README.md` to point at the moved plan path
- [x] commit: `git add -A && git commit -m "docs(plan): complete AIMIP VirtualiZarr Phase 1"`

## Phase 1 — final results

**14 commits on `main`. Working tree clean. 101 tests pass under `--runslow` in 3:08.**

| Layer | Tests | Status |
|---|---|---|
| `aimip_catalog.facets` (CMIP6 DRS parser + normalisation + `to_s3_url`) | 35 | ✅ |
| `aimip_catalog.scan` (mirror walker + StoreKey grouping + multi-version dedupe) | 19 | ✅ |
| `aimip_catalog.build` (VirtualiZarr → icechunk + kerchunk JSON, dual-format) | 12 | ✅ |
| `aimip_catalog.intake_icechunk` (`IcechunkSource` driver) | 11 | ✅ |
| `aimip_catalog.yaml_tree` (hierarchical YAML + reference tree) | 13 | ✅ |
| `aimip_catalog.cli` (`aimip-build` batch driver + resume) | 10 | ✅ |
| `scripts.poc_end_to_end` integration | 1 | ✅ |
| **Total** | **101** | |

**Live mirror result:** 239 AI stores / 3399 unique chunks (after deduping 434 multi-version files) + 39 reference files. End-to-end value match verified across all three read paths (raw NetCDF, kerchunk JSON via `reference://`, icechunk via IcechunkSource).

**Phase 2 follow-ups** captured in this plan's Post-Completion section:
- 2A — split `IcechunkSource` into a standalone `aimip-intake-icechunk` PyPI/conda-forge package so consumers don't need the build-side machinery for the icechunk leaf.
- 2B — STAC catalog generated from the same on-disk tree.
- (➕ if needed) `--workers N` parallelism, hierarchical `--filter`, surgical incremental icechunk commits, dual-publish atomic S3 swap for catalog updates.

## Technical Details

**Package layout** (src layout chosen so the IcechunkSource is unambiguously importable by intake YAMLs):
```
src/aimip_catalog/
├── __init__.py
├── facets.py            # Facets dataclass, parse/normalise rules, to_s3_url
├── scan.py              # mirror walker + group_by_store + summarise
├── build.py             # build_virtual_group, persist_to_icechunk, build_one_store, coords_to_load, dump_kerchunk_sidecar
├── intake_icechunk.py   # IcechunkSource driver
├── yaml_tree.py         # emit_tree (AI) + emit_reference_tree (ERA5/GPCP)
└── cli.py               # aimip-build CLI
```

**StoreKey:** `tuple(institution_id, source_id, experiment_id, variant_label, table_id, grid_label)` — a NamedTuple in `scan.py` for type clarity.

**Catalog destination paths (final):**
```
<catalog_root>/CMIP6/catalog.yaml                                        # root → AIMIP
<catalog_root>/CMIP6/AIMIP/catalog.yaml                                   # → institutions
<catalog_root>/CMIP6/AIMIP/<inst>/catalog.yaml                            # → source_ids
<catalog_root>/CMIP6/AIMIP/<inst>/<src>/catalog.yaml                      # → experiments
<catalog_root>/CMIP6/AIMIP/<inst>/<src>/<exp>/catalog.yaml                # → variants
<catalog_root>/CMIP6/AIMIP/<inst>/<src>/<exp>/<var>/catalog.yaml          # → tables
<catalog_root>/CMIP6/AIMIP/<inst>/<src>/<exp>/<var>/<tab>/catalog.yaml    # → grids (leaves: IcechunkSource)
<catalog_root>/CMIP6/AIMIP/<inst>/<src>/<exp>/<var>/<tab>/<grid>/         # icechunk repo dir
<catalog_root>/observations/catalog.yaml                                   # reference root
<catalog_root>/observations/{ERA5,GPCP-SG}/catalog.yaml
```

**URL conventions:**
- During build (local dev): `store_root = file:///work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog`
- After S3 sync (production): `store_root = s3://ai-mip/catalog`
- The YAML tree generator takes `store_root` as an argument so we can re-emit for either target without rebuilding stores.

**VirtualiZarr API expectations** (from docs as of 2026-04-27):
- `parser = HDFParser()`
- `registry = ObjectStoreRegistry({...})` mapping `s3://ai-mip/` (and possibly `file:///work/...`) to the right object store
- `vds = open_virtual_dataset(url=..., parser=parser, registry=registry, loadable_variables=[...])`
- `xr.concat([...], dim="time")` and `xr.merge([...])` work on the resulting `xr.Dataset`s
- `vds.vz.to_icechunk(session.store)` persists; subsequently `xr.open_zarr(repo.readonly_session("main").store, zarr_format=3, consolidated=False)` reads

**Loadable variables policy:** auto-detect, not an allowlist. `coords_to_load(ds)` returns names that are either coordinates (`name in ds.coords`) or end with `_bnds`. Everything else stays virtual. This naturally handles new variables (like NVIDIA's `crs`, Ai2's `model_layer`) without code changes.

**Provenance attrs** baked into each icechunk store's global attributes by `build_virtual_group` before persist:
- `aimip_build_timestamp` — ISO 8601 UTC of when the store was built
- `aimip_source_files_count` — int, number of source NetCDFs concatenated
- `aimip_dropped_variables` — comma-joined list of variables dropped due to read errors (empty string if none)
- `aimip_store_key` — the StoreKey rendered as `inst/src/exp/var/tab/grid`
- `aimip_virtualizarr_version`, `aimip_icechunk_version`, `aimip_catalog_version` — for reproducibility

**Credential contexts** (three distinct cases, do not conflate):
1. **Build-time read of source NetCDFs from S3 (or local mirror):** anonymous always. Build code asserts no `AWS_ACCESS_KEY_ID` env var is honored; passes `storage_options={'anon': True, 'client_kwargs': {'endpoint_url': '...'}}`.
2. **End-user read of the published catalog (`s3://ai-mip/catalog/...`):** anonymous always. `IcechunkSource` defaults `anonymous=True` for s3 urlpaths; users override only if they need a private catalog elsewhere.
3. **Post-completion sync of catalog to S3:** scoped write key restricted to `s3://ai-mip/catalog/` prefix. Lives in user's `~/.mc/config.json` or env vars only during the `mc mirror` invocation. Never used by build or read code.

## Post-Completion

*Items requiring manual intervention or external systems — no checkboxes, informational only.*

**Full-archive build** (the actual ~hours-long run that produces all 255 stores; Task 9's smoke test only validates `--filter NVIDIA --dry-run`):
- Per-institution serial build (run each separately so failures are scoped):
  ```
  for inst in Ai2 ArchesWeather DLESyM Google NVIDIA UMD-PARETO; do
    mamba run -n aimip-virt aimip-build --scope ai --filter "$inst" \
      --mirror-root /work/ab0995/a270088/AIMIP/minio_copy/ai-mip \
      --catalog-root /work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog \
      --store-url-root file:///work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog \
      --resume
  done
  ```
- Inspect `<catalog-root>/_build_log.jsonl` for any `status="failed"` entries; debug and re-run with `--filter <inst> --resume`.
- Re-emit YAML tree with the production URL root (no rebuild): `aimip-build --scope ai --emit-only --store-url-root s3://ai-mip/catalog ...`
- Reference catalog: `aimip-build --scope reference --store-url-root s3://ai-mip/catalog ...`

**Manual verification** before announcing the catalog:
- From a fresh shell on a different machine, run the catalog-open example from `docs/usage.md` against the local catalog and confirm a non-trivial slice of one variable returns the same numeric value as a direct s3 NetCDF read.
- Spot-check 1 store per provider (6 AI providers + 2 reference roots = 8 stores) for: variable list, dim sizes, time range, that data variables are virtual (icechunk repo size << source data size), provenance attrs present.

**S3 sync** (separate step requiring scoped write credentials):
- Mint a scoped key restricted to the `s3://ai-mip/catalog/` prefix (user has the MinIO admin to do this).
- `mc mirror /work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog/ <alias>/ai-mip/catalog/ --overwrite --remove`
- Brief inconsistency window during mirror (`--remove` deletes stale files before adding new ones); document in `known_limitations.md`. Acceptable for v1 with a small audience.
- Re-run the catalog-open example against the s3-hosted catalog from a fresh shell.

**Phase 2 prerequisites** (not in this plan, kept here so we don't lose them):

- **Phase 2A — Standalone `aimip-intake-icechunk` driver package.** Split the contents of `src/aimip_catalog/intake_icechunk.py` into a standalone package (e.g. `aimip-intake-icechunk` on PyPI / conda-forge) so that consumers wanting the `<grid>_icechunk` leaves can install only the driver, not the full build-side machinery. The driver module is already self-contained: it only imports `icechunk`, `xarray`, `intake`, and `urllib.parse` — no `aimip_catalog.facets`/`scan`/`build`. To split:
  1. Create a sibling package dir (e.g. `packages/aimip-intake-icechunk/` in this monorepo), with its own `pyproject.toml` declaring `dependencies = ["icechunk>=2", "intake>=2", "xarray", "zarr>=3"]`.
  2. Move `src/aimip_catalog/intake_icechunk.py` into the new package as `src/aimip_intake_icechunk/__init__.py` (or similar).
  3. Add `aimip-intake-icechunk` as a dependency of `aimip_catalog`'s pyproject (so internal users keep `from aimip_catalog.intake_icechunk import IcechunkSource` working via a re-export shim).
  4. **Update YAML emission** in `aimip_catalog.yaml_tree` (Task 7) to use the new dotted import path `aimip_intake_icechunk.IcechunkSource` once the package is published, so emitted catalogs reference the standalone driver. Until the split is done, YAMLs use `aimip_catalog.intake_icechunk.IcechunkSource`.
  5. Publish to PyPI + conda-forge.
  6. Update README to install the driver: `pip install aimip-intake-icechunk` for icechunk leaves; nothing extra for kerchunk parquet leaves.

- **Phase 2B — STAC catalog.** Once the icechunk + YAML tree exists, a STAC catalog can be generated mechanically: one STAC Item per store, with the `xarray-assets` and `datacube` extensions describing variables/dims, and asset hrefs for both the parquet and icechunk paths.
