"""Build virtual icechunk stores from groups of AIMIP NetCDF files.

The build module turns a list of :class:`Facets` (one store group) into one
icechunk repository whose chunk manifest references ``s3://ai-mip/...``
URLs. Coordinate and bounds variables are baked in eagerly; main data
variables stay virtual.

URL-substitution approach (resolved during the Task 5 spike):

* Opens source files directly from ``s3://ai-mip/`` (anonymous, DKRZ
  endpoint). The chunk manifest naturally contains s3 URLs because that's
  what we passed in.
* No local-mirror reads during build, no manifest rewriting. Build is
  ~5-10 s/file for metadata; runs once per group.
* The MinIO/Ceph-style DKRZ endpoint requires ``force_path_style=True`` on
  both the obstore S3Store (used by virtualizarr) and the icechunk
  VirtualChunkContainer (used at read time).

Anonymous reads are non-negotiable. :func:`_assert_anonymous_env` warns at
build start if AWS credentials are present in the environment.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import gc
import logging
import os
import warnings
from collections.abc import Iterable
from pathlib import Path

import dask
import icechunk
import virtualizarr as _vz_module
import xarray as xr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import S3Store
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import HDFParser

from aimip_catalog import __version__ as _CATALOG_VERSION
from aimip_catalog.facets import Facets, to_s3_url
from aimip_catalog.scan import StoreKey

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Endpoint + bucket constants. DKRZ S3 is MinIO/Ceph behind the scenes;
# requires path-style URLs and signature-skipping for anonymous access.
# ---------------------------------------------------------------------------

DKRZ_ENDPOINT = "https://s3.eu-dkrz-1.dkrz.cloud"
S3_BUCKET = "ai-mip"
S3_URL_PREFIX = "s3://ai-mip/"
VIRTUAL_AUTH: dict[str, None] = {S3_URL_PREFIX: None}  # anonymous read auth

_PARSER = HDFParser()


def _assert_anonymous_env() -> None:
    """Warn loudly if AWS credentials leak into the build environment.

    Build-time S3 reads must be anonymous; credentials change resolution
    behaviour and can mask real configuration drift.
    """
    leaked = [
        v
        for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
        if os.environ.get(v)
    ]
    if leaked:
        warnings.warn(
            f"AWS env vars set ({leaked}); build expects anonymous S3 reads. "
            "Unset them before running if unintentional.",
            stacklevel=2,
        )


def _make_registry() -> ObjectStoreRegistry:
    store = S3Store(
        bucket=S3_BUCKET,
        endpoint=DKRZ_ENDPOINT,
        skip_signature=True,
    )
    return ObjectStoreRegistry(stores={f"s3://{S3_BUCKET}": store})


def _make_repo_config() -> icechunk.RepositoryConfig:
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(
            url_prefix=S3_URL_PREFIX,
            store=icechunk.s3_store(
                endpoint_url=DKRZ_ENDPOINT,
                anonymous=True,
                s3_compatible=True,
                force_path_style=True,
            ),
            name="aimip",
        )
    )
    return config


# ---------------------------------------------------------------------------
# Load/keep-virtual classification.
# ---------------------------------------------------------------------------


def coords_to_load(file_path: str | Path, data_variable: str) -> list[str]:
    """Return variable names to load eagerly into the icechunk store.

    AIMIP files follow the CMIP6 convention of one main data variable per
    file (named ``data_variable`` here). Everything else — coords, bounds,
    scalars (``crs``, ``height``, etc.) — is small enough to bake in,
    making metadata access from the resulting icechunk store cheap.
    """
    with xr.open_dataset(
        file_path, chunks={}, decode_cf=False, decode_times=False, engine="h5netcdf"
    ) as ds:
        return sorted(n for n in ds.variables if n != data_variable)


# ---------------------------------------------------------------------------
# Per-group build pipeline.
# ---------------------------------------------------------------------------


def _open_per_file_virtual(
    var_files: list[Facets],
    var_id: str,
    registry: ObjectStoreRegistry,
) -> list[xr.Dataset]:
    """Open every file in ``var_files`` as a virtual dataset (data var stays virtual)."""
    out: list[xr.Dataset] = []
    for f in var_files:
        url = to_s3_url(f.raw_path)
        try:
            loadable = coords_to_load(f.raw_path, var_id)
        except Exception as exc:
            logger.warning("coords_to_load failed for %s: %s", url, exc)
            continue
        try:
            vds = open_virtual_dataset(
                url=url, registry=registry, parser=_PARSER, loadable_variables=loadable,
            )
            out.append(vds)
        except Exception as exc:
            logger.warning("open_virtual_dataset failed for %s: %s", url, exc)
    return out


# Chunk size (along time) for the dask-backed retry. Picked to keep peak
# per-chunk memory under ~250 MB for the largest 4D AIMIP variables
# (model_layer=8 × 100 × lat=181 × lon=360 × float32 ≈ 209 MB). After
# concat across files, an explicit rechunk produces a uniform layout that
# zarr accepts.
_RETRY_TIME_CHUNK = 100


def _open_per_file_with_dask_data(
    var_files: list[Facets],
    var_id: str,
    registry: ObjectStoreRegistry,
) -> list[xr.Dataset]:
    """ZEP003 escape hatch — open each file's coords virtually, but load the
    data variable as **dask-backed** (lazy) via ``xr.open_dataset``.

    Stream-friendly alternative to ``loadable_variables=[var_id]`` (which
    materialises the whole array into a ``MemoryCachedArray`` — eager numpy
    in RAM). With this, the data variable is a dask array; ``to_icechunk``
    streams chunks instead of holding the entire variable in memory. Peak
    memory is bounded by the dask chunk size, not the variable's full size.

    Chunking strategy: only ``time`` is chunked (size :data:`_RETRY_TIME_CHUNK`);
    every other dimension is one chunk. Caller still has to ``rechunk`` after
    ``xr.concat`` to make the per-file chunks uniform across the concat seam
    — that's done in :func:`build_virtual_group`.
    """
    out: list[xr.Dataset] = []
    for f in var_files:
        url = to_s3_url(f.raw_path)
        try:
            loadable = coords_to_load(f.raw_path, var_id)
        except Exception as exc:
            logger.warning("coords_to_load failed for %s: %s", url, exc)
            continue
        try:
            vds = open_virtual_dataset(
                url=url, registry=registry, parser=_PARSER, loadable_variables=loadable,
            )
        except Exception as exc:
            logger.warning("open_virtual_dataset failed for %s: %s", url, exc)
            continue
        try:
            # Open the same source file via xarray with explicit dask chunks
            # only along time; other dims stay as one chunk so we don't
            # produce ragged multi-dim chunks (which zarr rejects).
            ds_dask = xr.open_dataset(
                f.raw_path,
                engine="h5netcdf",
                chunks={"time": _RETRY_TIME_CHUNK},
            )
            vds[var_id] = ds_dask[var_id]
        except Exception as exc:
            logger.warning("dask-load of %s from %s failed: %s", var_id, f.raw_path, exc)
            continue
        out.append(vds)
    return out


def build_virtual_group(files: Iterable[Facets]) -> tuple[xr.Dataset, list[str], list[str]]:
    """Build the merged virtual ``xr.Dataset`` for one store group.

    Algorithm:

    1. Group ``files`` by ``variable_id``.
    2. For each variable, open every file as a virtual dataset (s3 URL,
       anonymous, data var as virtual ManifestArray).
    3. ``xr.concat`` along ``time``. If that fails with a chunk-shape
       error (the ZEP003 limitation — see ``known_limitations.md``), retry
       with the data variable promoted to ``loadable_variables`` so it
       comes in as real numpy/dask data; concat then succeeds, and the
       persist step writes uniform real chunks instead of references for
       just that variable.
    4. If concat still fails for any other reason, drop the variable.
    5. Cross-variable ``xr.merge``.
    6. Bake in provenance attrs (timestamp, file count, dropped vars,
       loaded-on-retry vars, package versions; caller sets ``aimip_store_key``).

    Returns ``(merged_dataset, dropped_variables, loaded_variables)`` where
    ``loaded_variables`` lists variables that had to be materialised
    eagerly to satisfy concat. They live in the icechunk store as real
    zarr chunks (not virtual references) — the provenance attr
    ``aimip_loaded_variables`` records this.
    """
    _assert_anonymous_env()
    registry = _make_registry()

    by_var: dict[str, list[Facets]] = {}
    for f in files:
        by_var.setdefault(f.variable_id, []).append(f)

    if not by_var:
        raise ValueError("build_virtual_group called with no files")

    var_datasets: list[xr.Dataset] = []
    dropped: list[str] = []
    loaded: list[str] = []

    # Single-threaded dask scheduler scoped to this group's build:
    # keeps peak memory bounded by ~one chunk at a time. Multi-threaded
    # dask + the load+rechunk retry path easily peaks at >30 GiB on
    # ZEP003-affected groups (verified on Ai2 day). Build is serial across
    # groups anyway; no parallelism wins here.
    _dask_scope = dask.config.set(scheduler="single-threaded")
    with contextlib.ExitStack() as _stack:
        _stack.enter_context(_dask_scope)
        return _build_virtual_group_inner(by_var, var_datasets, dropped, loaded)


def _resolve_dim_conflicts(
    var_datasets: list[xr.Dataset],
    var_names: list[str],
    dropped: list[str],
) -> tuple[list[xr.Dataset], list[str]]:
    """Drop variables whose shared-dim sizes don't match the group majority.

    xr.merge cannot reconcile datasets where the same-named dim has
    different sizes — even with join="override" (which only tolerates
    coord-value drift, not size mismatches). Two AIMIP cases hit this:

    - DLESyM Amon r1 aimip: ``pr`` covers 555 timesteps, other vars
      cover 1050 (one missing file).
    - UMD-PARETO Amon: ``zg`` is at a single plev (500 hPa, plev=1),
      while ``hus``/``ta``/``ua``/``va`` are 7-level (plev=7).

    For each conflicting dim, pick the size held by the most variables
    (tiebreak: larger size, preserves more data) and drop variables
    whose size doesn't match. Variables that don't have the dim are
    untouched (e.g. surface vars with no plev are kept regardless).

    Names of dropped variables are appended to ``dropped`` and surface
    in the ``aimip_dropped_variables`` provenance attr.
    """
    if len(var_datasets) <= 1:
        return var_datasets, var_names

    from collections import Counter

    # dim_name -> {var_idx: size}; vars without the dim are absent.
    dim_sizes: dict[str, dict[int, int]] = {}
    for i, ds in enumerate(var_datasets):
        for dn, sz in ds.sizes.items():
            dim_sizes.setdefault(dn, {})[i] = sz

    drop_idx: set[int] = set()
    for dim_name, idx_to_size in dim_sizes.items():
        if len(set(idx_to_size.values())) <= 1:
            continue
        counts = Counter(idx_to_size.values())
        max_count = max(counts.values())
        tied_sizes = [s for s, c in counts.items() if c == max_count]
        chosen = max(tied_sizes)
        for idx, sz in idx_to_size.items():
            if sz != chosen and idx not in drop_idx:
                logger.warning(
                    "dropping variable %s — dim %s size %d, group majority %d",
                    var_names[idx], dim_name, sz, chosen,
                )
                drop_idx.add(idx)

    # Safety: never drop everything — happens only with mutually
    # incompatible signatures across 2-var groups; keep the first var so
    # the merge still produces a Dataset.
    if drop_idx and len(drop_idx) >= len(var_datasets):
        drop_idx.discard(0)

    if not drop_idx:
        return var_datasets, var_names

    for idx in sorted(drop_idx):
        dropped.append(var_names[idx])
    kept_datasets = [ds for i, ds in enumerate(var_datasets) if i not in drop_idx]
    kept_names = [n for i, n in enumerate(var_names) if i not in drop_idx]
    return kept_datasets, kept_names


def _build_virtual_group_inner(
    by_var: dict[str, list[Facets]],
    var_datasets: list[xr.Dataset],
    dropped: list[str],
    loaded: list[str],
) -> tuple[xr.Dataset, list[str], list[str]]:
    """Inner loop of build_virtual_group; runs under single-threaded dask."""
    registry = _make_registry()
    var_names: list[str] = []  # parallel to var_datasets, for conflict resolver

    for var_id in sorted(by_var):
        var_files = sorted(
            by_var[var_id],
            key=lambda f: f.time_range[0] if f.time_range else "",
        )

        per_file = _open_per_file_virtual(var_files, var_id, registry)
        if not per_file:
            logger.warning("dropping variable %s — no readable files", var_id)
            dropped.append(var_id)
            continue

        if len(per_file) == 1:
            var_datasets.append(per_file[0])
            var_names.append(var_id)
            continue

        try:
            var_ds = xr.concat(per_file, dim="time", coords="minimal", compat="override")
        except ValueError as exc:
            # ZEP003 / variable-length chunk error → Phase 2C retry.
            # The FAQ explicitly recommends loading the variable in this
            # case (https://virtualizarr.readthedocs.io/en/stable/faq.html).
            # Trade-off: that variable is no longer zero-copy in the
            # resulting store; it's written as real zarr chunks. Cost is
            # extra storage proportional to the variable's raw size. Other
            # variables in the same group remain virtual.
            # Two error wordings for the same ZEP003 family:
            #  - "inconsistent chunk shapes" — Ai2 day (HDF5 contiguous, irregular
            #    file lengths concat into ragged chunks)
            #  - "partial chunks ... not evenly divisible" — Google day
            #    (HDF5 chunked time=100, file lengths like 457 not divisible by 100)
            # Both are recoverable via the dask-load+rechunk retry below.
            zep003_markers = ("inconsistent chunk shapes", "partial chunks")
            if not any(m in str(exc) for m in zep003_markers):
                logger.warning(
                    "dropping variable %s — concat failed: %s: %s",
                    var_id, type(exc).__name__, exc,
                )
                dropped.append(var_id)
                continue
            logger.info(
                "variable %s: virtual concat hit ZEP003 limitation; retrying with eager load",
                var_id,
            )
            try:
                per_file_loaded = _open_per_file_with_dask_data(
                    var_files, var_id, registry,
                )
                if not per_file_loaded:
                    raise RuntimeError("no per-file datasets after dask-load retry")
                var_ds = xr.concat(
                    per_file_loaded, dim="time", coords="minimal", compat="override",
                )
                # After concat across files of unequal time-extent, the dask
                # graph has irregular per-file chunks along time. Rechunk to
                # uniform sizes so zarr accepts it; only the data variable
                # needs this — coord/bounds variables (small, eager) are
                # already uniform.
                var_ds[var_id] = var_ds[var_id].chunk({"time": _RETRY_TIME_CHUNK})
                loaded.append(var_id)
                logger.info(
                    "variable %s: dask-load+rechunk concat succeeded (time-chunk=%d)",
                    var_id, _RETRY_TIME_CHUNK,
                )
            except Exception as retry_exc:
                logger.warning(
                    "dropping variable %s — eager-load retry also failed: %s: %s",
                    var_id, type(retry_exc).__name__, retry_exc,
                )
                dropped.append(var_id)
                continue
        var_datasets.append(var_ds)
        var_names.append(var_id)
        # Free per-iteration intermediates explicitly. Without this, every
        # var_ds + per_file references stay alive until end of loop, which
        # spikes RAM on ZEP003-affected groups (the dask-load retry path
        # holds dataset graphs referencing recently-opened files).
        del per_file
        with contextlib.suppress(NameError):
            del per_file_loaded  # type: ignore[name-defined]
        gc.collect()

    if not var_datasets:
        raise ValueError("all variables in group dropped — no readable files")

    # Resolve cross-variable dim-size conflicts (DLESyM partial coverage,
    # UMD-PARETO single-level zg). Must run before merge: xr.merge with
    # join="override" tolerates coord-value drift but not size mismatches.
    var_datasets, var_names = _resolve_dim_conflicts(
        var_datasets, var_names, dropped,
    )

    # join="override" (not "exact"): take the first variable's coords as
    # authoritative. Some providers have tiny float-precision drift in plev or
    # time across variables within the same group (UMD-PARETO Amon r4/r5 plev,
    # ArchesWeather Gen-V2 time-coord) that "exact" rejects. Within a single
    # AIMIP group the coords are conceptually identical; "override" trusts that.
    merged = xr.merge(var_datasets, compat="override", join="override")

    # Provenance — caller may add `aimip_store_key`.
    merged.attrs["aimip_build_timestamp"] = _dt.datetime.now(_dt.UTC).isoformat()
    merged.attrs["aimip_source_files_count"] = sum(len(v) for v in by_var.values())
    merged.attrs["aimip_dropped_variables"] = ",".join(dropped)
    merged.attrs["aimip_loaded_variables"] = ",".join(loaded)
    merged.attrs["aimip_virtualizarr_version"] = _vz_module.__version__
    merged.attrs["aimip_icechunk_version"] = icechunk.__version__
    merged.attrs["aimip_catalog_version"] = _CATALOG_VERSION

    return merged, dropped, loaded


# ---------------------------------------------------------------------------
# Persist + read helpers.
# ---------------------------------------------------------------------------


def persist_to_icechunk(
    vds: xr.Dataset,
    dest: Path | str,
    *,
    commit_msg: str,
    branch: str = "main",
) -> None:
    """Persist a virtual dataset to a local icechunk repo at ``dest``.

    Creates the repo if missing; opens it otherwise. Uses path-style S3 +
    anonymous virtual-chunk auth so it works against the DKRZ endpoint.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    storage = icechunk.local_filesystem_storage(str(dest))
    config = _make_repo_config()
    if any(dest.iterdir()):
        repo = icechunk.Repository.open(
            storage, config=config, authorize_virtual_chunk_access=VIRTUAL_AUTH
        )
    else:
        repo = icechunk.Repository.create(
            storage, config=config, authorize_virtual_chunk_access=VIRTUAL_AUTH
        )
    session = repo.writable_session(branch)
    vds.vz.to_icechunk(session.store)
    session.commit(commit_msg)


def open_icechunk_dataset(dest: Path | str, *, branch: str = "main") -> xr.Dataset:
    """Open a previously-persisted icechunk store as an ``xr.Dataset``.

    Used in tests and by the IcechunkSource intake driver (Task 6).
    """
    storage = icechunk.local_filesystem_storage(str(Path(dest)))
    repo = icechunk.Repository.open(
        storage, authorize_virtual_chunk_access=VIRTUAL_AUTH
    )
    ro = repo.readonly_session(branch)
    return xr.open_zarr(ro.store, zarr_format=3, consolidated=False)


def persist_to_kerchunk_json(vds: xr.Dataset, dest: Path | str) -> Path:
    """Persist a virtual dataset as a kerchunk JSON sidecar at ``dest``.

    This is the stock-tools-compatible read path. Consumers open with::

        ds = xr.open_dataset(
            "reference://", engine="zarr",
            backend_kwargs={"storage_options": {
                "fo": "s3://ai-mip/catalog/<store_key>.json",
                "target_protocol": "s3",
                "target_options": {"anon": True, "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud"},
                "remote_protocol": "s3",
                "remote_options": {"anon": True, "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud",
                                   "asynchronous": True}},
                "consolidated": False})

    No ``aimip_catalog`` install required — that's the point of the JSON
    leaf in the catalog YAML tree.

    **Why JSON not parquet?** We tried parquet first; the kerchunk parquet
    writer (LazyReferenceMapper) silently drops 0-d scalar variables (CMIP6
    ``crs``), and the parquet *reader* hits known incompat bugs in this
    version stack (``numpy.float64 has no len()``, async-mode mismatch
    between sync ``file://`` and async ``s3://`` filesystems). JSON is
    ~5× larger on disk but reads correctly with the same stock-tools
    pattern that ships in the user's existing scripts. ~3 MiB/store ×
    ~239 stores ≈ ~760 MiB of catalog metadata for the AI tree —
    manageable.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    vds.vz.to_kerchunk(filepath=str(dest), format="json")
    return dest


# Back-compat alias retained so any external callers / tests using the
# debug-helper name keep working. The implementation is identical to
# :func:`persist_to_kerchunk_json`.
def dump_kerchunk_sidecar(vds: xr.Dataset, dest_dir: Path | str) -> Path:
    """Write ``_kerchunk.json`` next to a store. Debug-only entry point."""
    dest_dir = Path(dest_dir)
    return persist_to_kerchunk_json(vds, dest_dir / "_kerchunk.json")


# ---------------------------------------------------------------------------
# Top-level convenience: one StoreKey -> dual-format on disk.
# ---------------------------------------------------------------------------


def build_one_store(
    store_key: StoreKey,
    files: list[Facets],
    dest_root: Path | str,
    *,
    formats: tuple[str, ...] = ("icechunk", "json"),
) -> dict[str, Path]:
    """Build the configured formats for one ``(store_key, files)`` group.

    On-disk layout (both formats live in the same parent dir, distinguished
    by the ``.json`` suffix on the file vs no suffix on the icechunk dir)::

        <dest_root>/<institution>/<source>/<exp>/<variant>/<table>/<grid>/       # icechunk repo dir
        <dest_root>/<institution>/<source>/<exp>/<variant>/<table>/<grid>.json   # kerchunk JSON sidecar

    Parameters
    ----------
    formats:
        Subset of ``("icechunk", "json")``. Default is both. The JSON path
        is the stock-tools-compatible read path; icechunk needs the
        custom :class:`aimip_catalog.intake_icechunk.IcechunkSource` driver
        but offers Zarr-v3 / transactional features.

    Returns
    -------
    dict
        ``{format_name: path}`` for each format that was emitted.
    """
    base = Path(dest_root) / store_key.as_path()
    vds, dropped, loaded = build_virtual_group(files)
    vds.attrs["aimip_store_key"] = store_key.as_path()

    out: dict[str, Path] = {}
    if "icechunk" in formats:
        persist_to_icechunk(vds, base, commit_msg=f"build: {store_key.as_path()}")
        out["icechunk"] = base
    if "json" in formats:
        # Skip kerchunk JSON for ZEP003-affected groups: when any variable
        # had to be eagerly loaded (Phase 2C retry), virtualizarr's
        # to_kerchunk(format="json") inlines the full data as base64 and
        # forces materialisation in memory. Measured on Ai2 day:
        # +~32 GiB peak RSS and +110 s wall vs icechunk-only, for a 11 GB
        # JSON output that's ~1.4x the raw data size. The icechunk leaf
        # still works for these groups (consumers need
        # aimip-intake-icechunk for them; documented in known_limitations).
        if loaded:
            logger.info(
                "store %s skipping kerchunk JSON sidecar — %d variable(s) "
                "loaded eagerly (would force in-memory materialisation)",
                store_key.as_path(), len(loaded),
            )
        else:
            out["json"] = persist_to_kerchunk_json(vds, base.with_suffix(".json"))

    if dropped:
        logger.warning("store %s dropped variables: %s", store_key.as_path(), dropped)
    if loaded:
        logger.info("store %s loaded variables (real data, not virtual): %s",
                    store_key.as_path(), loaded)
    return out


__all__ = [
    "DKRZ_ENDPOINT",
    "S3_BUCKET",
    "S3_URL_PREFIX",
    "VIRTUAL_AUTH",
    "coords_to_load",
    "build_virtual_group",
    "persist_to_icechunk",
    "persist_to_kerchunk_json",
    "open_icechunk_dataset",
    "dump_kerchunk_sidecar",
    "build_one_store",
]
