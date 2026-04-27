"""Classic-Intake driver for icechunk virtual stores.

Provides :class:`IcechunkSource`, a thin :class:`intake.source.base.DataSource`
subclass so that the AIMIP catalog YAML tree can reference per-store
icechunk repos like::

    sources:
      gn:
        driver: aimip_catalog.intake_icechunk.IcechunkSource
        args:
          urlpath: s3://ai-mip/catalog/CMIP6/AIMIP/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn

and have ``cat['gn'].to_dask()`` return the merged ``xarray.Dataset`` whose
data variables are virtual references to ``s3://ai-mip/...`` source files.

No off-the-shelf ``intake-icechunk`` exists on PyPI as of 2026-04-27. The
closest project is ``charles-turner-1/intake-virtual-icechunk``, but it is
specifically a bridge for ``intake-esm`` datastores rather than the classic
hierarchical-YAML pattern this catalog uses, so we ship our own driver.

The driver works for both local-filesystem urlpaths (used during dev) and
``s3://`` urlpaths (the production catalog at ``s3://ai-mip/catalog/``).
Defaults assume the AIMIP S3 layout (DKRZ endpoint, anonymous, path-style)
and that virtual chunks point at ``s3://ai-mip/`` — override
``s3_options`` / ``virtual_chunk_auth`` for other deployments.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import icechunk
import xarray as xr
from intake.source.base import DataSource, Schema


# Defaults match aimip_catalog.build's persistence config.
# Note: icechunk.s3_storage (used here for the *repo's* storage) does NOT take
# `s3_compatible`. That kwarg lives on icechunk.s3_store, which configures the
# VirtualChunkContainer for chunk *reads* — already handled by build.py.
_AIMIP_S3_OPTIONS: dict[str, Any] = {
    "endpoint_url": "https://s3.eu-dkrz-1.dkrz.cloud",
    "anonymous": True,
    "force_path_style": True,
}
_AIMIP_VIRTUAL_AUTH: dict[str, None] = {"s3://ai-mip/": None}


class IcechunkSource(DataSource):
    """Open an icechunk repo as an ``xr.Dataset`` via the classic Intake API.

    Parameters
    ----------
    urlpath : str
        Path or URL of the icechunk repository. Either a local directory
        (``/path/to/store`` or ``file:///path/to/store``) or an S3
        location (``s3://bucket/prefix/...``).
    branch : str, default ``"main"``
        Icechunk branch to read.
    consolidated : bool, default ``False``
        Forwarded to ``xarray.open_zarr``. Icechunk doesn't write
        consolidated metadata; the default is correct.
    virtual_chunk_auth : dict[str, Any] | None
        ``{url_prefix: credentials}`` for any virtual chunk containers
        referenced by the repo. Defaults to anonymous read of
        ``s3://ai-mip/``.
    s3_options : dict | None
        Forwarded to :func:`icechunk.s3_storage` when ``urlpath`` is an
        ``s3://`` URL. Defaults to the DKRZ endpoint with anonymous +
        path-style.
    storage_options : dict | None
        Reserved for fsspec-backed paths (not used today; accepted for
        intake compatibility).
    metadata : dict | None
        Standard intake metadata dict (description, etc.).
    """

    name = "icechunk"
    container = "xarray"
    version = "0.1"
    partition_access = False

    def __init__(
        self,
        urlpath: str,
        branch: str = "main",
        consolidated: bool = False,
        virtual_chunk_auth: dict[str, Any] | None = None,
        s3_options: dict[str, Any] | None = None,
        storage_options: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        super().__init__(storage_options=storage_options, metadata=metadata)
        self.urlpath = urlpath
        self.branch = branch
        self.consolidated = consolidated
        self.virtual_chunk_auth = (
            dict(virtual_chunk_auth) if virtual_chunk_auth is not None else dict(_AIMIP_VIRTUAL_AUTH)
        )
        self.s3_options = dict(s3_options) if s3_options is not None else dict(_AIMIP_S3_OPTIONS)
        # Cache the opened dataset so `.discover()` then `.to_dask()` doesn't reopen.
        self._ds: xr.Dataset | None = None

    # -- icechunk storage construction -----------------------------------

    def _make_storage(self) -> icechunk.Storage:
        url = str(self.urlpath)
        if url.startswith("s3://"):
            parsed = urlparse(url)
            bucket = parsed.netloc
            prefix = parsed.path.lstrip("/") or None
            return icechunk.s3_storage(bucket=bucket, prefix=prefix, **self.s3_options)
        # Local filesystem: accept both file:// URLs and bare paths.
        if url.startswith("file://"):
            url = url[len("file://"):]
        return icechunk.local_filesystem_storage(url)

    def _open_dataset(self) -> xr.Dataset:
        """Open the icechunk repo and return an ``xr.Dataset``.

        Always returns a fresh read-only session so callers can hold onto
        the dataset across multiple opens without risking commit conflicts.
        """
        storage = self._make_storage()
        try:
            repo = icechunk.Repository.open(
                storage, authorize_virtual_chunk_access=self.virtual_chunk_auth
            )
        except icechunk.IcechunkError as exc:
            # Surface a clean error for the common "wrong path / not a repo" case.
            raise FileNotFoundError(
                f"could not open icechunk repository at {self.urlpath!r}: {exc}"
            ) from exc
        session = repo.readonly_session(self.branch)
        return xr.open_zarr(session.store, zarr_format=3, consolidated=self.consolidated)

    # -- intake DataSource interface -------------------------------------

    def _get_schema(self) -> Schema:
        if self._ds is None:
            self._ds = self._open_dataset()
        ds = self._ds
        return Schema(
            datashape=None,
            dtype=None,
            shape=tuple(ds.sizes.values()),
            npartitions=1,
            extra_metadata={
                "data_vars": sorted(ds.data_vars),
                "coords": sorted(ds.coords),
                "dims": dict(ds.sizes),
                "attrs": dict(ds.attrs),
            },
        )

    def read(self) -> xr.Dataset:
        """Return a fully-loaded ``xr.Dataset`` (forces all data into memory)."""
        return self._open_dataset().load()

    def to_dask(self) -> xr.Dataset:
        """Return a lazy ``xr.Dataset`` whose data variables are dask-backed."""
        return self._open_dataset()

    discover = _get_schema
    read_chunked = to_dask

    def close(self) -> None:
        if self._ds is not None:
            self._ds.close()
            self._ds = None


__all__ = ["IcechunkSource"]
