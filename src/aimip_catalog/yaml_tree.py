"""Emit a hierarchical Intake YAML catalog tree from grouped AIMIP facets.

Tree layout (one ``catalog.yaml`` per intermediate node, two leaves per
``(table, grid)`` group)::

    <catalog_root>/CMIP6/catalog.yaml
                  └── AIMIP/catalog.yaml
                      └── <institution>/catalog.yaml
                          └── <source>/catalog.yaml
                              └── <experiment>/catalog.yaml
                                  └── <variant>/catalog.yaml
                                      └── <table>/catalog.yaml   ← grid leaves live here
                                          ├── sources.<grid>           (kerchunk JSON, stock-tools default)
                                          └── sources.<grid>_icechunk  (icechunk + IcechunkSource driver)

Intermediate nodes use ``intake.catalog.local.YAMLFileCatalog`` with a
``{{ CATALOG_DIR }}`` template path so the tree is relocatable. Leaves
contain auto-derived metadata (variable list, time range, source-file
count, version) for browsability.

The ``store_root`` parameter is the URL prefix where the icechunk repos
and JSON sidecars actually live (e.g. ``file:///work/.../catalog`` for
local dev, ``s3://ai-mip/catalog`` for production). The kerchunk leaf's
``target_protocol``/``target_options`` are derived from it; ``remote_*``
options always point at the public DKRZ endpoint anonymously.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from aimip_catalog.facets import Facets
from aimip_catalog.scan import StoreKey

logger = logging.getLogger(__name__)


DKRZ_ENDPOINT = "https://s3.eu-dkrz-1.dkrz.cloud"

CATALOG_DIR_TEMPLATE = "{{ CATALOG_DIR }}"
INTERMEDIATE_DRIVER = "intake.catalog.local.YAMLFileCatalog"
KERCHUNK_LEAF_DRIVER = "intake_xarray.xzarr.ZarrSource"
ICECHUNK_LEAF_DRIVER = "aimip_catalog.intake_icechunk.IcechunkSource"

# Levels of the AIMIP hierarchy below the activity (CMIP6/AIMIP root).
# Each entry is the StoreKey field that names the level.
HIERARCHY = (
    "institution_id",
    "source_id",
    "experiment_id",
    "variant_label",
    "table_id",
)


# ---------------------------------------------------------------------------
# Store-root parsing: file:// vs s3://
# ---------------------------------------------------------------------------


def _parse_store_root(store_root: str) -> tuple[str, str, dict[str, Any]]:
    """Translate ``store_root`` into ``(fo_prefix, target_protocol, target_options)``.

    ``fo_prefix`` is what gets concatenated with the per-store relative
    path to form the kerchunk ``fo`` URL/path.

    Patterns:

    * ``file:///abs/path`` → ``/abs/path``, ``target_protocol="file"``,
      ``target_options={asynchronous: True}``
    * ``s3://bucket/prefix`` → ``s3://bucket/prefix``,
      ``target_protocol="s3"``, ``target_options={anon: True,
      endpoint_url: DKRZ_ENDPOINT, asynchronous: True}``
    * bare absolute path → treated as ``file://``
    """
    s = store_root.rstrip("/")
    if s.startswith("file://"):
        return s[len("file://"):], "file", {"asynchronous": True}
    if s.startswith("s3://"):
        return s, "s3", {
            "anon": True,
            "endpoint_url": DKRZ_ENDPOINT,
            "asynchronous": True,
        }
    return s, "file", {"asynchronous": True}


# ---------------------------------------------------------------------------
# Hierarchy + leaf-metadata construction
# ---------------------------------------------------------------------------


def _hierarchy_path(key: StoreKey) -> tuple[str, ...]:
    """Filesystem segments below ``<catalog_root>/CMIP6/AIMIP/``."""
    return tuple(getattr(key, lvl) for lvl in HIERARCHY)


def _leaf_metadata(key: StoreKey, files: list[Facets]) -> dict[str, Any]:
    """Auto-derived metadata block for one leaf entry."""
    variables = sorted({f.variable_id for f in files})
    versions = sorted({f.version for f in files})
    time_pairs = [f.time_range for f in files if f.time_range]
    if time_pairs:
        time_min = min(p[0] for p in time_pairs)
        time_max = max(p[1] for p in time_pairs)
    else:
        time_min = time_max = None
    return {
        "store_key": key.as_path(),
        "mip_era": "CMIP6",
        "activity_id": "AIMIP",
        "institution_id": key.institution_id,
        "source_id": key.source_id,
        "experiment_id": key.experiment_id,
        "variant_label": key.variant_label,
        "table_id": key.table_id,
        "grid_label": key.grid_label,
        "version": versions[0] if len(versions) == 1 else "mixed",
        "time_range": [time_min, time_max] if time_min is not None else None,
        "variables": variables,
        "source_files_count": len(files),
    }


def _kerchunk_leaf_entry(
    key: StoreKey,
    metadata: dict[str, Any],
    fo_prefix: str,
    target_protocol: str,
    target_options: dict[str, Any],
) -> dict[str, Any]:
    fo = f"{fo_prefix}/{key.as_path()}.json"
    description = (
        f"{key.source_id} / {key.experiment_id} / {key.variant_label} / "
        f"{key.table_id} / {key.grid_label} (kerchunk JSON, stock-tools)"
    )
    return {
        "driver": KERCHUNK_LEAF_DRIVER,
        "args": {
            "urlpath": "reference://",
            "backend_kwargs": {
                "storage_options": {
                    "fo": fo,
                    "target_protocol": target_protocol,
                    "target_options": target_options,
                    "remote_protocol": "s3",
                    "remote_options": {
                        "anon": True,
                        "endpoint_url": DKRZ_ENDPOINT,
                        "asynchronous": True,
                    },
                    "asynchronous": True,
                },
                "consolidated": False,
            },
        },
        "description": description,
        "metadata": metadata,
    }


def _icechunk_leaf_entry(
    key: StoreKey,
    metadata: dict[str, Any],
    store_root: str,
) -> dict[str, Any]:
    urlpath = f"{store_root.rstrip('/')}/{key.as_path()}"
    description = (
        f"{key.source_id} / {key.experiment_id} / {key.variant_label} / "
        f"{key.table_id} / {key.grid_label} (icechunk, requires aimip-intake-icechunk)"
    )
    return {
        "driver": ICECHUNK_LEAF_DRIVER,
        "args": {"urlpath": urlpath},
        "description": description,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# YAML I/O helpers
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # PyYAML escapes the {{ CATALOG_DIR }} braces by default; force plain
    # quoted strings so the template variable survives a round-trip.
    yaml_text = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, width=120)
    path.write_text(yaml_text)


def _intermediate_yaml(children: dict[str, str], description: str) -> dict[str, Any]:
    """Build a YAML body that references child catalog files via {{ CATALOG_DIR }}."""
    sources = {}
    for child_name, child_filename in sorted(children.items()):
        sources[child_name] = {
            "driver": INTERMEDIATE_DRIVER,
            "args": {"path": f"{CATALOG_DIR_TEMPLATE}/{child_filename}"},
            "description": child_name,
        }
    return {"sources": sources, "metadata": {"description": description}}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def emit_tree(
    groups: dict[StoreKey, list[Facets]],
    catalog_root: Path | str,
    store_root: str,
) -> dict[str, int]:
    """Emit the AIMIP YAML catalog tree under ``catalog_root``.

    Parameters
    ----------
    groups:
        Output of :func:`aimip_catalog.scan.group_by_store`. Each ``StoreKey``
        becomes a pair of leaves (``<grid>`` + ``<grid>_icechunk``) inside the
        leaf ``catalog.yaml``.
    catalog_root:
        Local directory where ``catalog.yaml`` files land. Created if missing.
    store_root:
        URL prefix where the icechunk repos and ``.json`` sidecars
        actually live (the ``urlpath`` field of leaf entries). Either a
        ``file://`` URL or ``s3://...`` URL.

    Returns
    -------
    dict
        Counts of files written: ``{"intermediate": N, "leaf": M, "total": ...}``.

    The function is idempotent: re-running with the same arguments overwrites
    the YAMLs in place, no merge step. Callers wanting to re-emit with a
    different ``store_root`` (e.g. swap ``file://`` to ``s3://`` after sync)
    just call again.
    """
    catalog_root = Path(catalog_root)
    fo_prefix, target_protocol, target_options = _parse_store_root(store_root)

    # Bucket groups by their full hierarchy path under CMIP6/AIMIP/.
    # by_table[(inst, src, exp, var, tab)] -> {grid_label: (StoreKey, files)}
    by_table: dict[tuple[str, ...], dict[str, tuple[StoreKey, list[Facets]]]] = defaultdict(dict)
    for key, files in groups.items():
        by_table[_hierarchy_path(key)][key.grid_label] = (key, files)

    counts = {"intermediate": 0, "leaf": 0}

    # 1. Leaf YAMLs (one per (institution, source, experiment, variant, table))
    for path, grids in by_table.items():
        leaf_dir = catalog_root.joinpath("CMIP6", "AIMIP", *path)
        sources: dict[str, Any] = {}
        for grid_label in sorted(grids):
            key, files = grids[grid_label]
            metadata = _leaf_metadata(key, files)
            sources[grid_label] = _kerchunk_leaf_entry(
                key, metadata, fo_prefix, target_protocol, target_options
            )
            sources[f"{grid_label}_icechunk"] = _icechunk_leaf_entry(
                key, metadata, store_root.rstrip("/")
            )
        leaf_yaml = {
            "sources": sources,
            "metadata": {
                "description": (
                    f"{path[0]} / {path[1]} / {path[2]} / {path[3]} / {path[4]} — "
                    f"{len(grids)} grid(s); two intake leaves per grid (default kerchunk JSON, "
                    f"alternate icechunk)."
                ),
            },
        }
        _write_yaml(leaf_dir / "catalog.yaml", leaf_yaml)
        counts["leaf"] += 1

    # 2. Intermediate YAMLs — one per non-leaf node up to and including
    # the activity_id (AIMIP/catalog.yaml), and the mip_era root
    # (CMIP6/catalog.yaml). Compute children sets bottom-up.
    children_at: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for path in by_table:
        # Build set of children for every prefix of `path`
        for depth in range(len(path)):
            children_at[path[:depth]].add(path[depth])

    # Below the AIMIP node (activity), levels are: empty () = AIMIP itself,
    # then one for each level going down. We also need a CMIP6 root above AIMIP.
    # Emit each intermediate YAML.

    for prefix, children in children_at.items():
        # `prefix` is a tuple of segments below CMIP6/AIMIP/
        intermediate_dir = catalog_root.joinpath("CMIP6", "AIMIP", *prefix)
        # Build child entries: each child lives at <prefix>/<child>/catalog.yaml
        children_dict = {child: f"{child}/catalog.yaml" for child in sorted(children)}
        description_path = "AIMIP" if not prefix else "AIMIP / " + " / ".join(prefix)
        body = _intermediate_yaml(children_dict, description=f"AIMIP catalog node: {description_path}")
        _write_yaml(intermediate_dir / "catalog.yaml", body)
        counts["intermediate"] += 1

    # 3. CMIP6 root: one entry pointing at AIMIP/catalog.yaml.
    cmip6_root = catalog_root / "CMIP6" / "catalog.yaml"
    _write_yaml(
        cmip6_root,
        _intermediate_yaml(
            {"AIMIP": "AIMIP/catalog.yaml"},
            description="CMIP6 mip_era root (currently only AIMIP activity is populated)",
        ),
    )
    counts["intermediate"] += 1

    counts["total"] = counts["intermediate"] + counts["leaf"]
    logger.info("emit_tree wrote %d intermediate + %d leaf YAMLs", counts["intermediate"], counts["leaf"])
    return counts


__all__ = [
    "DKRZ_ENDPOINT",
    "HIERARCHY",
    "emit_tree",
]
