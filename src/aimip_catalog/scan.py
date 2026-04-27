"""Walk the local mirror, parse facets, group files into virtual-store buckets.

The grouping unit (one icechunk store) is
``(institution_id, source_id, experiment_id, variant_label, table_id, grid_label)``.
2D and 3D variables coexist in one store; per-variable time concat happens
inside :mod:`aimip_catalog.build`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

from aimip_catalog.facets import Facets, parse_aimip_path


class StoreKey(NamedTuple):
    """Unique key for a virtual store. Hashable, comparable, sortable."""

    institution_id: str
    source_id: str
    experiment_id: str
    variant_label: str
    table_id: str
    grid_label: str

    def as_path(self) -> str:
        """Render as a forward-slash-separated path component."""
        return "/".join(self)


def scan_mirror(
    root: Path | str,
    parser: Callable[[Path | str], object | None] = parse_aimip_path,
    pattern: str = "**/*.nc",
) -> list:
    """Recursively walk ``root`` matching ``pattern``, return parsed facets.

    Files for which ``parser`` returns ``None`` are dropped. The default
    parser is :func:`parse_aimip_path` (AI catalog scope); for reference
    data, pass ``parser=parse_reference_path``.
    """
    root_path = Path(root)
    out: list = []
    for p in sorted(root_path.glob(pattern)):
        if not p.is_file():
            continue
        f = parser(p)
        if f is not None:
            out.append(f)
    return out


def _store_key_from_facets(f: Facets) -> StoreKey:
    return StoreKey(
        institution_id=f.institution_id,
        source_id=f.source_id,
        experiment_id=f.experiment_id,
        variant_label=f.variant_label,
        table_id=f.table_id,
        grid_label=f.grid_label,
    )


def _version_rank(version: str) -> tuple[int, str]:
    """Sort key: real ``vYYYYMMDD`` stamps beat ``vNoversion`` placeholders.

    Returns a tuple comparable with ``max()`` such that any real version
    stamp ranks above ``vNoversion`` (or any other non-conforming string),
    and within real versions the lexicographic order coincides with
    chronological order (CMIP6 convention is ``vYYYYMMDD``).
    """
    if (
        len(version) == 9
        and version[0] == "v"
        and version[1:].isdigit()
    ):
        return (1, version)
    return (0, version)


def dedupe_latest_version(
    facets: Iterable[Facets],
) -> tuple[list[Facets], list[Facets]]:
    """Within each ``(StoreKey, variable_id, time_range)`` bucket, keep only
    the file with the highest version rank.

    AIMIP providers sometimes republish files under a newer ``vYYYYMMDD``
    stamp; both versions remain on disk. The catalog must use only the
    latest per logical chunk.

    Returns ``(kept, dropped)``. Order of ``kept`` matches first-seen order
    of unique chunks; order of ``dropped`` is insertion order.
    """
    best: dict[tuple, Facets] = {}
    dropped: list[Facets] = []
    for f in facets:
        key = (_store_key_from_facets(f), f.variable_id, f.time_range)
        existing = best.get(key)
        if existing is None:
            best[key] = f
        elif _version_rank(f.version) > _version_rank(existing.version):
            dropped.append(existing)
            best[key] = f
        else:
            dropped.append(f)
    return list(best.values()), dropped


def group_by_store(
    facets: Iterable[Facets],
    *,
    dedupe: bool = True,
) -> dict[StoreKey, list[Facets]]:
    """Bucket AI :class:`Facets` into per-store groups.

    By default, multi-version duplicates of the same logical chunk are
    resolved via :func:`dedupe_latest_version` (latest ``vYYYYMMDD`` wins).
    Pass ``dedupe=False`` to keep all files — useful only for diagnosing
    duplicate situations via :func:`find_duplicate_chunks`.

    Within each group, files are sorted by ``(variable_id, time_range_start)``
    so per-variable time concat is deterministic. Groups are returned in
    sorted ``StoreKey`` order so the YAML tree comes out deterministically.
    """
    if dedupe:
        facets, _ = dedupe_latest_version(facets)
    groups: dict[StoreKey, list[Facets]] = defaultdict(list)
    for f in facets:
        groups[_store_key_from_facets(f)].append(f)
    for key in groups:
        groups[key].sort(
            key=lambda x: (
                x.variable_id,
                x.time_range[0] if x.time_range is not None else "",
            )
        )
    return dict(sorted(groups.items()))


def summarise_groups(groups: dict[StoreKey, list[Facets]]) -> dict:
    """Per-institution store and file counts, plus a ``__total__`` row.

    Used by the batch builder for progress logging and by tests for
    smoke-checking the scanner output.
    """
    per_inst: dict[str, dict[str, int]] = defaultdict(lambda: {"stores": 0, "files": 0})
    for key, files in groups.items():
        per_inst[key.institution_id]["stores"] += 1
        per_inst[key.institution_id]["files"] += len(files)
    out: dict[str, dict[str, int]] = {k: dict(v) for k, v in sorted(per_inst.items())}
    out["__total__"] = {
        "stores": sum(v["stores"] for v in out.values()),
        "files": sum(v["files"] for v in out.values()),
    }
    return out


def find_duplicate_chunks(facets: Iterable[Facets]) -> dict[StoreKey, list[tuple]]:
    """Within each store, find files sharing a ``(variable_id, time_range)``.

    Operates on raw facets **before** dedupe — useful for reporting which
    files :func:`dedupe_latest_version` would drop. Empty result = no
    chunk-level conflicts in the input. Returns
    ``{store_key: [(variable_id, time_range, [paths])]}``.
    """
    by_key: dict[tuple, list[Facets]] = defaultdict(list)
    for f in facets:
        store_key = _store_key_from_facets(f)
        by_key[(store_key, f.variable_id, f.time_range)].append(f)
    out: dict[StoreKey, list[tuple]] = defaultdict(list)
    for (store_key, var, tr), files in by_key.items():
        if len(files) > 1:
            out[store_key].append((var, tr, sorted(f.raw_path for f in files)))
    return dict(out)


__all__ = [
    "StoreKey",
    "scan_mirror",
    "group_by_store",
    "summarise_groups",
    "find_duplicate_chunks",
    "dedupe_latest_version",
]
