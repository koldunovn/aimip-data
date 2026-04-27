"""``aimip-build`` console script: scan, group, build, emit catalog YAMLs.

Single-process, serial. Per-group try/except with full traceback logging
to ``<catalog_root>/_build_log.jsonl`` so one bad file doesn't kill a
multi-hour run. ``--resume`` skips groups that pass a 4-condition validity
check (dest dir non-empty, icechunk repo opens, latest commit message
starts with ``build:``, log entry status=succeeded with ``t_end`` newer
than every source file's ``mtime``).

After the loop, :func:`emit_tree` runs over **only the succeeded groups**
— failed groups remain in the log for inspection but are dropped from the
emitted YAMLs so the catalog tree never references a half-built store.

Out of scope for v1 (➕ follow-ups if needed):

* ``--workers N`` parallelism (icechunk + virtualizarr concurrency story
  needs a closer look first)
* hierarchical ``--filter inst/src/...`` (single-institution is enough)
* ``--scope reference`` (Task 10 will add ERA5 / GPCP-SG)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any

from aimip_catalog.build import VIRTUAL_AUTH, build_one_store
from aimip_catalog.facets import parse_aimip_path, parse_reference_path
from aimip_catalog.scan import StoreKey, group_by_store, scan_mirror, summarise_groups
from aimip_catalog.yaml_tree import emit_reference_tree, emit_tree

logger = logging.getLogger(__name__)


DEFAULT_MIRROR_ROOT = Path("/work/ab0995/a270088/AIMIP/minio_copy/ai-mip")
DEFAULT_CATALOG_ROOT = Path("/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/catalog")
BUILD_COMMIT_PREFIX = "build:"
LOG_FILENAME = "_build_log.jsonl"


# ---------------------------------------------------------------------------
# Pre-flight + log I/O
# ---------------------------------------------------------------------------


def _check_no_aws_creds() -> None:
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


def _load_log(path: Path) -> dict[str, dict[str, Any]]:
    """Read JSONL log; later entries shadow earlier (one final state per store_key)."""
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("ignoring malformed log line: %s", line[:120])
            continue
        if "store_key" in entry:
            out[entry["store_key"]] = entry
    return out


def _append_log(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


# ---------------------------------------------------------------------------
# Resume validity (4 conditions, all must hold)
# ---------------------------------------------------------------------------


def is_valid_resume(
    store_key: StoreKey,
    files: list,
    catalog_root: Path,
    log: dict[str, dict[str, Any]],
) -> bool:
    """Return True iff a previous successful build of ``store_key`` is still trustworthy.

    Four conditions, all required:

    1. ``catalog_root/<store_key>/`` exists and is non-empty
    2. ``icechunk.Repository.open(storage)`` succeeds AND the latest commit
       on ``main`` has a message starting with ``"build:"``
    3. ``_build_log.jsonl`` has a ``status="succeeded"`` entry for this
       ``store_key``
    4. The log entry's ``t_end`` is newer than every source file's ``mtime``

    Failure to meet any condition triggers a rebuild.
    """
    import icechunk

    key_str = store_key.as_path()
    dest = catalog_root / key_str

    # (1) dest non-empty
    if not dest.is_dir() or not any(dest.iterdir()):
        return False

    # (3) log says succeeded
    entry = log.get(key_str)
    if entry is None or entry.get("status") != "succeeded":
        return False

    # (2) icechunk opens + latest commit message
    try:
        storage = icechunk.local_filesystem_storage(str(dest))
        repo = icechunk.Repository.open(storage, authorize_virtual_chunk_access=VIRTUAL_AUTH)
        ancestry = list(repo.ancestry(branch="main"))
        if not ancestry:
            return False
        latest_msg = (ancestry[0].message or "").strip()
        if not latest_msg.startswith(BUILD_COMMIT_PREFIX):
            return False
    except Exception:
        return False

    # (4) t_end newer than every source mtime
    t_end_str = entry.get("t_end")
    if not t_end_str:
        return False
    try:
        t_end = _dt.datetime.fromisoformat(t_end_str)
    except ValueError:
        return False
    for f in files:
        try:
            mtime = _dt.datetime.fromtimestamp(
                Path(f.raw_path).stat().st_mtime, tz=_dt.UTC
            )
        except OSError:
            # Source file vanished — treat as needs-rebuild (scan_mirror would have removed it though)
            return False
        if mtime > t_end:
            return False

    return True


# ---------------------------------------------------------------------------
# Build one group with logging
# ---------------------------------------------------------------------------


def build_one_logged(
    store_key: StoreKey,
    files: list,
    catalog_root: Path,
    log_path: Path,
    *,
    formats: tuple[str, ...] = ("icechunk", "json"),
) -> str:
    """Wrap :func:`build_one_store` with try/except + JSONL logging.

    Returns ``"succeeded"`` or ``"failed"``. Never raises — one bad group
    must not kill a multi-hour batch run.
    """
    t_start = _dt.datetime.now(_dt.UTC)
    entry: dict[str, Any] = {
        "store_key": store_key.as_path(),
        "files_count": len(files),
        "t_start": t_start.isoformat(),
    }
    try:
        paths = build_one_store(store_key, files, catalog_root, formats=formats)
        t_end = _dt.datetime.now(_dt.UTC)
        entry.update(
            status="succeeded",
            t_end=t_end.isoformat(),
            paths={k: str(v) for k, v in paths.items()},
        )
        _append_log(log_path, entry)
        return "succeeded"
    except Exception as exc:
        t_end = _dt.datetime.now(_dt.UTC)
        entry.update(
            status="failed",
            t_end=t_end.isoformat(),
            error_type=type(exc).__name__,
            error_message=str(exc),
            traceback=traceback.format_exc(),
        )
        _append_log(log_path, entry)
        logger.warning("build failed for %s: %s", store_key.as_path(), exc)
        return "failed"


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aimip-build",
        description="Build the AIMIP virtual catalog (icechunk + kerchunk JSON).",
    )
    p.add_argument("--mirror-root", type=Path, default=DEFAULT_MIRROR_ROOT)
    p.add_argument("--catalog-root", type=Path, default=DEFAULT_CATALOG_ROOT)
    p.add_argument(
        "--store-url-root",
        default=None,
        help="URL prefix for stores in emitted YAMLs. "
        "Default: file://<catalog-root>. After S3 sync, re-emit with "
        "--emit-only --store-url-root s3://ai-mip/catalog.",
    )
    p.add_argument(
        "--scope",
        choices=("ai", "reference"),
        default="ai",
        help="Which catalog to build. v1 only supports 'ai'; 'reference' is Task 10.",
    )
    p.add_argument(
        "--filter",
        dest="filter_inst",
        metavar="INST",
        help="Build only this institution_id (e.g. NVIDIA). v1: single institution only.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip groups whose previous build is still valid (4-condition check).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned actions and group counts; perform no I/O.",
    )
    p.add_argument(
        "--emit-only",
        action="store_true",
        help="Skip the build step; only re-emit the YAML tree from existing stores.",
    )
    p.add_argument(
        "--formats",
        default="icechunk,json",
        help="Comma-separated subset of {icechunk,json} (default: both).",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _run_reference(args: argparse.Namespace, catalog_root: Path) -> int:
    """Reference catalog: scan + emit, no build step (raw NetCDFs, no virtualization).

    The leaf URLs use ``--store-url-root`` if it points at a bucket-style root
    (``s3://ai-mip`` or ``file:///work/.../ai-mip``), otherwise they default to
    ``s3://ai-mip`` so the catalog is portable.
    """
    print(f"scanning mirror: {args.mirror_root}  (parser=parse_reference_path)")
    refs = scan_mirror(args.mirror_root, parser=parse_reference_path)
    if not refs:
        print("no reference files found", file=sys.stderr)
        return 1

    # Choose data_root_url. Default to s3://ai-mip; if --store-url-root looks like
    # a bucket root (file://.../ai-mip) we use that instead so local-dev works.
    if args.store_url_root and args.store_url_root.rstrip("/").endswith("ai-mip"):
        data_root_url = args.store_url_root.rstrip("/")
    elif args.store_url_root and args.store_url_root.startswith(("s3://", "file://")):
        # Use as-is even if it doesn't end with /ai-mip (caller knows what they want)
        data_root_url = args.store_url_root.rstrip("/")
    else:
        data_root_url = "s3://ai-mip"

    from collections import Counter
    by_source = Counter(r.source_id for r in refs)
    print(f"plan: {sum(by_source.values())} reference files; data_root_url={data_root_url}")
    for s, n in sorted(by_source.items()):
        print(f"  {s}: {n} files")

    if args.dry_run:
        print("--dry-run: no I/O performed.")
        return 0

    catalog_root.mkdir(parents=True, exist_ok=True)
    counts = emit_reference_tree(refs, catalog_root, data_root_url=data_root_url)
    print(
        f"\nemit_reference_tree: wrote {counts['intermediate']} intermediate + "
        f"{counts['leaf']} leaf YAMLs under {catalog_root / 'observations'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    _check_no_aws_creds()

    catalog_root: Path = args.catalog_root
    store_url_root: str = args.store_url_root or f"file://{catalog_root}"
    formats = tuple(s.strip() for s in args.formats.split(",") if s.strip())
    if not all(f in {"icechunk", "json"} for f in formats):
        print(f"--formats must be a subset of icechunk,json (got {args.formats!r})", file=sys.stderr)
        return 2

    if args.scope == "reference":
        return _run_reference(args, catalog_root)

    print(f"scanning mirror: {args.mirror_root}")
    facets = scan_mirror(args.mirror_root, parser=parse_aimip_path)
    groups = group_by_store(facets)
    if args.filter_inst:
        groups = {k: v for k, v in groups.items() if k.institution_id == args.filter_inst}
        if not groups:
            print(f"no groups match --filter {args.filter_inst}", file=sys.stderr)
            return 1
    summary = summarise_groups(groups)
    total = summary["__total__"]
    print(f"plan: {total['stores']} stores / {total['files']} files")
    for inst, c in summary.items():
        if inst != "__total__":
            print(f"  {inst}: {c['stores']} stores / {c['files']} files")
    print(f"catalog-root:    {catalog_root}")
    print(f"store-url-root:  {store_url_root}")
    print(f"formats:         {formats}")

    if args.dry_run:
        print("--dry-run: no I/O performed.")
        return 0

    catalog_root.mkdir(parents=True, exist_ok=True)
    log_path = catalog_root / LOG_FILENAME
    log = _load_log(log_path)

    succeeded_keys: list[StoreKey] = []
    failed = skipped = 0

    if not args.emit_only:
        for i, (key, files) in enumerate(groups.items(), 1):
            if args.resume and is_valid_resume(key, files, catalog_root, log):
                logger.info("[%d/%d] skip (resume): %s", i, len(groups), key.as_path())
                skipped += 1
                succeeded_keys.append(key)
                continue
            logger.info(
                "[%d/%d] build: %s (%d files)", i, len(groups), key.as_path(), len(files)
            )
            status = build_one_logged(
                key, files, catalog_root, log_path, formats=formats
            )
            if status == "succeeded":
                succeeded_keys.append(key)
            else:
                failed += 1
        print(
            f"\nbuild summary: {len(succeeded_keys)} succeeded "
            f"({skipped} resumed), {failed} failed, {len(groups)} total"
        )
    else:
        # Trust the in-memory groups dict; --emit-only assumes prior runs already built.
        succeeded_keys = list(groups.keys())

    succeeded_groups = {k: groups[k] for k in succeeded_keys}
    if not succeeded_groups:
        print("no succeeded groups; not emitting YAML tree", file=sys.stderr)
        return 1

    print(f"\nemit_tree: {len(succeeded_groups)} groups → {catalog_root}")
    counts = emit_tree(succeeded_groups, catalog_root, store_url_root)
    print(f"  wrote {counts['intermediate']} intermediate + {counts['leaf']} leaf YAMLs")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "DEFAULT_MIRROR_ROOT",
    "DEFAULT_CATALOG_ROOT",
    "is_valid_resume",
    "build_one_logged",
    "main",
]
