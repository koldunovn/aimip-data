"""Tests for aimip_catalog.cli (the ``aimip-build`` console script).

Fast tests use synthetic Facets and ``capsys`` to drive the CLI in-process;
they cover dry-run output, error containment in ``build_one_logged``, and
the four-condition ``is_valid_resume`` check.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aimip_catalog.cli import (
    LOG_FILENAME,
    build_one_logged,
    is_valid_resume,
    main,
)
from aimip_catalog.facets import Facets
from aimip_catalog.scan import StoreKey


def _facets(**overrides) -> Facets:
    base = dict(
        mip_era="CMIP6",
        activity_id="AIMIP",
        institution_id="NVIDIA",
        source_id="cBottle-1-3",
        experiment_id="aimip",
        variant_label="r1i1p4f1",
        table_id="Amon",
        variable_id="tas",
        grid_label="gn",
        version="v20260323",
        time_range=("197810", "202412"),
        raw_path="/work/ab0995/a270088/AIMIP/minio_copy/ai-mip/some/file.nc",
    )
    base.update(overrides)
    return Facets(**base)


# ---------------------------------------------------------------------------
# Fast: dry-run + filter against the live mirror (cheap, just scans + prints)
# ---------------------------------------------------------------------------


def test_cli_dry_run_filter_nvidia(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc = main(
        [
            "--scope", "ai",
            "--filter", "NVIDIA",
            "--mirror-root", "/work/ab0995/a270088/AIMIP/minio_copy/ai-mip",
            "--catalog-root", str(tmp_path / "catalog"),
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "NVIDIA: 14 stores" in captured.out  # known live count from Task 4
    assert "--dry-run: no I/O performed." in captured.out
    # No files written
    assert not (tmp_path / "catalog").exists() or not any((tmp_path / "catalog").iterdir())


def test_cli_filter_no_match_returns_1(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc = main(
        [
            "--filter", "NoSuchInstitution",
            "--mirror-root", "/work/ab0995/a270088/AIMIP/minio_copy/ai-mip",
            "--catalog-root", str(tmp_path / "catalog"),
            "--dry-run",
        ]
    )
    assert rc == 1
    assert "no groups match --filter NoSuchInstitution" in capsys.readouterr().err


def test_cli_scope_reference_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """--scope reference scans + reports without building (no virtualization step)."""
    rc = main(
        [
            "--scope", "reference",
            "--mirror-root", "/work/ab0995/a270088/AIMIP/minio_copy/ai-mip",
            "--catalog-root", str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "ERA5: 38 files" in out
    assert "GPCP-SG: 1 files" in out


def test_cli_scope_reference_emits_yamls(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """--scope reference (no --dry-run) writes observations/<source>/catalog.yaml."""
    rc = main(
        [
            "--scope", "reference",
            "--mirror-root", "/work/ab0995/a270088/AIMIP/minio_copy/ai-mip",
            "--catalog-root", str(tmp_path),
        ]
    )
    assert rc == 0
    obs = tmp_path / "observations"
    assert (obs / "catalog.yaml").exists()
    assert (obs / "ERA5" / "catalog.yaml").exists()
    assert (obs / "GPCP-SG" / "catalog.yaml").exists()


def test_cli_invalid_formats_returns_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc = main(["--formats", "parquet,bogus", "--catalog-root", str(tmp_path), "--dry-run"])
    assert rc == 2
    assert "must be a subset" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# build_one_logged: error containment
# ---------------------------------------------------------------------------


def test_build_one_logged_records_failure_and_returns_failed(tmp_path: Path) -> None:
    """A bogus path triggers a build failure that's recorded in the log, not raised."""
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    bad_facets = [_facets(raw_path="/path/that/is/not/under/the/mirror.nc")]
    log_path = tmp_path / LOG_FILENAME
    status = build_one_logged(key, bad_facets, tmp_path / "catalog", log_path)
    assert status == "failed"
    # Log line written with full traceback
    line = log_path.read_text().strip()
    entry = json.loads(line)
    assert entry["store_key"] == key.as_path()
    assert entry["status"] == "failed"
    assert "error_type" in entry and entry["error_type"]
    assert "traceback" in entry and "Traceback" in entry["traceback"]


# ---------------------------------------------------------------------------
# is_valid_resume: 4-condition check
# ---------------------------------------------------------------------------


def test_is_valid_resume_returns_false_when_dest_missing(tmp_path: Path) -> None:
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    assert is_valid_resume(key, [_facets()], tmp_path, log={}) is False


def test_is_valid_resume_returns_false_without_log_entry(tmp_path: Path) -> None:
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    # Create dest dir non-empty (fake icechunk-ish files)
    dest = tmp_path / key.as_path()
    dest.mkdir(parents=True)
    (dest / "junk").write_text("x")
    assert is_valid_resume(key, [_facets()], tmp_path, log={}) is False


def test_is_valid_resume_returns_false_when_log_says_failed(tmp_path: Path) -> None:
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    dest = tmp_path / key.as_path()
    dest.mkdir(parents=True)
    (dest / "junk").write_text("x")
    log = {key.as_path(): {"store_key": key.as_path(), "status": "failed", "t_end": "2026-04-27T00:00:00+00:00"}}
    assert is_valid_resume(key, [_facets()], tmp_path, log=log) is False


@pytest.mark.slow
def test_is_valid_resume_true_after_real_build(
    tmp_path: Path, poc_built: dict, poc_files: list
) -> None:
    """A freshly-built store passes all 4 conditions."""
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")

    # poc_built["icechunk"] is at <root>/NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn
    # so the catalog_root is 6 levels up.
    catalog_root: Path = poc_built["icechunk"].parents[5]
    # Construct a log entry as if the build just finished now.
    import datetime as _dt
    now = _dt.datetime.now(_dt.UTC).isoformat()
    log = {
        key.as_path(): {
            "store_key": key.as_path(),
            "status": "succeeded",
            "t_start": now,
            "t_end": now,
        }
    }
    assert is_valid_resume(key, poc_files, catalog_root, log=log) is True


@pytest.mark.slow
def test_is_valid_resume_false_when_source_newer_than_log(
    tmp_path: Path, poc_built: dict, poc_files: list
) -> None:
    """If a source file's mtime > log's t_end, the store needs rebuild."""
    key = StoreKey("NVIDIA", "cBottle-1-3", "aimip", "r1i1p4f1", "Amon", "gn")
    catalog_root: Path = poc_built["icechunk"].parents[5]
    # Pretend the build finished in 1970.
    log = {
        key.as_path(): {
            "store_key": key.as_path(),
            "status": "succeeded",
            "t_start": "1970-01-01T00:00:00+00:00",
            "t_end": "1970-01-01T00:00:01+00:00",
        }
    }
    assert is_valid_resume(key, poc_files, catalog_root, log=log) is False
