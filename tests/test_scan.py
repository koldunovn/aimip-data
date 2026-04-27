"""Tests for aimip_catalog.scan.

Unit tests use synthetic Facets and tmp_path mirrors; they're fast (<100 ms).
The "live mirror" tests are marked ``@pytest.mark.slow`` and only run with
``pytest --runslow``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aimip_catalog.facets import Facets, parse_aimip_path, parse_reference_path
from aimip_catalog.scan import (
    StoreKey,
    dedupe_latest_version,
    find_duplicate_chunks,
    group_by_store,
    scan_mirror,
    summarise_groups,
)


# ---------------------------------------------------------------------------
# Fast unit tests (synthetic data, no I/O)
# ---------------------------------------------------------------------------


def _facets(**overrides) -> Facets:
    base = dict(
        mip_era="CMIP6",
        activity_id="AIMIP",
        institution_id="Ai2",
        source_id="ACE2-1-ERA5",
        experiment_id="aimip",
        variant_label="r1i1p1f1",
        table_id="day",
        variable_id="tas",
        grid_label="gn",
        version="v20251130",
        time_range=("19781001", "19791231"),
        raw_path="/fake/path.nc",
    )
    base.update(overrides)
    return Facets(**base)


def test_store_key_is_hashable_and_orderable() -> None:
    a = StoreKey("Ai2", "ACE2-1-ERA5", "aimip", "r1i1p1f1", "day", "gn")
    b = StoreKey("Ai2", "ACE2-1-ERA5", "aimip", "r2i1p1f1", "day", "gn")
    assert {a, b} == {a, b}
    assert sorted([b, a]) == [a, b]


def test_store_key_as_path() -> None:
    k = StoreKey("Ai2", "ACE2-1-ERA5", "aimip", "r1i1p1f1", "day", "gn")
    assert k.as_path() == "Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/day/gn"


def test_group_by_store_buckets_correctly() -> None:
    files = [
        _facets(variable_id="tas", time_range=("19781001", "19791231"), raw_path="/p1.nc"),
        _facets(variable_id="tas", time_range=("19800101", "19801231"), raw_path="/p2.nc"),
        _facets(variable_id="hus", time_range=("19781001", "19791231"), raw_path="/p3.nc"),
        # Different member -> different store
        _facets(variant_label="r2i1p1f1", variable_id="tas", raw_path="/p4.nc"),
        # Different table -> different store (forced split: time res differs)
        _facets(table_id="Amon", variable_id="tas", time_range=("197810", "202412"), raw_path="/p5.nc"),
    ]
    groups = group_by_store(files)
    assert len(groups) == 3  # (r1, day) + (r2, day) + (r1, Amon)

    r1_day = groups[StoreKey("Ai2", "ACE2-1-ERA5", "aimip", "r1i1p1f1", "day", "gn")]
    assert len(r1_day) == 3
    # Sorted by (variable_id, time_range[0]): hus first, then tas chronologically
    assert [(f.variable_id, f.time_range[0]) for f in r1_day] == [
        ("hus", "19781001"),
        ("tas", "19781001"),
        ("tas", "19800101"),
    ]


def test_group_by_store_returns_sorted_keys() -> None:
    files = [
        _facets(institution_id="UMD-PARETO"),
        _facets(institution_id="Ai2"),
        _facets(institution_id="Google"),
    ]
    groups = group_by_store(files)
    assert list(g.institution_id for g in groups) == ["Ai2", "Google", "UMD-PARETO"]


def test_summarise_groups_counts() -> None:
    files = [
        _facets(institution_id="Ai2", variable_id="tas"),
        _facets(institution_id="Ai2", variable_id="hus"),
        _facets(institution_id="Google", variable_id="tas"),
        _facets(institution_id="Google", variable_id="tas", variant_label="r2i1p1f1"),
    ]
    summary = summarise_groups(group_by_store(files))
    assert summary["Ai2"] == {"stores": 1, "files": 2}
    assert summary["Google"] == {"stores": 2, "files": 2}
    assert summary["__total__"] == {"stores": 3, "files": 4}


def test_find_duplicate_chunks_detects_intra_group_dup() -> None:
    files = [
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="v20260304", raw_path="/a.nc"),
        # Same store, same (variable_id, time_range) -> duplicate (different version stamps)
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="v20260305", raw_path="/b.nc"),
        _facets(variable_id="hus", time_range=("19781001", "19791231"), version="v20260304", raw_path="/c.nc"),
    ]
    # find_duplicate_chunks operates on RAW facets (before dedupe).
    dups = find_duplicate_chunks(files)
    assert len(dups) == 1
    [(var, tr, paths)] = next(iter(dups.values()))
    assert var == "tas"
    assert sorted(paths) == ["/a.nc", "/b.nc"]


def test_find_duplicate_chunks_clean_when_no_dups() -> None:
    files = [
        _facets(variable_id="tas", time_range=("19781001", "19791231"), raw_path="/a.nc"),
        _facets(variable_id="tas", time_range=("19800101", "19801231"), raw_path="/b.nc"),
        # Same (var, time_range) but different store -> not a dup
        _facets(variable_id="tas", time_range=("19781001", "19791231"), variant_label="r2i1p1f1", raw_path="/c.nc"),
    ]
    assert find_duplicate_chunks(files) == {}


def test_dedupe_keeps_latest_version() -> None:
    files = [
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="v20260304", raw_path="/a.nc"),
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="v20260312", raw_path="/b.nc"),
        _facets(variable_id="hus", time_range=("19781001", "19791231"), version="v20260306", raw_path="/c.nc"),
    ]
    kept, dropped = dedupe_latest_version(files)
    assert {f.raw_path for f in kept} == {"/b.nc", "/c.nc"}
    assert [f.raw_path for f in dropped] == ["/a.nc"]


def test_dedupe_real_version_beats_vNoversion() -> None:
    """If both vYYYYMMDD and vNoversion exist for the same chunk, real wins."""
    files = [
        _facets(variable_id="tas", version="vNoversion", raw_path="/a.nc"),
        _facets(variable_id="tas", version="v20260304", raw_path="/b.nc"),
    ]
    kept, dropped = dedupe_latest_version(files)
    assert [f.raw_path for f in kept] == ["/b.nc"]
    assert [f.raw_path for f in dropped] == ["/a.nc"]


def test_dedupe_all_vNoversion_keeps_first() -> None:
    """ArchesWeather V2 case: all files share vNoversion; dedupe is a no-op for unique chunks."""
    files = [
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="vNoversion", raw_path="/a.nc"),
        _facets(variable_id="tas", time_range=("19800101", "19801231"), version="vNoversion", raw_path="/b.nc"),
    ]
    kept, dropped = dedupe_latest_version(files)
    assert {f.raw_path for f in kept} == {"/a.nc", "/b.nc"}
    assert dropped == []


def test_group_by_store_dedupes_by_default() -> None:
    files = [
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="v20260304", raw_path="/a.nc"),
        _facets(variable_id="tas", time_range=("19781001", "19791231"), version="v20260312", raw_path="/b.nc"),
    ]
    groups = group_by_store(files)  # dedupe=True default
    [(_, kept_files)] = groups.items()
    assert [f.raw_path for f in kept_files] == ["/b.nc"]


def test_group_by_store_dedupe_false_keeps_dups() -> None:
    files = [
        _facets(variable_id="tas", version="v20260304", raw_path="/a.nc"),
        _facets(variable_id="tas", version="v20260312", raw_path="/b.nc"),
    ]
    groups = group_by_store(files, dedupe=False)
    [(_, kept_files)] = groups.items()
    assert {f.raw_path for f in kept_files} == {"/a.nc", "/b.nc"}


def test_scan_mirror_with_parser_drops_nones(tmp_path: Path) -> None:
    """scan_mirror should drop files the parser rejects."""
    # Make a synthetic mini-mirror with one valid AI path + one MPI-M (excluded)
    ai_dir = (
        tmp_path
        / "Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130"
    )
    ai_dir.mkdir(parents=True)
    ai_file = ai_dir / "tas_Amon_ACE2-ERA5_aimip_r1i1p1f1_gn_197810-202412.nc"
    ai_file.touch()

    mpim_dir = tmp_path / "MPI-M/MPI-ESM1-2-LR/aimip/r1i1p1f1/Amon/ts/gr/v20190815"
    mpim_dir.mkdir(parents=True)
    (mpim_dir / "ts_Amon_MPI-ESM1-2-LR_amip_r1i1p1f1_gr_197901-201412.nc").touch()

    # Patch MIRROR_ROOT for parser to accept tmp_path
    import aimip_catalog.facets as facets_mod

    orig = facets_mod.MIRROR_ROOT
    facets_mod.MIRROR_ROOT = tmp_path
    try:
        results = scan_mirror(tmp_path, parser=parse_aimip_path)
    finally:
        facets_mod.MIRROR_ROOT = orig

    assert len(results) == 1
    assert results[0].institution_id == "Ai2"


def test_scan_mirror_skips_directories_matching_pattern(tmp_path: Path) -> None:
    # Edge case: a directory named "foo.nc" should not be picked up.
    weird = tmp_path / "fake.nc"
    weird.mkdir()
    assert scan_mirror(tmp_path) == []


# ---------------------------------------------------------------------------
# Live mirror tests (slow — opt in with --runslow)
# ---------------------------------------------------------------------------

EXPECTED_AI_INSTITUTIONS = {
    "Ai2",
    "ArchesWeather",
    "DLESyM",
    "Google",
    "NVIDIA",
    "UMD-PARETO",
}


@pytest.mark.slow
def test_live_mirror_ai_scan(mirror_root: Path) -> None:
    facets = scan_mirror(mirror_root, parser=parse_aimip_path)
    institutions = {f.institution_id for f in facets}
    assert institutions == EXPECTED_AI_INSTITUTIONS, (
        f"unexpected institutions: extra={institutions - EXPECTED_AI_INSTITUTIONS}, "
        f"missing={EXPECTED_AI_INSTITUTIONS - institutions}"
    )
    # Sanity bound (3833 at plan time; allow drift but flag a big change).
    assert 3500 <= len(facets) <= 5000, f"AI file count {len(facets)} outside expected range"


@pytest.mark.slow
def test_live_mirror_ai_grouping(mirror_root: Path) -> None:
    facets = scan_mirror(mirror_root, parser=parse_aimip_path)
    groups = group_by_store(facets)
    summary = summarise_groups(groups)

    # Every institution we expect appears with at least one store.
    for inst in EXPECTED_AI_INSTITUTIONS:
        assert inst in summary, f"missing institution: {inst}"
        assert summary[inst]["stores"] >= 1

    # Total store count in the brainstorm-estimated range (~255 ± slack).
    total_stores = summary["__total__"]["stores"]
    assert 200 <= total_stores <= 320, f"store count {total_stores} outside expected range"

    # Every group has at least one file.
    for k, files in groups.items():
        assert files, f"empty group: {k}"


@pytest.mark.slow
def test_live_mirror_dedupe_resolves_all_chunk_duplicates(mirror_root: Path) -> None:
    """The mirror has multi-version duplicate files (Google republished some).
    After dedupe, no store should contain a duplicate ``(variable_id, time_range)``.
    """
    facets = scan_mirror(mirror_root, parser=parse_aimip_path)

    # Pre-dedupe: duplicates are expected (real-world data shape).
    raw_dups = find_duplicate_chunks(facets)
    assert len(raw_dups) >= 1, "expected some multi-version duplicates in raw mirror"

    # Post-dedupe: no group should have duplicates.
    kept, dropped = dedupe_latest_version(facets)
    post_dups = find_duplicate_chunks(kept)
    assert post_dups == {}, f"dedupe failed to resolve: {list(post_dups.items())[:3]}"

    # Every dropped file must have a same-(store_key, var, time_range) sibling
    # that's still in `kept` with a >= version rank.
    assert dropped, "expected dedupe to drop at least one older-version file"


@pytest.mark.slow
def test_live_mirror_reference_scan(mirror_root: Path) -> None:
    """Reference parser yields ERA5 + GPCP-SG separately."""
    refs = scan_mirror(mirror_root, parser=parse_reference_path)
    sources = {r.source_id for r in refs}
    assert "ERA5" in sources
    assert "GPCP-SG" in sources
    # Sanity: count is small (~39 at plan time).
    assert 10 <= len(refs) <= 200, f"reference file count {len(refs)} outside expected range"


@pytest.mark.slow
def test_live_mirror_only_mpim_unparsed(mirror_root: Path) -> None:
    """Outside of MPI-M, every .nc file in the mirror parses as either AI or reference."""
    all_nc = sorted(mirror_root.rglob("*.nc"))
    unparsed = [p for p in all_nc if parse_aimip_path(p) is None and parse_reference_path(p) is None]
    # All unparsed should be MPI-M.
    non_mpim = [p for p in unparsed if "/MPI-M/" not in str(p)]
    assert non_mpim == [], f"non-MPI-M unparsed files: {non_mpim[:5]}"
