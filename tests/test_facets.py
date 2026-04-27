"""Tests for aimip_catalog.facets.

Path samples are real paths from the local mirror (verified during plan
discovery, 2026-04-27). Tests do not require the mirror to actually exist —
they parse the path strings directly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aimip_catalog.facets import (
    EXPERIMENT_NORMALISATION,
    MIRROR_ROOT,
    S3_PREFIX,
    Facets,
    ReferenceFacets,
    parse_aimip_path,
    parse_reference_path,
    to_s3_url,
)


# ---------------------------------------------------------------------------
# AI-model parser
# ---------------------------------------------------------------------------


# (label, absolute_path, expected_subset_of_facets)
AI_PARSE_CASES: list[tuple[str, str, dict]] = [
    (
        "Ai2/ACE2-1-ERA5/day",
        f"{MIRROR_ROOT}/Ai2/ACE2-1-ERA5/aimip-p4k/r5i1p1f1/day/hus/gn/v20251130"
        "/hus_day_ACE2-ERA5_aimip-p4k_r5i1p1f1_gn_20240101-20241231.nc",
        dict(
            institution_id="Ai2",
            source_id="ACE2-1-ERA5",
            experiment_id="aimip-p4k",
            variant_label="r5i1p1f1",
            table_id="day",
            variable_id="hus",
            grid_label="gn",
            version="v20251130",
            time_range=("20240101", "20241231"),
        ),
    ),
    (
        "ArchesWeather-V2/no-version",
        f"{MIRROR_ROOT}/ArchesWeather/ArchesWeather-V2/aimip-p2k/r3i1p1f1/day/hus/gn"
        "/hus_day_ArchesWeather_aimip_r3i1p1f1_gn_19781001-19791231.nc",
        dict(
            institution_id="ArchesWeather",
            source_id="ArchesWeather-V2",
            experiment_id="aimip-p2k",
            variant_label="r3i1p1f1",
            table_id="day",
            variable_id="hus",
            grid_label="gn",
            version="vNoversion",
            time_range=("19781001", "19791231"),
        ),
    ),
    (
        "ArchesWeather-V2/Amon/no-version",
        f"{MIRROR_ROOT}/ArchesWeather/ArchesWeather-V2/aimip-p4k/r1i1p1f1/Amon/va/gn"
        "/va_Amon_ArchesWeather_aimip_r1i1p1f1_gn_197810-202501.nc",
        dict(
            institution_id="ArchesWeather",
            source_id="ArchesWeather-V2",
            experiment_id="aimip-p4k",
            variant_label="r1i1p1f1",
            table_id="Amon",
            variable_id="va",
            grid_label="gn",
            version="vNoversion",
            time_range=("197810", "202501"),
        ),
    ),
    (
        "DLESyM/doubled-source",
        f"{MIRROR_ROOT}/DLESyM/DLESyM/aimip/r2i1p1f1/Amon/ta/gn/v20260406"
        "/ta_Amon_DLESyM_aimip_r2i1p1f1_gn_19781016-20241216.nc",
        dict(
            institution_id="DLESyM",
            source_id="DLESyM",
            experiment_id="aimip",
            variant_label="r2i1p1f1",
            table_id="Amon",
            variable_id="ta",
            grid_label="gn",
            version="v20260406",
            time_range=("19781016", "20241216"),
        ),
    ),
    (
        "Google/NeuralGCM-HRD",
        f"{MIRROR_ROOT}/Google/NeuralGCM-HRD/aimip-p2k/r3i1p1f1/day/ps/gn/v20260305"
        "/ps_day_NeuralGCM-HRD_aimip-p2k_r3i1p1f1_gn_19781001-19791231.nc",
        dict(
            institution_id="Google",
            source_id="NeuralGCM-HRD",
            experiment_id="aimip-p2k",
            variant_label="r3i1p1f1",
            table_id="day",
            variable_id="ps",
            grid_label="gn",
            version="v20260305",
        ),
    ),
    (
        "Google/NeuralGCM (plain)",
        f"{MIRROR_ROOT}/Google/NeuralGCM/aimip-p4k/r5i1p1f1/day/ta/gn/v20260306"
        "/ta_day_NeuralGCM_aimip-p4k_r5i1p1f1_gn_20240101-20241231.nc",
        dict(institution_id="Google", source_id="NeuralGCM", experiment_id="aimip-p4k"),
    ),
    (
        "NVIDIA/cBottle-1-3 (path cruft)",
        f"{MIRROR_ROOT}/NVIDIA/CMIP6/AIMIP/NVIDIA/cBottle-1-3/aimip/r1i1p3f1/day/ta/gn/v20260323"
        "/ta_day_cBottle-1-3_aimip_r1i1p3f1_gn_19781001-19791231.nc",
        dict(
            institution_id="NVIDIA",
            source_id="cBottle-1-3",  # NOT "CMIP6" — cruft stripped
            experiment_id="aimip",
            variant_label="r1i1p3f1",
            table_id="day",
            variable_id="ta",
            grid_label="gn",
            version="v20260323",
        ),
    ),
    (
        "UMD-PARETO/aimip-2k normalised",
        f"{MIRROR_ROOT}/UMD-PARETO/MD-1p5/aimip-2k/r4i1p1f1/Amon/uas/gr/v20251217"
        "/uas_Amon_MD-1p5_aimip-2k_r4i1p1f1_gr_197810-202412.nc",
        dict(
            institution_id="UMD-PARETO",
            source_id="MD-1p5",
            experiment_id="aimip-p2k",  # normalised from aimip-2k
            grid_label="gr",
        ),
    ),
    (
        "UMD-PARETO/aimip-4k normalised",
        f"{MIRROR_ROOT}/UMD-PARETO/MD-1p5/aimip-4k/r1i1p1f1/Amon/tas/gr/v20251214"
        "/tas_Amon_MD-1p5_aimip-4k_r1i1p1f1_gr_197810-202412.nc",
        dict(experiment_id="aimip-p4k"),
    ),
    (
        "UMD-PARETO/aimip (already canonical)",
        f"{MIRROR_ROOT}/UMD-PARETO/MD-1p5/aimip/r3i1p1f1/Amon/vas/gr/v20251214"
        "/vas_Amon_MD-1p5_aimip_r3i1p1f1_gr_197810-202412.nc",
        dict(experiment_id="aimip"),
    ),
    (
        "ArchesWeatherGen-V2 plain (no version)",
        f"{MIRROR_ROOT}/ArchesWeather/ArchesWeatherGen-V2/aimip-p2k/r5i1p1f1/day/zg/gn"
        "/zg_day_ArchesWeatherGen_aimip-p2k_r5i1p1f1_gn_19781001-19791231.nc",
        dict(
            institution_id="ArchesWeather",
            source_id="ArchesWeatherGen-V2",
            experiment_id="aimip-p2k",
            variant_label="r5i1p1f1",
            table_id="day",
            variable_id="zg",
            grid_label="gn",
            version="vNoversion",
        ),
    ),
    (
        "ArchesWeatherGen-V2 nested aimip-era5 → compound",
        f"{MIRROR_ROOT}/ArchesWeather/ArchesWeatherGen-V2/aimip-era5/aimip-p2k/r1i1p1f1/Amon/psl/gn"
        "/psl_Amon_ArchesWeatherGen_aimip-p2k_r1i1p1f1_gn_197810-202501.nc",
        dict(
            institution_id="ArchesWeather",
            source_id="ArchesWeatherGen-V2",
            experiment_id="aimip-era5-p2k",  # collapsed compound
            variant_label="r1i1p1f1",
            table_id="Amon",
            variable_id="psl",
            grid_label="gn",
            version="vNoversion",
        ),
    ),
]


@pytest.mark.parametrize("label,path,expected", AI_PARSE_CASES, ids=[c[0] for c in AI_PARSE_CASES])
def test_parse_aimip_path(label: str, path: str, expected: dict) -> None:
    f = parse_aimip_path(path)
    assert f is not None, f"parse failed for {label}: {path}"
    assert f.mip_era == "CMIP6"
    assert f.activity_id == "AIMIP"
    for key, value in expected.items():
        assert getattr(f, key) == value, f"{label}: {key} expected {value!r}, got {getattr(f, key)!r}"
    assert f.raw_path == path


# Paths that must NOT be parsed by parse_aimip_path.
EXCLUDED_FROM_AIMIP = [
    pytest.param(
        f"{MIRROR_ROOT}/MPI-M/MPI-ESM1-2-LR/aimip/r1i1p1f1/Amon/ts/gr/v20190815"
        "/ts_Amon_MPI-ESM1-2-LR_amip_r1i1p1f1_gr_199901-201412.nc",
        id="MPI-M",
    ),
    pytest.param(
        f"{MIRROR_ROOT}/ERA5/mon/ERA5_2m_temperature_mon_full_sfc_1940-2024.nc",
        id="ERA5/mon",
    ),
    pytest.param(
        f"{MIRROR_ROOT}/ERA5/mon_1deg/native6_ERA5_an_v1_Amon_tas_1978-2024.nc",
        id="ERA5/mon_1deg",
    ),
    pytest.param(
        f"{MIRROR_ROOT}/GPCP-SG/OBS_GPCP-SG_atmos_2.3_Amon_pr_1979-2024.nc",
        id="GPCP-SG",
    ),
    pytest.param(f"{MIRROR_ROOT}/Ai2/README.txt", id="non-nc-file"),
    pytest.param(f"{MIRROR_ROOT}", id="bucket-root"),
]


@pytest.mark.parametrize("path", EXCLUDED_FROM_AIMIP)
def test_parse_aimip_path_excludes_non_ai(path: str) -> None:
    assert parse_aimip_path(path) is None


def test_parse_aimip_path_accepts_s3_url() -> None:
    s3_path = (
        "s3://ai-mip/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130"
        "/tas_Amon_ACE2-ERA5_aimip_r1i1p1f1_gn_197810-202412.nc"
    )
    f = parse_aimip_path(s3_path)
    assert f is not None
    assert f.institution_id == "Ai2"
    assert f.source_id == "ACE2-1-ERA5"
    assert f.variable_id == "tas"


def test_experiment_normalisation_table_is_complete() -> None:
    # Sanity: any new aimip-Nk forms not covered will be caught by the AI parse cases above,
    # but we also assert the table itself stays minimal.
    assert EXPERIMENT_NORMALISATION == {"aimip-2k": "aimip-p2k", "aimip-4k": "aimip-p4k"}


# ---------------------------------------------------------------------------
# Reference parser
# ---------------------------------------------------------------------------


REFERENCE_PARSE_CASES: list[tuple[str, str, dict]] = [
    (
        "ERA5/mon (long-name)",
        f"{MIRROR_ROOT}/ERA5/mon/ERA5_2m_temperature_mon_full_sfc_1940-2024.nc",
        dict(
            source_id="ERA5",
            frequency="mon",
            variable_id="2m_temperature",
            time_range=("1940", "2024"),
        ),
    ),
    (
        "ERA5/mon_1deg (CMIP-like name)",
        f"{MIRROR_ROOT}/ERA5/mon_1deg/native6_ERA5_an_v1_Amon_tas_1978-2024.nc",
        dict(
            source_id="ERA5",
            frequency="mon",
            variable_id="tas",
            version="v1",
            time_range=("1978", "2024"),
        ),
    ),
    (
        "GPCP-SG",
        f"{MIRROR_ROOT}/GPCP-SG/OBS_GPCP-SG_atmos_2.3_Amon_pr_1979-2024.nc",
        dict(
            source_id="GPCP-SG",
            frequency="mon",
            variable_id="pr",
            version="2.3",
            time_range=("1979", "2024"),
        ),
    ),
]


@pytest.mark.parametrize(
    "label,path,expected", REFERENCE_PARSE_CASES, ids=[c[0] for c in REFERENCE_PARSE_CASES]
)
def test_parse_reference_path(label: str, path: str, expected: dict) -> None:
    f = parse_reference_path(path)
    assert f is not None, f"reference parse failed for {label}: {path}"
    for key, value in expected.items():
        assert getattr(f, key) == value, f"{label}: {key} expected {value!r}, got {getattr(f, key)!r}"


@pytest.mark.parametrize(
    "path",
    [
        # AI-model paths must not be parsed as reference.
        f"{MIRROR_ROOT}/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130"
        "/tas_Amon_ACE2-ERA5_aimip_r1i1p1f1_gn_197810-202412.nc",
        # MPI-M is excluded from BOTH catalogs.
        f"{MIRROR_ROOT}/MPI-M/MPI-ESM1-2-LR/aimip/r1i1p1f1/Amon/ts/gr/v20190815"
        "/ts_Amon_MPI-ESM1-2-LR_amip_r1i1p1f1_gr_199901-201412.nc",
    ],
)
def test_parse_reference_path_excludes_ai_and_mpim(path: str) -> None:
    assert parse_reference_path(path) is None


# ---------------------------------------------------------------------------
# to_s3_url
# ---------------------------------------------------------------------------


def test_to_s3_url_under_mirror() -> None:
    p = f"{MIRROR_ROOT}/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130/tas.nc"
    assert to_s3_url(p) == "s3://ai-mip/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130/tas.nc"


def test_to_s3_url_at_bucket_root() -> None:
    p = f"{MIRROR_ROOT}/some_file.nc"
    assert to_s3_url(p) == "s3://ai-mip/some_file.nc"


def test_to_s3_url_idempotent_on_s3_input() -> None:
    s = "s3://ai-mip/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130/tas.nc"
    assert to_s3_url(s) == s


def test_to_s3_url_strips_trailing_slash() -> None:
    p = f"{MIRROR_ROOT}/Ai2/"
    assert to_s3_url(p) == "s3://ai-mip/Ai2"


def test_to_s3_url_accepts_path_object() -> None:
    p = Path(MIRROR_ROOT) / "Ai2" / "x.nc"
    assert to_s3_url(p) == "s3://ai-mip/Ai2/x.nc"


def test_to_s3_url_rejects_path_outside_mirror() -> None:
    with pytest.raises(ValueError, match="not under"):
        to_s3_url("/etc/hosts")


def test_to_s3_url_rejects_relative_path() -> None:
    with pytest.raises(ValueError, match="absolute path or s3"):
        to_s3_url("Ai2/x.nc")


# ---------------------------------------------------------------------------
# Facets dataclass shape
# ---------------------------------------------------------------------------


def test_facets_is_hashable_and_frozen() -> None:
    """Facets must be hashable so groups/sets work; frozen prevents accidental mutation."""
    sample = parse_aimip_path(
        f"{MIRROR_ROOT}/Ai2/ACE2-1-ERA5/aimip/r1i1p1f1/Amon/tas/gn/v20251130"
        "/tas_Amon_ACE2-ERA5_aimip_r1i1p1f1_gn_197810-202412.nc"
    )
    assert sample is not None
    {sample}  # noqa: B018 -- exercises __hash__
    with pytest.raises((AttributeError, Exception)):
        sample.variable_id = "other"  # type: ignore[misc]


def test_reference_facets_is_hashable_and_frozen() -> None:
    sample = parse_reference_path(
        f"{MIRROR_ROOT}/GPCP-SG/OBS_GPCP-SG_atmos_2.3_Amon_pr_1979-2024.nc"
    )
    assert sample is not None
    {sample}  # noqa: B018
    with pytest.raises((AttributeError, Exception)):
        sample.variable_id = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# S3_PREFIX constant sanity
# ---------------------------------------------------------------------------


def test_constants() -> None:
    assert S3_PREFIX == "s3://ai-mip/"
    assert MIRROR_ROOT == Path("/work/ab0995/a270088/AIMIP/minio_copy/ai-mip")
