"""CMIP6-DRS-style facet parsing and normalisation for AIMIP paths.

Two parsers:

* :func:`parse_aimip_path` for AI-model files (Ai2, ArchesWeather V2/Gen-V2,
  DLESyM, Google NeuralGCM/HRD, NVIDIA cBottle, UMD-PARETO MD-1p5). Returns
  a :class:`Facets` whose fields match the canonical CMIP6 DRS
  ``mip_era / activity_id / institution_id / source_id / experiment_id /
  variant_label / table_id / variable_id / grid_label / version``. Returns
  ``None`` for paths that are not part of the AI-model scope (e.g. MPI-M,
  ERA5, GPCP-SG).
* :func:`parse_reference_path` for ERA5 + GPCP-SG observational/reference
  files. Returns a :class:`ReferenceFacets` with simpler fields
  (``source_id, frequency, variable_id, version, time_range, raw_path``).

Normalisation rules applied by :func:`parse_aimip_path` (catalog-only — raw
files are not touched):

* ``aimip-2k`` and ``aimip-4k`` (UMD-PARETO) → ``aimip-p2k``/``aimip-p4k``
* NVIDIA path cruft ``NVIDIA/CMIP6/AIMIP/NVIDIA/`` → use ``NVIDIA`` as
  ``institution_id`` and ``cBottle-1-3`` as ``source_id``
* DLESyM duplicated source dir (``DLESyM/DLESyM/``) → ``institution_id`` and
  ``source_id`` both ``DLESyM``
* ArchesWeather V2 lacks the ``version`` segment → ``version="vNoversion"``
  (do **not** skip — surface in known_limitations.md instead)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MIRROR_ROOT = Path("/work/ab0995/a270088/AIMIP/minio_copy/ai-mip")
S3_PREFIX = "s3://ai-mip/"

EXCLUDED_INSTITUTIONS = frozenset({"MPI-M"})
REFERENCE_INSTITUTIONS = frozenset({"ERA5", "GPCP-SG"})

# Experiments where UMD-PARETO diverged from the AIMIP convention.
EXPERIMENT_NORMALISATION = {
    "aimip-2k": "aimip-p2k",
    "aimip-4k": "aimip-p4k",
}

# Table-id → frequency mapping (CMIP6 controlled vocabulary subset, AIMIP scope).
TABLE_TO_FREQUENCY = {
    "Amon": "mon",
    "AERmon": "mon",
    "Omon": "mon",
    "Lmon": "mon",
    "day": "day",
    "6hrPlevPt": "6hr",
    "3hr": "3hr",
}


@dataclass(frozen=True)
class Facets:
    """Canonical CMIP6 DRS facets for one AIMIP source file."""

    mip_era: str
    activity_id: str
    institution_id: str
    source_id: str
    experiment_id: str
    variant_label: str
    table_id: str
    variable_id: str
    grid_label: str
    version: str
    time_range: tuple[str, str] | None
    raw_path: str


@dataclass(frozen=True)
class ReferenceFacets:
    """Simpler facet set for ERA5 / GPCP-SG reference files."""

    source_id: str
    frequency: str
    variable_id: str
    version: str
    time_range: tuple[str, str] | None
    raw_path: str


# ---------------------------------------------------------------------------
# Path normalisation: accept absolute mirror paths, s3:// URLs, or relative
# paths under ai-mip/, and return the tuple of segments below the bucket root.
# ---------------------------------------------------------------------------


def _to_relative_parts(path: str | Path) -> tuple[str, ...] | None:
    s = str(path)
    if s.startswith(S3_PREFIX):
        rel = s[len(S3_PREFIX):].lstrip("/")
        return tuple(p for p in rel.split("/") if p)
    p = Path(s)
    if p.is_absolute():
        try:
            rel = p.relative_to(MIRROR_ROOT)
        except ValueError:
            return None
        return rel.parts
    return p.parts


def _parse_time_range(filename: str) -> tuple[str, str] | None:
    """Extract a CMIP-style ``YYYYMM[DD]-YYYYMM[DD]`` token from a filename."""
    stem = filename
    if stem.endswith(".nc"):
        stem = stem[:-3]
    last = stem.rsplit("_", 1)[-1]
    if "-" not in last:
        return None
    start, _, end = last.partition("-")
    if not (start.isdigit() and end.isdigit()):
        return None
    return start, end


def to_s3_url(local_path: str | Path) -> str:
    """Rewrite a local-mirror path to its ``s3://ai-mip/...`` equivalent.

    Idempotent on inputs that already start with ``s3://``. Raises
    ``ValueError`` for paths that are neither s3 URLs nor under the local
    mirror root.
    """
    s = str(local_path).rstrip("/")
    if s.startswith(S3_PREFIX.rstrip("/")):
        return s
    p = Path(s)
    if not p.is_absolute():
        raise ValueError(f"to_s3_url requires an absolute path or s3:// URL, got: {local_path!r}")
    try:
        rel = p.relative_to(MIRROR_ROOT)
    except ValueError as exc:
        raise ValueError(f"path is not under {MIRROR_ROOT}: {local_path!r}") from exc
    return S3_PREFIX + rel.as_posix()


# ---------------------------------------------------------------------------
# AI-model parser
# ---------------------------------------------------------------------------


def parse_aimip_path(path: str | Path) -> Facets | None:
    """Parse an AI-model NetCDF path into canonical CMIP6 facets.

    Returns ``None`` for paths that are not AI-model files (MPI-M, ERA5,
    GPCP-SG, anything malformed).
    """
    parts = _to_relative_parts(path)
    if not parts or len(parts) < 2:
        return None
    if not parts[-1].endswith(".nc"):
        return None

    institution = parts[0]
    if institution in EXCLUDED_INSTITUTIONS or institution in REFERENCE_INSTITUTIONS:
        return None

    # NVIDIA path cruft: NVIDIA/CMIP6/AIMIP/NVIDIA/cBottle-1-3/...
    if institution == "NVIDIA" and len(parts) >= 5 and parts[1:4] == ("CMIP6", "AIMIP", "NVIDIA"):
        parts = (parts[0],) + parts[4:]

    # ArchesWeatherGen-V2 nested-experiment case:
    #   ArchesWeather/ArchesWeatherGen-V2/aimip-era5/<inner-exp>/<member>/<table>/<var>/<grid>/<file>.nc
    # Collapse to a compound experiment_id: aimip-era5[-<inner-suffix>] (e.g. "aimip-era5-p2k").
    # The model has no separate "aimip-era5" run on its own — the outer dir is always paired
    # with an inner aimip-* perturbation. Only ~13 files affected; treating as compound keeps
    # them in scope without introducing a new sub_experiment_id facet.
    if (
        len(parts) >= 4
        and parts[0] == "ArchesWeather"
        and parts[1] == "ArchesWeatherGen-V2"
        and parts[2] == "aimip-era5"
        and parts[3].startswith("aimip")
    ):
        inner = parts[3]
        suffix = inner.removeprefix("aimip").lstrip("-")  # "p2k", "p4k", or ""
        compound = f"aimip-era5-{suffix}" if suffix else "aimip-era5"
        parts = (parts[0], parts[1], compound) + parts[4:]

    # After cruft removal we expect either:
    #   institution / source / exp / member / table / var / grid / version / file  (9)
    #   institution / source / exp / member / table / var / grid / file            (8, ArchesWeather V2)
    if len(parts) == 9:
        institution, source_id, exp, member, table, variable, grid, version, fname = parts
    elif len(parts) == 8:
        institution, source_id, exp, member, table, variable, grid, fname = parts
        version = "vNoversion"
    else:
        return None

    # Sanity: variant_label must look like a CMIP6 variant (rXiYpZfW).
    if not (member and member[0] == "r" and "i" in member and "p" in member and "f" in member):
        return None

    # DLESyM duplicates the institution as the source_id segment — keep both
    # as "DLESyM"; nothing to strip, the natural parse already gives that.

    exp = EXPERIMENT_NORMALISATION.get(exp, exp)

    return Facets(
        mip_era="CMIP6",
        activity_id="AIMIP",
        institution_id=institution,
        source_id=source_id,
        experiment_id=exp,
        variant_label=member,
        table_id=table,
        variable_id=variable,
        grid_label=grid,
        version=version,
        time_range=_parse_time_range(fname),
        raw_path=str(path),
    )


# ---------------------------------------------------------------------------
# Reference parser (ERA5 + GPCP-SG)
# ---------------------------------------------------------------------------


def parse_reference_path(path: str | Path) -> ReferenceFacets | None:
    """Parse an ERA5 / GPCP-SG reference file path.

    Three known sub-layouts under ``ERA5/`` (``mon/``, ``mon_1deg/``,
    ``day_1deg/``) plus a single GPCP-SG file. Filename schemes diverge
    between groups; we extract what we can and surface ``frequency`` from
    the parent directory or filename suffix.
    """
    parts = _to_relative_parts(path)
    if not parts:
        return None
    fname = parts[-1]
    if not fname.endswith(".nc"):
        return None

    institution = parts[0]
    if institution not in REFERENCE_INSTITUTIONS:
        return None

    time_range = _parse_time_range(fname)

    if institution == "GPCP-SG":
        # Pattern: OBS_GPCP-SG_<realm>_<version>_<table>_<variable>_<times>.nc
        stem = fname[:-3]
        tokens = stem.split("_")
        if len(tokens) >= 7 and tokens[0] == "OBS":
            return ReferenceFacets(
                source_id="GPCP-SG",
                frequency=TABLE_TO_FREQUENCY.get(tokens[4], tokens[4].lower()),
                variable_id=tokens[5],
                version=tokens[3],
                time_range=time_range,
                raw_path=str(path),
            )
        # Fallback: keep what we can.
        return ReferenceFacets(
            source_id="GPCP-SG",
            frequency="unknown",
            variable_id=stem,
            version="unknown",
            time_range=time_range,
            raw_path=str(path),
        )

    # ERA5
    if len(parts) < 3:
        return None
    subdir = parts[1]  # mon | mon_1deg | day_1deg
    stem = fname[:-3]
    tokens = stem.split("_")

    if tokens[:1] == ["native6"] and len(tokens) >= 7:
        # Pattern: native6_ERA5_an_v1_<table>_<variable>_<times>.nc
        table = tokens[4]
        variable_id = tokens[5]
        frequency = TABLE_TO_FREQUENCY.get(table, table.lower())
        version = tokens[3]
    elif tokens[:1] == ["ERA5"] and len(tokens) >= 5:
        # Pattern: ERA5_<long_var_name...>_<freq>_<resolution>_<level>_<times>.nc
        # Frequency lives somewhere in the middle — use the subdir as the
        # canonical frequency hint instead.
        # variable_id = everything between "ERA5_" and the trailing "_<freq>_<resolution>_<level>_<times>".
        variable_id = "_".join(tokens[1:-4])
        frequency = subdir.split("_")[0]
        version = "v1"
    else:
        variable_id = stem
        frequency = subdir.split("_")[0]
        version = "v1"

    return ReferenceFacets(
        source_id="ERA5",
        frequency=frequency,
        variable_id=variable_id,
        version=version,
        time_range=time_range,
        raw_path=str(path),
    )


# ---------------------------------------------------------------------------
# Convenience: bulk parse, dropping Nones.
# ---------------------------------------------------------------------------


def parse_many(paths: Iterable[str | Path], parser=parse_aimip_path) -> list:
    """Apply ``parser`` to each path, dropping ``None`` results."""
    out: list = []
    for p in paths:
        f = parser(p)
        if f is not None:
            out.append(f)
    return out


__all__ = [
    "Facets",
    "ReferenceFacets",
    "MIRROR_ROOT",
    "S3_PREFIX",
    "EXCLUDED_INSTITUTIONS",
    "REFERENCE_INSTITUTIONS",
    "EXPERIMENT_NORMALISATION",
    "TABLE_TO_FREQUENCY",
    "to_s3_url",
    "parse_aimip_path",
    "parse_reference_path",
    "parse_many",
]
