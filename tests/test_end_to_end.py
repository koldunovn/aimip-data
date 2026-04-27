"""End-to-end test: same flow as ``scripts/poc_end_to_end.py``, asserted.

Imports the script's :func:`run_poc` so the test exercises the same code
path a human would run interactively. Marked slow because it builds real
icechunk / kerchunk artefacts from S3-backed cBottle data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make scripts/ importable so we can reuse run_poc.
SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


@pytest.mark.slow
def test_poc_end_to_end_full_pipeline(tmp_path: Path, mirror_root: Path) -> None:
    """Build + emit + open via intake; both leaves must return matching values."""
    from poc_end_to_end import run_poc  # noqa: PLC0415  -- imported via sys.path

    result = run_poc(tmp_path / "poc")

    # Both formats produced
    assert result.icechunk_path.is_dir()
    assert result.json_path.is_file() and result.json_path.suffix == ".json"

    # Catalog tree files exist
    assert (result.catalog_root / "CMIP6" / "catalog.yaml").exists()
    assert (
        result.catalog_root
        / "CMIP6" / "AIMIP" / "NVIDIA" / "cBottle-1-3" / "aimip"
        / "r1i1p4f1" / "Amon" / "catalog.yaml"
    ).exists()

    # Both leaves opened as Datasets with the expected variables
    expected = set(result.expected_variables)
    assert set(result.kerchunk_dataset.data_vars) >= expected
    assert set(result.icechunk_dataset.data_vars) >= expected

    # Provenance attrs present in both
    for ds in (result.kerchunk_dataset, result.icechunk_dataset):
        assert ds.attrs.get("aimip_store_key") == "NVIDIA/cBottle-1-3/aimip/r1i1p4f1/Amon/gn"
        assert "aimip_build_timestamp" in ds.attrs

    # All three read paths agree on a numeric value
    assert (
        result.sample_value_raw_netcdf
        == result.sample_value_kerchunk
        == result.sample_value_icechunk
    )
