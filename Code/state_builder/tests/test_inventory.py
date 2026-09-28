"""
Unit tests for Dataset Inventory and Audit engine.
"""
from pathlib import Path
import pytest
from state_builder.inventory import DatasetInventory


def test_inventory_load_spec():
    inv = DatasetInventory()
    assert "datasets" in inv.spec
    assert len(inv.datasets) == 7

    expected_keys = ["sic", "sst", "ocean_currents", "wind", "land_ice_shelf", "bathymetry", "iceberg_tracks"]
    for k in expected_keys:
        assert k in inv.datasets
        assert "name" in inv.datasets[k]
        assert "type" in inv.datasets[k]


def test_audit_missing_directory(tmp_path):
    inv = DatasetInventory()
    non_existent = tmp_path / "does_not_exist"
    report = inv.audit_directory(non_existent)

    assert report["summary"]["total_expected"] == 7
    assert report["summary"]["pending_download"] == 7
    assert report["summary"]["available"] == 0


def test_markdown_report_generation(tmp_path):
    inv = DatasetInventory()
    report = inv.audit_directory(tmp_path)
    md = inv.generate_markdown_report(report)

    assert "# PS59 State Builder — Raw Dataset Audit Report" in md
    assert "Copernicus GLORYS12V1" in md
    assert "NSIDC G02202 V6" in md
    assert "pending_download" in md
