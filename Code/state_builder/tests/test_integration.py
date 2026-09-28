"""
End-to-end integration test for PS59 State Builder.
Pipeline:
1. Generate deterministic mock raw datasets.
2. Run StateBuilder to produce standardized state.nc.
3. Validate schema, dimensions, CF-metadata, and anti-zero-filling rules.
4. Verify pipeline reproducibility.
"""
from pathlib import Path
import numpy as np
import xarray as xr
import pytest

from state_builder.config import load_config
from state_builder.mock_generator import generate_mock_raw_datasets
from state_builder.builder import StateBuilder
from state_builder.validation import StateValidator


def test_full_pipeline_integration(tmp_path):
    mock_raw_dir = tmp_path / "mock_raw"
    output_nc = tmp_path / "outputs" / "state.nc"

    # Step 1: Generate Mock Data
    generate_mock_raw_datasets(output_dir=mock_raw_dir, days=3, seed=123)

    # Step 2: Build State
    cfg = load_config()
    builder = StateBuilder(cfg)
    ds, val_res = builder.build_state(
        input_dir=mock_raw_dir,
        output_file=output_nc,
        start_date="2023-01-01",
        end_date="2023-01-03",
    )

    # Step 3: Validate output file was written and is valid NetCDF
    assert output_nc.exists()
    assert val_res.passed
    assert len(val_res.errors) == 0

    with xr.open_dataset(output_nc) as loaded_ds:
        # Check coordinates
        assert "time" in loaded_ds.coords
        assert "latitude" in loaded_ds.coords
        assert "longitude" in loaded_ds.coords

        # Dimensions: 3 days, 121 lats, 1440 lons (from default 0.25° grid)
        assert loaded_ds.sizes["time"] == 3
        assert loaded_ds.sizes["latitude"] == 121
        assert loaded_ds.sizes["longitude"] == 1440

        # Required variables
        for v in ["sic", "sst", "ocean_u", "ocean_v", "wind_u", "wind_v", "bathymetry", "land_mask", "ice_shelf_mask", "ocean_current_valid_mask"]:
            assert v in loaded_ds, f"Variable {v} missing in output state."

        # Verify ocean currents south of 80°S are NaN (NOT zero)
        deep_south_lats = loaded_ds["latitude"].values < -80.0
        ocean_u_south = loaded_ds["ocean_u"].values[:, deep_south_lats, :]
        assert np.isnan(ocean_u_south).all(), "Ocean U south of 80°S must be NaN, never 0.0"

        # Verify SST over land is NaN (NOT 0.0 K)
        land = loaded_ds["land_mask"].values == 1
        sst_land = loaded_ds["sst"].values[:, land]
        assert np.isnan(sst_land).all(), "SST over land must be NaN, never 0.0 K"

        # Check metadata
        assert loaded_ds.attrs["schema_version"] == "1.0.0"
        assert loaded_ds.attrs["model_version"] == "state_builder_v1.0"
        assert "CF-1.8" in loaded_ds.attrs["Conventions"]


def test_pipeline_reproducibility(tmp_path):
    raw_dir = tmp_path / "mock_raw"
    generate_mock_raw_datasets(output_dir=raw_dir, days=2, seed=42)

    cfg = load_config()
    builder = StateBuilder(cfg)

    ds1, _ = builder.build_state(input_dir=raw_dir, start_date="2023-01-01", end_date="2023-01-02")
    ds2, _ = builder.build_state(input_dir=raw_dir, start_date="2023-01-01", end_date="2023-01-02")

    # Arrays must be bitwise identical for identical inputs
    np.testing.assert_allclose(ds1["sic"].values, ds2["sic"].values, equal_nan=True)
    np.testing.assert_allclose(ds1["sst"].values, ds2["sst"].values, equal_nan=True)
    np.testing.assert_allclose(ds1["wind_u"].values, ds2["wind_u"].values, equal_nan=True)
