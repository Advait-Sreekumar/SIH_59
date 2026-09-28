"""
Unit tests for standardized NetCDF schema, CF-attributes, and save/reload persistence.
Tests:
- Compliance with StateSchema
- Save to NetCDF and reload preserves exact numerical values and metadata without loss
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import pytest

from state_builder.schemas.state_schema import StateSchema
from state_builder.build_state import CanonicalStatePipeline


def test_schema_validator():
    # Load canonical sample_state.nc
    sample_file = Path("state_builder/examples/sample_state.nc")
    if not sample_file.exists():
        sample_file = Path("examples/sample_state.nc")

    assert sample_file.exists(), f"Sample state file not found at {sample_file}"

    with xr.open_dataset(sample_file) as ds:
        is_valid, issues = StateSchema.validate_dataset(ds)
        assert is_valid, f"State failed schema validation: {issues}"


def test_save_reload_preserves_values_and_metadata(tmp_path):
    sample_file = Path("state_builder/examples/sample_state.nc")
    if not sample_file.exists():
        sample_file = Path("examples/sample_state.nc")

    temp_nc = tmp_path / "reloaded_state.nc"

    with xr.open_dataset(sample_file) as orig_ds:
        # Re-save to temporary file
        orig_ds.to_netcdf(temp_nc)

    with xr.open_dataset(temp_nc) as reloaded_ds:
        # Verify coordinates
        assert set(reloaded_ds.coords.keys()) == {"time", "latitude", "longitude"}
        # Verify variables
        for v in StateSchema.CANONICAL_VARIABLES:
            assert v in reloaded_ds.data_vars
            assert f"valid_{v}" in reloaded_ds.data_vars

        # Verify numerical equivalence
        with xr.open_dataset(sample_file) as orig_ds:
            np.testing.assert_allclose(orig_ds["sic"].values, reloaded_ds["sic"].values, equal_nan=True)
            np.testing.assert_allclose(orig_ds["sst"].values, reloaded_ds["sst"].values, equal_nan=True)
            np.testing.assert_allclose(orig_ds["wind_u"].values, reloaded_ds["wind_u"].values, equal_nan=True)

            # Verify global metadata attributes
            assert reloaded_ds.attrs["schema_version"] == orig_ds.attrs["schema_version"]
            assert reloaded_ds.attrs["spatial_reference"] == orig_ds.attrs["spatial_reference"]
