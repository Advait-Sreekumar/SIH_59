"""
Unit tests for Missing Data and Quality Control behavior.
Tests:
- Creation of per-variable validity masks: valid_<variable>
- Land masking of oceanic variables
- Detection of accidental zero-filling
- Quality Control coverage and missingness summary calculations
"""
import numpy as np
import xarray as xr
import pytest

from state_builder.preprocessing.missing import MissingDataHandler
from state_builder.preprocessing.qc import QualityController


def test_validity_mask_creation():
    # Data with valid, invalid, and NaN elements
    data = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, np.nan], dtype=np.float32)
    valid_range = (0.0, 1.0)
    v_mask = MissingDataHandler.create_validity_mask(data, valid_range)

    expected = np.array([0, 1, 1, 1, 0, 0], dtype=np.int8)
    np.testing.assert_array_equal(v_mask, expected)


def test_land_masking_oceanic():
    ocean_var = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    land_mask = np.array([[0, 1], [0, 0]], dtype=np.int8)

    masked = MissingDataHandler.mask_land(ocean_var, land_mask)
    assert np.isnan(masked[0, 1])
    assert masked[0, 0] == 10.0
    assert masked[1, 0] == 30.0


def test_anti_zero_fill_rejection():
    # Reject SST = 0.0 K
    bad_sst = np.array([273.15, 0.0, 274.0], dtype=np.float32)
    ok, msg = MissingDataHandler.validate_no_accidental_zero_fill(bad_sst, "sst")
    assert not ok
    assert "Accidental zero-fill" in msg

    # Reject Ocean U = 0.0 m/s south of 80°S
    ocean_u = np.full((3, 3), np.nan, dtype=np.float32)
    # unobserved mask is 0 south of 80°S
    unobs_mask = np.zeros((3, 3), dtype=np.int8)
    unobs_mask[1:, :] = 1
    # Introduce zero in unobserved row 0
    ocean_u[0, 0] = 0.0

    ok_u, msg_u = MissingDataHandler.validate_no_accidental_zero_fill(
        ocean_u, "ocean_u", unobserved_domain_mask=unobs_mask
    )
    assert not ok_u
    assert "south of 80°S" in msg_u


def test_qc_coverage_summary():
    lats = np.linspace(-90, -80, 5)
    lons = np.linspace(-180, -170, 5)
    data = np.ones((5, 5), dtype=np.float32)
    data[0, 0] = np.nan
    data[0, 1] = np.nan  # 2 out of 25 NaNs -> 23 valid -> 92% coverage

    ds = xr.Dataset(
        data_vars={"test_var": (["latitude", "longitude"], data)},
        coords={"latitude": lats, "longitude": lons},
    )

    qc = QualityController(valid_ranges={"test_var": (0.0, 2.0)})
    summary = qc.compute_coverage_summary(ds)

    assert "test_var" in summary
    assert summary["test_var"]["coverage_pct"] == 92.0
    assert summary["test_var"]["missingness_pct"] == 8.0
    assert summary["test_var"]["min"] == 1.0
    assert summary["test_var"]["max"] == 1.0
