"""
Unit tests for MaskManager, domain limits, and anti-zero-filling validation.
"""
import numpy as np
import pytest
from state_builder.masking import MaskManager


def test_ocean_current_valid_mask():
    lats = np.array([-85.0, -82.0, -78.0, -70.0])
    lons = np.array([0.0, 10.0])
    # Land mask: 1 at [-70, 0], 0 elsewhere
    land_mask = np.zeros((4, 2), dtype=np.int8)
    land_mask[3, 0] = 1

    valid_mask = MaskManager.create_ocean_current_domain_mask(
        lats, lons, land_mask, cutoff_lat=-80.0
    )

    # Lat -85 and -82 are south of -80 -> mask must be 0
    assert (valid_mask[:2, :] == 0).all()
    # Lat -78 ocean -> mask must be 1
    assert (valid_mask[2, :] == 1).all()
    # Lat -70 land at lon 0 -> mask must be 0
    assert valid_mask[3, 0] == 0
    # Lat -70 ocean at lon 1 -> mask must be 1
    assert valid_mask[3, 1] == 1


def test_anti_zero_filling_sst_detection():
    # SST containing 0.0 K (unphysical absolute zero)
    bad_sst = np.array([[273.15, 0.0], [274.0, 275.0]], dtype=np.float32)
    ok, msg = MaskManager.validate_no_accidental_zero_fill(bad_sst, "sst")
    assert not ok
    assert "Accidental zero-fill detected in 'sst'" in msg


def test_anti_zero_filling_ocean_currents():
    # Ocean currents with zeros in unobserved zone
    ocean_u = np.full((4, 2), np.nan, dtype=np.float32)
    ocean_mask = np.zeros((4, 2), dtype=np.int8)
    ocean_mask[2:, :] = 1  # North of 80°S is valid, south is 0

    # Fill valid zone with real current
    ocean_u[2:, :] = 0.2
    # Accidentally zero-fill the unobserved zone
    ocean_u[0, 0] = 0.0

    ok, msg = MaskManager.validate_no_accidental_zero_fill(
        ocean_u, "ocean_u", expected_missing_mask=ocean_mask
    )
    assert not ok
    assert "Accidental zero-fill detected in 'ocean_u' south of 80°S" in msg

    # If unobserved zone is NaN, it should pass
    ocean_u[0, 0] = np.nan
    ok_nan, msg_nan = MaskManager.validate_no_accidental_zero_fill(
        ocean_u, "ocean_u", expected_missing_mask=ocean_mask
    )
    assert ok_nan
