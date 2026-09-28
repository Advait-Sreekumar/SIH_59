"""
Unit tests for spatial grid manager and regridding routines.
"""
import numpy as np
import pytest
from state_builder.config import GridConfig
from state_builder.spatial import (
    SpatialGridManager,
    normalize_longitude,
    regrid_regular_latlon,
    regrid_categorical_mask,
)


@pytest.fixture
def sample_grid_config():
    return GridConfig(
        spatial_reference="EPSG:4326",
        description="Test Grid",
        lat_min=-90.0,
        lat_max=-60.0,
        lat_step=0.5,
        lat_direction="ascending",
        lat_name="latitude",
        lat_units="degrees_north",
        lon_min=-180.0,
        lon_max=179.5,
        lon_step=0.5,
        lon_convention="[-180, 180)",
        lon_name="longitude",
        lon_units="degrees_east",
    )


def test_grid_manager_coordinates(sample_grid_config):
    gm = SpatialGridManager(sample_grid_config)
    assert len(gm.lats) == 61
    assert len(gm.lons) == 720
    assert gm.lats[0] == -90.0
    assert gm.lats[-1] == -60.0
    assert gm.shape == (61, 720)


def test_normalize_longitude():
    lons_360 = np.array([0.0, 90.0, 180.0, 270.0, 359.0])
    norm = normalize_longitude(lons_360, "[-180, 180)")
    expected = np.array([0.0, 90.0, -180.0, -90.0, -1.0])
    np.testing.assert_allclose(norm, expected)


def test_regrid_regular_latlon():
    src_lats = np.array([-85.0, -75.0, -65.0])
    src_lons = np.array([-100.0, 0.0, 100.0])
    src_data = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ])

    tgt_lats = np.array([-80.0, -70.0])
    tgt_lons = np.array([-50.0, 50.0])

    regridded = regrid_regular_latlon(
        src_data=src_data,
        src_lats=src_lats,
        src_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method="linear",
    )

    assert regridded.shape == (2, 2)
    # Check linear interpolation value between points
    assert not np.isnan(regridded).any()
    assert 1.0 <= regridded[0, 0] <= 9.0


def test_regrid_domain_cutoff():
    src_lats = np.array([-85.0, -75.0, -65.0])
    src_lons = np.array([-100.0, 0.0, 100.0])
    src_data = np.ones((3, 3), dtype=np.float32)

    tgt_lats = np.array([-85.0, -75.0])
    tgt_lons = np.array([0.0])

    # GLORYS cutoff at -80.0°S
    regridded = regrid_regular_latlon(
        src_data=src_data,
        src_lats=src_lats,
        src_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method="linear",
        domain_cutoff_lat=-80.0,
    )

    # Point at -85.0 is south of -80.0 -> must be NaN
    assert np.isnan(regridded[0, 0])
    # Point at -75.0 is north of -80.0 -> must be valid (1.0)
    assert not np.isnan(regridded[1, 0])
    assert regridded[1, 0] == 1.0


def test_regrid_categorical_mask():
    src_lats = np.array([-80.0, -70.0])
    src_lons = np.array([-50.0, 50.0])
    src_mask = np.array([[0, 1], [1, 0]], dtype=np.int8)

    tgt_lats = np.linspace(-80.0, -70.0, 5)
    tgt_lons = np.linspace(-50.0, 50.0, 5)

    regridded_mask = regrid_categorical_mask(
        src_mask=src_mask,
        src_lats=src_lats,
        src_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
    )

    assert regridded_mask.dtype == np.int8
    unique_vals = np.unique(regridded_mask)
    assert np.all(np.isin(unique_vals, [0, 1]))
