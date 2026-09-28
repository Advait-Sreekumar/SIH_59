"""
Unit tests for derived shared physical feature utilities.
Tests:
- Vector magnitude (wind/current speed)
- Vector direction (degrees)
- Day of year cyclical encodings (sin, cos)
- Spatial coordinate channels
"""
import numpy as np
import pandas as pd
import pytest

from state_builder.features.derived import DerivedFeatureEngine


def test_vector_magnitude_and_direction():
    u = np.array([3.0, 0.0, -4.0, np.nan], dtype=np.float32)
    v = np.array([4.0, 5.0, 0.0, 1.0], dtype=np.float32)

    mag = DerivedFeatureEngine.compute_vector_magnitude(u, v)
    direc = DerivedFeatureEngine.compute_vector_direction(u, v)

    # 3-4-5 triangle -> magnitude 5.0
    assert mag[0] == 5.0
    assert mag[1] == 5.0
    assert mag[2] == 4.0
    assert np.isnan(mag[3])

    # Direction: u=0, v=5 -> 90 degrees (North)
    assert direc[1] == 90.0
    # u=-4, v=0 -> 180 degrees (West)
    assert direc[2] == 180.0
    assert np.isnan(direc[3])


def test_day_of_year_cyclical():
    # Test mid-summer (Jan 1) vs mid-winter (July 2)
    times = pd.to_datetime(["2023-01-01", "2023-07-02"])
    sin_doy, cos_doy = DerivedFeatureEngine.compute_day_of_year_cyclical(times)

    assert len(sin_doy) == 2
    assert len(cos_doy) == 2
    # Check bounded within [-1.0, 1.0]
    assert np.all(sin_doy >= -1.0) and np.all(sin_doy <= 1.0)
    assert np.all(cos_doy >= -1.0) and np.all(cos_doy <= 1.0)
    # Jan 1 angle is close to 0 -> sin ~ 0, cos ~ 1
    assert abs(cos_doy[0] - 1.0) < 0.05


def test_spatial_coordinate_channels():
    lats = np.array([-90.0, -75.0, -60.0], dtype=np.float32)
    lons = np.array([-180.0, 0.0, 180.0], dtype=np.float32)

    norm_lat, norm_lon = DerivedFeatureEngine.compute_spatial_coordinate_channels(lats, lons)

    assert norm_lat.shape == (3, 3)
    assert norm_lon.shape == (3, 3)

    # South pole is -1.0, northern edge is 1.0
    assert norm_lat[0, 0] == -1.0
    assert norm_lat[-1, 0] == 1.0

    # Lon -180 is -1.0, Lon 180 is 1.0
    assert norm_lon[0, 0] == -1.0
    assert norm_lon[0, -1] == 1.0
