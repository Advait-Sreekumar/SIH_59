"""Geodesic helper tests, incl. a known polar case (never degrees)."""
import numpy as np

from ps59.geo import geodesic_km, haversine_km, destination, enu_step_km


def test_known_polar_distance():
    # One degree of latitude near 70 S is ~111.57 km on WGS84.
    d = geodesic_km(-70.0, 0.0, -71.0, 0.0)
    assert abs(d - 111.57) < 0.5


def test_longitude_shrinks_toward_pole():
    # 1 deg of longitude spans far less distance at -70 than at the equator.
    near_pole = geodesic_km(-70.0, 0.0, -70.0, 1.0)
    equator = geodesic_km(0.0, 0.0, 0.0, 1.0)
    assert near_pole < 0.5 * equator


def test_haversine_close_to_geodesic():
    d_g = geodesic_km(-65.0, -45.0, -66.0, -44.0)
    d_h = haversine_km(-65.0, -45.0, -66.0, -44.0)
    assert abs(d_g - d_h) / d_g < 0.01


def test_destination_enu_roundtrip():
    lat0, lon0 = -68.0, 30.0
    lat1, lon1 = destination(lat0, lon0, 40.0, -25.0)  # 40 km E, 25 km S
    e, n = enu_step_km(lat0, lon0, lat1, lon1)
    assert abs(e - 40.0) < 0.2 and abs(n + 25.0) < 0.2


def test_vectorized():
    d = geodesic_km(np.array([-70, -60]), np.array([0, 0]),
                    np.array([-71, -61]), np.array([0, 0]))
    assert d.shape == (2,) and np.all(d > 100)
