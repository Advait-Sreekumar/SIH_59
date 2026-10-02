"""Geodesic helpers (WGS84). Distances are ALWAYS in kilometres, never degrees.

We use pyproj's ``Geod`` (true WGS84 ellipsoidal geodesics) as the authoritative
engine and also expose a vectorised haversine (spherical) for speed. Iceberg
position errors and drift displacements are computed with these — the polar
distortion of degree-based distances would otherwise inflate cross-track error.
"""
from __future__ import annotations

import numpy as np
from pyproj import Geod

_GEOD = Geod(ellps="WGS84")
EARTH_RADIUS_KM = 6371.0088  # IUGG mean radius


def geodesic_km(lat1, lon1, lat2, lon2):
    """WGS84 ellipsoidal geodesic distance in km. Accepts scalars or arrays."""
    lon1, lat1, lon2, lat2 = np.broadcast_arrays(
        np.asarray(lon1, float), np.asarray(lat1, float),
        np.asarray(lon2, float), np.asarray(lat2, float),
    )
    scalar = lon1.ndim == 0
    _, _, dist_m = _GEOD.inv(
        np.atleast_1d(lon1), np.atleast_1d(lat1),
        np.atleast_1d(lon2), np.atleast_1d(lat2),
    )
    out = np.asarray(dist_m, float) / 1000.0
    return float(out[0]) if scalar else out.reshape(np.shape(lat1))


def haversine_km(lat1, lon1, lat2, lon2):
    """Spherical great-circle distance in km (fast, vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def destination(lat, lon, east_km, north_km):
    """Advance from (lat, lon) by a local ENU displacement (km east, km north).

    Converts the displacement to an azimuth + distance and uses the WGS84
    forward geodesic, so it stays correct at high southern latitudes.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    east_km = np.asarray(east_km, float)
    north_km = np.asarray(north_km, float)
    scalar = lat.ndim == 0
    dist_m = np.hypot(east_km, north_km) * 1000.0
    az = np.degrees(np.arctan2(east_km, north_km))  # 0=N, 90=E
    lon2, lat2, _ = _GEOD.fwd(
        np.atleast_1d(lon), np.atleast_1d(lat),
        np.atleast_1d(az), np.atleast_1d(dist_m),
    )
    lon2 = ((np.asarray(lon2, float) + 180.0) % 360.0) - 180.0
    lat2 = np.asarray(lat2, float)
    if scalar:
        return float(lat2[0]), float(lon2[0])
    return lat2.reshape(lat.shape), lon2.reshape(lon.shape)


def enu_step_km(lat1, lon1, lat2, lon2):
    """Local ENU displacement (east_km, north_km) from point 1 to point 2."""
    az12, _, dist_m = _GEOD.inv(
        np.atleast_1d(np.asarray(lon1, float)), np.atleast_1d(np.asarray(lat1, float)),
        np.atleast_1d(np.asarray(lon2, float)), np.atleast_1d(np.asarray(lat2, float)),
    )
    dist_km = np.asarray(dist_m, float) / 1000.0
    az = np.radians(np.asarray(az12, float))
    east = dist_km * np.sin(az)
    north = dist_km * np.cos(az)
    if np.isscalar(lat1) and np.isscalar(lon1):
        return float(east[0]), float(north[0])
    return east, north


def bearing_deg(lat1, lon1, lat2, lon2):
    """WGS84 forward geodesic bearing (degrees true, 0-360) from point 1 to 2."""
    az12, _, _ = _GEOD.inv(
        np.atleast_1d(np.asarray(lon1, float)), np.atleast_1d(np.asarray(lat1, float)),
        np.atleast_1d(np.asarray(lon2, float)), np.atleast_1d(np.asarray(lat2, float)),
    )
    out = (np.asarray(az12, float) + 360.0) % 360.0
    scalar = np.isscalar(lat1) and np.isscalar(lon1)
    return float(out[0]) if scalar else out
