"""M3 feature groundwork — built and TESTED now, trained later.

`build_features` turns (berg, t0, lead) samples into a numeric design matrix:
recent motion (ENU velocity, speed, heading), berg size, SIC at the berg, season
(sin/cos of day-of-year), distance-to-coast and bathymetry, and the
physics-predicted displacement for that lead (so the ML model learns a *residual*
on top of physics). Every external field is optional so the function is unit-
testable without the full State or forcing; missing inputs yield NaN columns.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from ps59.geo import enu_step_km
from ps59.physics.baselines import _segment_step_cumsums


class StateStatics:
    """Distance-to-coast (km) and bathymetry (m) samplers over the canonical grid."""

    def __init__(self, lats, lons, dist_coast_km, bathymetry_m):
        from scipy.interpolate import RegularGridInterpolator
        self._dc = RegularGridInterpolator((lats, lons), dist_coast_km,
                                           bounds_error=False, fill_value=np.nan)
        self._bz = RegularGridInterpolator((lats, lons), bathymetry_m,
                                           bounds_error=False, fill_value=np.nan)

    @staticmethod
    def from_state(ds) -> "StateStatics":
        from scipy.ndimage import distance_transform_edt
        lats = ds["latitude"].values
        lons = ds["longitude"].values
        land = ds["land_mask"].values.astype(bool)
        # crude km/cell for the distance transform (0.25 deg ~ 27.8 km in lat)
        cell_km = 0.25 * 111.32
        dist = distance_transform_edt(~land) * cell_km
        return StateStatics(lats, lons, dist.astype(np.float32),
                            ds["bathymetry"].values.astype(np.float32))

    def sample(self, lat, lon):
        pts = np.column_stack([np.asarray(lat, float), np.asarray(lon, float)])
        return self._dc(pts), self._bz(pts)


def _recent_velocity(samples: pd.DataFrame, segments, n_days: int = 3):
    cache = {sid: _segment_step_cumsums(seg) for sid, seg in segments.items()}
    vE = np.zeros(len(samples)); vN = np.zeros(len(samples))
    for r, (sid, i) in enumerate(zip(samples["segment_id"], samples["origin_pos"])):
        cumE, cumN, cumD = cache[sid]
        i = int(i)
        if i == 0:
            continue
        lo = max(0, i - n_days)
        d = cumD[i] - cumD[lo]
        if d > 0:
            vE[r] = (cumE[i] - cumE[lo]) / d
            vN[r] = (cumN[i] - cumN[lo]) / d
    return vE, vN


FEATURE_NAMES = [
    "recent_vE_kmday", "recent_vN_kmday", "recent_speed_kmday", "recent_heading_rad",
    "size_km2", "sic_at_berg", "sin_doy", "cos_doy",
    "dist_coast_km", "bathymetry_m", "lead_days", "phys_dE_km", "phys_dN_km",
]


def build_features(samples: pd.DataFrame, segments, forcing=None,
                   statics: Optional[StateStatics] = None,
                   drift_model=None, n_days: int = 3) -> Tuple[pd.DataFrame, List[str]]:
    n = len(samples)
    vE, vN = _recent_velocity(samples, segments, n_days)
    speed = np.hypot(vE, vN)
    heading = np.arctan2(vE, vN)  # 0 = north
    olat = samples["origin_lat"].to_numpy(float)
    olon = samples["origin_lon"].to_numpy(float)
    otime = pd.to_datetime(samples["origin_time"])
    doy = otime.dt.dayofyear.to_numpy(float)

    feat = {
        "recent_vE_kmday": vE, "recent_vN_kmday": vN,
        "recent_speed_kmday": speed, "recent_heading_rad": heading,
        "size_km2": samples.get("origin_size", pd.Series(np.full(n, np.nan))).to_numpy(float),
        "sic_at_berg": np.full(n, np.nan),
        "sin_doy": np.sin(2 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        "dist_coast_km": np.full(n, np.nan), "bathymetry_m": np.full(n, np.nan),
        "lead_days": samples["lead_days"].to_numpy(float),
        "phys_dE_km": np.full(n, np.nan), "phys_dN_km": np.full(n, np.nan),
    }
    if forcing is not None:
        feat["sic_at_berg"] = forcing.sic(olat, olon, otime.dt.month.to_numpy())
    if statics is not None:
        dc, bz = statics.sample(olat, olon)
        feat["dist_coast_km"], feat["bathymetry_m"] = dc, bz
    if drift_model is not None:
        plat, plon = drift_model.predict(samples)
        dE, dN = enu_step_km(olat, olon, plat, plon)
        feat["phys_dE_km"], feat["phys_dN_km"] = dE, dN

    return pd.DataFrame(feat)[FEATURE_NAMES], FEATURE_NAMES
