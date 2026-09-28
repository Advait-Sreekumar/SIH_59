"""Climatology-forced free-drift model (NOT full physics — say so everywhere).

The forcing is a **single-day GLORYS current climatology** plus a **monthly SIC
climatology** (from the real NSIDC daily fields, train years only). There is no
wind. So this is an empirical free-drift *transfer* model:

    v_iceberg = a_w * R(theta) . v_current * (1 - a_ice * SIC)

  * a_w    - fraction of the surface current the berg's keel picks up
  * theta  - net deflection angle (Coriolis + keel drag), fitted, sign free
  * a_ice  - how strongly heavy pack ice (high SIC) locks the berg in place

The sea-surface-slope / geostrophic contribution is already embedded in the
GLORYS current field (geostrophic + ageostrophic), so a separate zos-gradient
term would double-count and is intentionally not added. Coefficients are fitted
on TRAIN samples only by a small Nelder-Mead optimisation minimising mean
geodesic position error; fitted values are logged. If this does not beat
constant-velocity, that is reported plainly (missing wind + static currents are
the expected reasons) and it motivates the M3 ML residual.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata

from ps59.geo import destination, geodesic_km

MS_TO_KMDAY = 86.4  # 1 m/s = 86.4 km/day
LEAD_SNAPSHOTS = (1, 2, 3, 5, 7)


class ForcingField:
    """Static climatology forcing (GLORYS current + monthly NSIDC SIC)."""

    def __init__(self, cur_lat, cur_lon, cur_u, cur_v, sic_lat, sic_lon, sic_month):
        self._u = RegularGridInterpolator((cur_lat, cur_lon), cur_u,
                                          bounds_error=False, fill_value=np.nan)
        self._v = RegularGridInterpolator((cur_lat, cur_lon), cur_v,
                                          bounds_error=False, fill_value=np.nan)
        self._sic = [RegularGridInterpolator((sic_lat, sic_lon), sic_month[m],
                                             bounds_error=False, fill_value=0.0)
                     for m in range(12)]
        self.provenance = {}

    # ---- construction ---- #
    @staticmethod
    def build(manifest: dict, train_years=(2020, 2021)) -> "ForcingField":
        import sys
        repo = Path(__file__).resolve().parents[2]
        if str(repo / "Code") not in sys.path:
            sys.path.insert(0, str(repo / "Code"))
        from state_builder.adapters.ocean import OceanAdapter
        from state_builder.adapters.sea_ice import SeaIceAdapter

        root = Path(manifest["data_root"])
        # --- GLORYS current climatology (Southern Ocean subset lat<=-40) ---
        cur_dir = root / manifest["ocean_currents"].get("dir", ".")
        cur_file = sorted(cur_dir.glob(manifest["ocean_currents"]["pattern"]))[0]
        cur = OceanAdapter.load_currents(cur_file)
        clat = np.asarray(cur["lats"], float)
        clon = np.asarray(cur["lons"], float)
        sub = clat <= -40.0
        clat = clat[sub]
        u = np.nan_to_num(cur["data_u"][0][sub, :], nan=0.0).astype(np.float32)
        v = np.nan_to_num(cur["data_v"][0][sub, :], nan=0.0).astype(np.float32)

        # --- monthly SIC climatology on a forcing lat/lon grid (train years) ---
        flat = np.arange(-80.0, -39.999, 0.25)
        flon = np.arange(-180.0, 180.0, 0.25)
        gy, gx = np.meshgrid(flat, flon, indexing="ij")
        sic_dir = root / manifest["sic"].get("dir", "sic")
        acc = [np.zeros((flat.size, flon.size), np.float32) for _ in range(12)]
        cnt = [0] * 12
        for yr in train_years:
            fs = [f for f in sorted(sic_dir.glob(manifest["sic"]["pattern"]))
                  if f"pss25_{yr}" in f.name]
            if not fs:
                continue
            raw = SeaIceAdapter.load_sic(fs[0])
            times = pd.to_datetime(raw["times"])
            nlat = np.asarray(raw["lats"], float).ravel()
            nlon = np.asarray(raw["lons"], float).ravel()
            for month in range(1, 13):
                idx = np.where(times.month == month)[0]
                if len(idx) == 0:
                    continue
                day = raw["data"][idx[len(idx) // 2]].ravel()  # mid-month day
                ok = np.isfinite(day) & np.isfinite(nlat) & np.isfinite(nlon)
                grid = griddata((nlat[ok], nlon[ok]), day[ok], (gy, gx), method="nearest")
                acc[month - 1] += np.nan_to_num(grid, nan=0.0).astype(np.float32)
                cnt[month - 1] += 1
        sic_month = np.stack([acc[m] / cnt[m] if cnt[m] else acc[m] for m in range(12)])

        ff = ForcingField(clat, clon, u, v, flat, flon, sic_month)
        ff.provenance = {
            "current": f"GLORYS single-day climatology ({cur_file.name}), lat<=-40 subset",
            "sic": f"NSIDC monthly SIC climatology from train years {train_years}",
        }
        return ff

    # ---- sampling ---- #
    def current(self, lat, lon) -> Tuple[np.ndarray, np.ndarray]:
        pts = np.column_stack([np.asarray(lat, float), np.asarray(lon, float)])
        return np.nan_to_num(self._u(pts), nan=0.0), np.nan_to_num(self._v(pts), nan=0.0)

    def sic(self, lat, lon, month) -> np.ndarray:
        pts = np.column_stack([np.asarray(lat, float), np.asarray(lon, float)])
        month = np.asarray(month, int)
        out = np.zeros(len(pts), float)
        for m in range(1, 13):
            sel = month == m
            if sel.any():
                out[sel] = self._sic[m - 1](pts[sel])
        return np.clip(out, 0.0, 1.0)

    def save(self, path):
        # cache the raw grids for offline rebuild
        pass  # forcing is cheap to rebuild; explicit npz caching handled by train.py


@dataclass
class DriftParams:
    a_w: float = 0.8       # current-transfer fraction
    theta_deg: float = 0.0  # deflection angle (deg), sign free
    a_ice: float = 0.3     # sea-ice locking coefficient

    def as_vector(self):
        return np.array([self.a_w, self.theta_deg, self.a_ice], float)

    @staticmethod
    def from_vector(x):
        return DriftParams(float(x[0]), float(x[1]), float(x[2]))


class DriftModel:
    """Climatology-forced free-drift transfer model (see module docstring)."""

    def __init__(self, forcing: ForcingField, params: Optional[DriftParams] = None,
                 substeps_per_day: int = 4):
        self.forcing = forcing
        self.params = params or DriftParams()
        self.substeps_per_day = substeps_per_day

    def _integrate(self, lat0, lon0, month, params: DriftParams
                   ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Forward-integrate every origin to 7 days; snapshot at each lead-day."""
        lat = np.asarray(lat0, float).copy()
        lon = np.asarray(lon0, float).copy()
        month = np.asarray(month, int)
        th = np.radians(params.theta_deg)
        cos_t, sin_t = np.cos(th), np.sin(th)
        dt = 1.0 / self.substeps_per_day
        n_steps = int(max(LEAD_SNAPSHOTS) * self.substeps_per_day)
        snaps: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for step in range(n_steps):
            u, v = self.forcing.current(lat, lon)          # m/s
            s = self.forcing.sic(lat, lon, month)
            # rotate current by theta, scale by transfer fraction and ice locking
            u_r = cos_t * u - sin_t * v
            v_r = sin_t * u + cos_t * v
            damp = params.a_w * (1.0 - np.clip(params.a_ice * s, 0.0, 0.95))
            vE = u_r * damp * MS_TO_KMDAY   # km/day east
            vN = v_r * damp * MS_TO_KMDAY   # km/day north
            lat, lon = destination(lat, lon, vE * dt, vN * dt)
            day = round((step + 1) * dt, 6)
            if abs(day - round(day)) < 1e-9 and int(round(day)) in LEAD_SNAPSHOTS:
                snaps[int(round(day))] = (lat.copy(), lon.copy())
        return snaps

    def predict(self, samples: pd.DataFrame, params: Optional[DriftParams] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
        params = params or self.params
        month = pd.to_datetime(samples["origin_time"]).dt.month.to_numpy()
        snaps = self._integrate(samples["origin_lat"].to_numpy(float),
                                samples["origin_lon"].to_numpy(float), month, params)
        lead = samples["lead_days"].to_numpy(int)
        pred_lat = samples["origin_lat"].to_numpy(float).copy()
        pred_lon = samples["origin_lon"].to_numpy(float).copy()
        for L, (la, lo) in snaps.items():
            sel = lead == L
            pred_lat[sel], pred_lon[sel] = la[sel], lo[sel]
        return pred_lat, pred_lon

    def fit(self, train: pd.DataFrame, seed: int = 59) -> DriftParams:
        """Fit {a_w, theta, a_ice} on TRAIN by minimising mean geodesic error."""
        from scipy.optimize import minimize
        tlat = train["target_lat"].to_numpy(float)
        tlon = train["target_lon"].to_numpy(float)

        def cost(x):
            p = DriftParams(a_w=np.clip(x[0], 0.0, 2.0),
                            theta_deg=np.clip(x[1], -60.0, 60.0),
                            a_ice=np.clip(x[2], 0.0, 1.0))
            plat, plon = self.predict(train, p)
            return float(np.mean(geodesic_km(plat, plon, tlat, tlon)))

        x0 = np.array([0.8, 0.0, 0.3])
        res = minimize(cost, x0, method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 300})
        self.params = DriftParams(a_w=float(np.clip(res.x[0], 0.0, 2.0)),
                                  theta_deg=float(np.clip(res.x[1], -60.0, 60.0)),
                                  a_ice=float(np.clip(res.x[2], 0.0, 1.0)))
        self.fit_result = {"train_mean_km": float(res.fun), "n_train": int(len(train)),
                           "success": bool(res.success), "iterations": int(res.nit)}
        return self.params
