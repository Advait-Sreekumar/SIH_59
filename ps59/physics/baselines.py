"""Baselines. These define the bar physics must clear, so they are built to be
strong — constant-velocity in particular is tuned on train and is typically hard
to beat for icebergs at short lead.

  persistence         : the berg does not move.
  constant_velocity   : extrapolate the mean ENU velocity of the last N days
                        (N tuned on train only) along a WGS84 geodesic.
  climatological_drift: mean per-cell daily drift learned from train, extrapolated.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ps59.geo import destination, enu_step_km

CELL_DEG = 2.0


# ----------------------------- persistence --------------------------------- #
def predict_persistence(samples: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    return samples["origin_lat"].to_numpy(float), samples["origin_lon"].to_numpy(float)


# --------------------------- constant velocity ----------------------------- #
def _segment_step_cumsums(seg: Dict[str, np.ndarray]):
    lat, lon = seg["lat"], seg["lon"]
    day = seg["day"].astype(float)
    if len(lat) < 2:
        z = np.zeros(1)
        return z, z, z
    e, n = enu_step_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dd = np.diff(day)
    cumE = np.concatenate([[0.0], np.cumsum(e)])
    cumN = np.concatenate([[0.0], np.cumsum(n)])
    cumD = np.concatenate([[0.0], np.cumsum(dd)])
    return cumE, cumN, cumD


def predict_constant_velocity(samples: pd.DataFrame, segments: Dict[str, Dict],
                              n_days: int) -> Tuple[np.ndarray, np.ndarray]:
    cache = {sid: _segment_step_cumsums(seg) for sid, seg in segments.items()}
    pred_lat = samples["origin_lat"].to_numpy(float).copy()
    pred_lon = samples["origin_lon"].to_numpy(float).copy()
    for r, (sid, i, lead, olat, olon) in enumerate(zip(
            samples["segment_id"], samples["origin_pos"], samples["lead_days"],
            samples["origin_lat"], samples["origin_lon"])):
        cumE, cumN, cumD = cache[sid]
        i = int(i)
        if i == 0:  # no history -> persistence
            continue
        lo = max(0, i - int(n_days))
        sumD = cumD[i] - cumD[lo]
        if sumD <= 0:
            continue
        vE = (cumE[i] - cumE[lo]) / sumD
        vN = (cumN[i] - cumN[lo]) / sumD
        la, lo2 = destination(olat, olon, vE * lead, vN * lead)
        pred_lat[r], pred_lon[r] = la, lo2
    return pred_lat, pred_lon


def tune_constant_velocity_n(train: pd.DataFrame, segments: Dict[str, Dict],
                             candidates=(2, 3, 5, 7, 10)) -> int:
    """Pick N minimising train median geodesic error (train only)."""
    from ps59.geo import geodesic_km
    best_n, best_err = candidates[0], np.inf
    for n in candidates:
        plat, plon = predict_constant_velocity(train, segments, n)
        err = np.median(geodesic_km(plat, plon,
                                    train["target_lat"].to_numpy(float),
                                    train["target_lon"].to_numpy(float)))
        if err < best_err:
            best_err, best_n = err, n
    return best_n


# ------------------------- climatological drift ---------------------------- #
def _cell_key(lat, lon, cell=CELL_DEG):
    return (np.floor(np.asarray(lat) / cell).astype(int),
            np.floor(np.asarray(lon) / cell).astype(int))


def build_drift_climatology(clean_df_train: pd.DataFrame, cell=CELL_DEG
                            ) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """Mean daily ENU drift per spatial cell, learned from TRAIN steps only."""
    accE: Dict[Tuple[int, int], list] = {}
    accN: Dict[Tuple[int, int], list] = {}
    for _, g in clean_df_train.groupby("segment_id", sort=False):
        g = g.sort_values("timestamp")
        lat = g["latitude"].to_numpy(float)
        lon = g["longitude"].to_numpy(float)
        day = (pd.to_datetime(g["timestamp"].to_numpy()).view("int64")
               // (86_400 * 1_000_000_000)).astype(float)
        if len(lat) < 2:
            continue
        e, n = enu_step_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
        dd = np.diff(day)
        dd[dd == 0] = np.nan
        vE, vN = e / dd, n / dd
        ci, cj = _cell_key(lat[:-1], lon[:-1], cell)
        for k in range(len(vE)):
            if not np.isfinite(vE[k]):
                continue
            key = (int(ci[k]), int(cj[k]))
            accE.setdefault(key, []).append(vE[k])
            accN.setdefault(key, []).append(vN[k])
    return {k: (float(np.mean(accE[k])), float(np.mean(accN[k]))) for k in accE}


def predict_climatological_drift(samples: pd.DataFrame,
                                 clim: Dict[Tuple[int, int], Tuple[float, float]],
                                 cell=CELL_DEG) -> Tuple[np.ndarray, np.ndarray]:
    olat = samples["origin_lat"].to_numpy(float)
    olon = samples["origin_lon"].to_numpy(float)
    lead = samples["lead_days"].to_numpy(float)
    ci, cj = _cell_key(olat, olon, cell)
    pred_lat, pred_lon = olat.copy(), olon.copy()
    for r in range(len(samples)):
        v = clim.get((int(ci[r]), int(cj[r])))
        if v is None:
            continue  # fall back to persistence where cell unseen
        la, lo = destination(olat[r], olon[r], v[0] * lead[r], v[1] * lead[r])
        pred_lat[r], pred_lon[r] = la, lo
    return pred_lat, pred_lon
