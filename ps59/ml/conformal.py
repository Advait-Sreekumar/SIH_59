"""Split-conformal radial uncertainty for the residual model.

Distribution-free marginal coverage: on a **berg-disjoint** calibration set we
record the CV+ML radial error per lead, then the radius for nominal level q is the
finite-sample conformal quantile of those errors. Coverage is then checked once on
the held-out test set. No distributional assumption, and — because calibration
bergs are disjoint from both training and test bergs — no leakage.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np


DEFAULT_LEVELS = (0.5, 0.8, 0.9)


def radius_at(scores: np.ndarray, q: float) -> float:
    """Finite-sample split-conformal radius for nominal coverage ``q``."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * q))
    if k > n:                      # not enough calibration points for this level
        return float(s[-1])
    return float(s[k - 1])


def conformal_radii(cal_err: np.ndarray, cal_leads: np.ndarray,
                    levels=DEFAULT_LEVELS) -> Dict[int, Dict[float, float]]:
    """Per-lead radii {lead: {q: R_q}} from calibration radial errors."""
    cal_err = np.asarray(cal_err, float); cal_leads = np.asarray(cal_leads)
    out: Dict[int, Dict[float, float]] = {}
    for L in np.unique(cal_leads):
        s = cal_err[cal_leads == L]
        out[int(L)] = {float(q): radius_at(s, q) for q in levels}
    return out


def coverage(test_err: np.ndarray, test_leads: np.ndarray,
             radii: Dict[int, Dict[float, float]], levels=DEFAULT_LEVELS) -> List[dict]:
    """Empirical coverage + mean radius per (lead, level) on the test set."""
    test_err = np.asarray(test_err, float); test_leads = np.asarray(test_leads)
    rows = []
    for L in sorted(radii):
        m = test_leads == L
        n = int(m.sum())
        for q in levels:
            R = radii[L][float(q)]
            emp = float(np.mean(test_err[m] <= R)) if n else float("nan")
            rows.append({"lead_days": int(L), "nominal": float(q), "radius_km": R,
                         "empirical_coverage": emp, "n_test": n})
    return rows


def sigma_km_per_lead(cal_err: np.ndarray, cal_leads: np.ndarray) -> Dict[int, float]:
    """1-sigma-equivalent isotropic radius per lead (conformal radius at 68.3%),
    for populating IcebergForecast/TrajectoryPoint sigma fields."""
    r = conformal_radii(cal_err, cal_leads, levels=(0.683,))
    return {L: r[L][0.683] for L in r}


def calibration_curve(cal_err, cal_leads, test_err, test_leads,
                      grid=np.linspace(0.05, 0.95, 19)) -> Dict[str, list]:
    """Aggregate nominal-vs-empirical coverage (averaged over leads) for a plot."""
    cal_err = np.asarray(cal_err, float); cal_leads = np.asarray(cal_leads)
    test_err = np.asarray(test_err, float); test_leads = np.asarray(test_leads)
    leads = np.unique(cal_leads)
    nominal, empirical = [], []
    for q in grid:
        covs = []
        for L in leads:
            R = radius_at(cal_err[cal_leads == L], float(q))
            m = test_leads == L
            if m.any():
                covs.append(float(np.mean(test_err[m] <= R)))
        nominal.append(float(q))
        empirical.append(float(np.mean(covs)) if covs else float("nan"))
    return {"nominal": nominal, "empirical": empirical}
