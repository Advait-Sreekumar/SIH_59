"""Conformal radial uncertainty for the residual model.

Distribution-free marginal coverage: on a **berg-disjoint** calibration set we
record the CV+ML radial error per lead, then the radius for nominal level q is the
finite-sample conformal quantile of those errors. No distributional assumption, and
— because calibration bergs are disjoint from both training and test bergs — no
leakage.

Two estimators live here. Plain split-conformal (`conformal_radii`/`coverage`) is
exact when calibration and test are exchangeable. When they are **not** — the
leakage-proof "combined" split calibrates on earlier-year train bergs but tests on
later-year unseen bergs, and only ~18 test bergs remain — split-conformal is both
biased (temporal shift) and high-variance. `cross_conformal` (berg-disjoint K-fold)
removes both: see its docstring.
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


# --- Cross-conformal (berg-disjoint K-fold) ------------------------------------
# A single split-conformal calibration is only valid when the calibration and test
# sets are exchangeable. The leakage-proof "combined" split deliberately makes them
# non-exchangeable (calibration = earlier-year train bergs, test = later-year unseen
# bergs), which biases coverage; and a calibration drawn from the ~18 combined-test
# bergs is far too small to be stable. Berg-disjoint K-fold cross-conformal fixes
# both: every test berg's samples are scored against a radius calibrated on the OTHER
# folds' bergs (never its own), so calibration stays berg-disjoint from what it
# covers, all test bergs contribute to coverage, and the per-fold radii are averaged
# to a stable deployed radius. See Vovk (2015), cross-conformal prediction.

def _berg_folds(bergs: np.ndarray, k_folds: int, seed: int) -> List[set]:
    ub = np.array(sorted(set(bergs)))
    perm = np.random.default_rng(seed).permutation(len(ub))
    k = min(k_folds, len(ub))
    return [set(ub[perm[i::k]]) for i in range(k)]


def cross_conformal(err: np.ndarray, leads: np.ndarray, bergs: np.ndarray,
                    levels=DEFAULT_LEVELS, k_folds: int = 6, seed: int = 59) -> dict:
    """Berg-disjoint K-fold cross-conformal coverage + deployed radii.

    Returns ``{"coverage": rows, "radii": {lead: {q: R}}}`` where each row's
    ``empirical_coverage`` is the out-of-fold estimate (each sample scored against a
    radius calibrated on bergs outside its fold) and ``radius_km`` is the deployed
    radius = mean of the per-fold radii. Model errors must be out-of-sample for every
    berg (model fit on data disjoint from all these bergs) for the estimate to hold.
    """
    err = np.asarray(err, float); leads = np.asarray(leads); bergs = np.asarray(bergs)
    folds = _berg_folds(bergs, k_folds, seed)
    fold_radii: List[Dict[int, Dict[float, float]]] = []
    covered = {float(q): np.zeros(len(err), bool) for q in levels}
    assessed = np.zeros(len(err), bool)
    for f in folds:
        in_f = np.array([b in f for b in bergs])
        if in_f.sum() == 0 or (~in_f).sum() == 0:
            continue
        radii = conformal_radii(err[~in_f], leads[~in_f], levels)  # calib on complement
        fold_radii.append(radii)
        for i in np.where(in_f)[0]:
            L = int(leads[i])
            if L not in radii:
                continue
            assessed[i] = True
            for q in levels:
                covered[float(q)][i] = err[i] <= radii[L][float(q)]
    deployed: Dict[int, Dict[float, float]] = {}
    for L in np.unique(leads):
        Li = int(L)
        deployed[Li] = {float(q): float(np.mean([fr[Li][float(q)] for fr in fold_radii
                                                 if Li in fr])) for q in levels}
    rows = []
    for L in np.unique(leads):
        Li = int(L); mL = (leads == L) & assessed; n = int(mL.sum())
        for q in levels:
            emp = float(covered[float(q)][mL].mean()) if n else float("nan")
            rows.append({"lead_days": Li, "nominal": float(q),
                         "radius_km": deployed[Li][float(q)],
                         "empirical_coverage": emp, "n_test": n})
    return {"coverage": rows, "radii": deployed}


def cross_conformal_sigma(err, leads, bergs, k_folds: int = 6, seed: int = 59) -> Dict[int, float]:
    """Deployed 1-sigma-equivalent radius per lead (cross-conformal radius at 68.3%)."""
    r = cross_conformal(err, leads, bergs, levels=(0.683,), k_folds=k_folds, seed=seed)
    return {L: r["radii"][L][0.683] for L in r["radii"]}


def cross_conformal_curve(err, leads, bergs, grid=np.linspace(0.05, 0.95, 19),
                          k_folds: int = 6, seed: int = 59) -> Dict[str, list]:
    """Aggregate nominal-vs-empirical cross-conformal coverage (averaged over leads)."""
    levels = tuple(float(q) for q in grid)
    rows = cross_conformal(err, leads, bergs, levels=levels,
                           k_folds=k_folds, seed=seed)["coverage"]
    by_q: Dict[float, list] = {}
    for row in rows:
        by_q.setdefault(row["nominal"], []).append(row["empirical_coverage"])
    nominal = sorted(by_q)
    return {"nominal": [float(q) for q in nominal],
            "empirical": [float(np.nanmean(by_q[q])) for q in nominal]}
