"""Leakage-free hindcast of the risk map.

Does the risk map actually mark where icebergs go? We hold out a berg-disjoint set
(the model never trains on them), build the encounter map from *their* out-of-sample
forecasts, then ask: is the total risk at each held-out berg's TRUE position higher
than at latitude-matched control cells? The discrimination metric is a matched AUC
(probability a truth cell outranks a random ocean control at the same latitude),
per lead and pooled, with berg-level bootstrap CIs. Reported honestly, weak or not.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ps59.contracts.state import GridSpec


def _cell_of(lat: float, lon: float, grid: GridSpec):
    j = min(max(int(round((lat - grid.lat_min) / grid.step)), 0), grid.n_lat - 1)
    i = int(round(((lon - grid.lon_min) % 360.0) / grid.step)) % grid.n_lon
    return j, i


def _ocean_cols_by_row(land_mask: np.ndarray) -> Dict[int, np.ndarray]:
    """For each grid row, the column indices that are ocean (for matched controls)."""
    out = {}
    for j in range(land_mask.shape[0]):
        cols = np.where(~land_mask[j].astype(bool))[0]
        if len(cols):
            out[j] = cols
    return out


def matched_controls(grid: GridSpec, ocean_cols: Dict[int, np.ndarray],
                     j_truth: int, k: int, lat_halfwidth_deg: float,
                     rng: np.random.Generator):
    """k random ocean cells within +/- lat_halfwidth of the truth latitude row."""
    dj = int(round(lat_halfwidth_deg / grid.step))
    rows = [j for j in range(max(0, j_truth - dj), min(grid.n_lat, j_truth + dj + 1))
            if j in ocean_cols]
    picks = []
    for _ in range(k):
        j = rows[rng.integers(len(rows))] if rows else j_truth
        cols = ocean_cols.get(j)
        if cols is None or len(cols) == 0:
            continue
        i = int(cols[rng.integers(len(cols))])
        picks.append((j, i))
    return picks


def _matched_auc(r_truth: float, r_controls: List[float]) -> float:
    """Probability the truth risk outranks a matched control (0.5 for ties)."""
    if not r_controls:
        return float("nan")
    wins = sum((r_truth > c) + 0.5 * (r_truth == c) for c in r_controls)
    return wins / len(r_controls)


def hindcast_discrimination(risk_by_lead: Dict[int, np.ndarray], grid: GridSpec,
                            land_mask: np.ndarray, eval_rows: List[dict],
                            controls_per_point: int = 20,
                            lat_halfwidth_deg: float = 2.0,
                            n_boot: int = 1000, seed: int = 59) -> List[dict]:
    """Per-lead + pooled matched-AUC with berg-level bootstrap CIs.

    ``eval_rows``: {berg_id, lead, truth_lat, truth_lon}. Only rows whose truth
    falls on the canonical grid (lat in [lat_min, lat_max]) are scored.
    """
    rng = np.random.default_rng(seed)
    ocean_cols = _ocean_cols_by_row(np.asarray(land_mask))
    scored = []  # per point: {berg, lead, auc}
    for row in eval_rows:
        L = int(row["lead"]); tlat = row["truth_lat"]; tlon = row["truth_lon"]
        if L not in risk_by_lead:
            continue
        if not (grid.lat_min <= tlat <= grid.lat_max):
            continue                                   # truth north of the grid
        risk = risk_by_lead[L]
        jt, it = _cell_of(tlat, tlon, grid)
        r_truth = float(risk[jt, it])
        ctrl = matched_controls(grid, ocean_cols, jt, controls_per_point,
                                lat_halfwidth_deg, rng)
        r_ctrl = [float(risk[j, i]) for j, i in ctrl]
        a = _matched_auc(r_truth, r_ctrl)
        if np.isfinite(a):
            scored.append({"berg": row["berg_id"], "lead": L, "auc": a,
                           "r_truth": r_truth,
                           "r_ctrl_mean": float(np.mean(r_ctrl)) if r_ctrl else np.nan})

    def _boot_ci(points: List[dict]) -> dict:
        if not points:
            return {"n": 0, "auc": float("nan"), "lo": float("nan"), "hi": float("nan"),
                    "mean_r_truth": float("nan"), "mean_r_ctrl": float("nan")}
        bergs = sorted({p["berg"] for p in points})
        by_berg = {b: [p["auc"] for p in points if p["berg"] == b] for b in bergs}
        point_auc = float(np.mean([p["auc"] for p in points]))
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(bergs), len(bergs))
            vals = []
            for idx in pick:
                vals.extend(by_berg[bergs[idx]])
            boots.append(np.mean(vals))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"n": len(points), "n_bergs": len(bergs), "auc": point_auc,
                "lo": float(lo), "hi": float(hi),
                "mean_r_truth": float(np.mean([p["r_truth"] for p in points])),
                "mean_r_ctrl": float(np.mean([p["r_ctrl_mean"] for p in points]))}

    rows = []
    for L in sorted({p["lead"] for p in scored}):
        r = _boot_ci([p for p in scored if p["lead"] == L]); r["lead"] = L
        rows.append(r)
    pooled = _boot_ci(scored); pooled["lead"] = "all"
    rows.append(pooled)
    return rows


# --------------------------------------------------------------------------- #
# Harder, harder-to-game metrics + generic berg bootstrap (used by the M4      #
# multi-origin hardening driver; a matched AUC of 1.0 on a handful of bergs is #
# easy to attack, so we add a rank-percentile and a top-k% area-capture metric #
# and always bootstrap over icebergs, never points).                          #
# --------------------------------------------------------------------------- #
def ocean_cols_by_row(land_mask: np.ndarray) -> Dict[int, np.ndarray]:
    """Public wrapper: {row -> ocean column indices} (see ``_ocean_cols_by_row``)."""
    return _ocean_cols_by_row(np.asarray(land_mask))


def cell_of(lat: float, lon: float, grid: GridSpec):
    """Public wrapper for the canonical (lat, lon) -> (j, i) cell mapping."""
    return _cell_of(lat, lon, grid)


def band_ocean_values(risk: np.ndarray, grid: GridSpec,
                      ocean_cols: Dict[int, np.ndarray], j_truth: int,
                      lat_halfwidth_deg: float) -> np.ndarray:
    """All ocean-cell risk values within +/- lat_halfwidth of the truth row.

    This is the reference population against which a truth cell's risk is ranked
    (latitude-matched, so latitude alone cannot explain a high rank).
    """
    dj = int(round(lat_halfwidth_deg / grid.step))
    risk = np.asarray(risk)
    parts = []
    for j in range(max(0, j_truth - dj), min(grid.n_lat, j_truth + dj + 1)):
        cols = ocean_cols.get(j)
        if cols is not None and len(cols):
            parts.append(risk[j, cols])
    return np.concatenate(parts) if parts else np.array([])


def rank_percentile(r_truth: float, band_values: np.ndarray) -> float:
    """Fraction of latitude-band ocean cells the truth cell outranks (0.5 for
    ties). 0.5 = chance; 1.0 = the truth cell is the single riskiest in its band.
    Harder to saturate than a 20-control AUC because it ranks against the whole
    band (~thousands of cells), not 20 draws.
    """
    b = np.asarray(band_values, float)
    if b.size == 0:
        return float("nan")
    return float((np.sum(b < r_truth) + 0.5 * np.sum(b == r_truth)) / b.size)


def topk_capture(r_truth: float, band_values: np.ndarray, k_frac: float) -> float:
    """1.0 if the truth cell is inside the top ``k_frac`` fraction of the
    latitude band's ocean cells by risk, else 0.0 (a precision/recall-style
    'does the flagged area capture the berg?' check; ``k_frac`` is the flagged
    ocean-area fraction)."""
    b = np.asarray(band_values, float)
    if b.size == 0:
        return float("nan")
    thr = float(np.quantile(b, 1.0 - k_frac))
    return float(r_truth >= thr)


def berg_bootstrap_ci(vals, bergs, n_boot: int = 1000, seed: int = 59):
    """Mean of ``vals`` with a 95% CI from resampling ICEBERGS (not points), since
    a berg's points are correlated. Returns (mean, lo, hi, n_bergs). NaNs dropped.
    """
    vals = np.asarray(vals, float)
    bergs = np.asarray(bergs)
    ok = np.isfinite(vals)
    vals, bergs = vals[ok], bergs[ok]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    ub = sorted(set(bergs.tolist()))
    by = {b: vals[bergs == b] for b in ub}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.integers(0, len(ub), len(ub))
        boots[t] = np.concatenate([by[ub[i]] for i in pick]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi), len(ub)
