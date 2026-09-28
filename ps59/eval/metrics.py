"""Validation metrics: geodesic position error, berg-level bootstrap CIs, and
skill vs the constant-velocity baseline.

Fixes within one track are correlated, so the resampling unit for every
confidence interval is the **iceberg**, not the fix. Skill CIs are paired: the
same resampled berg set scores every model, so the CI is on the *difference*.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from ps59.geo import geodesic_km


def position_errors(model: str, samples: pd.DataFrame, pred_lat, pred_lon) -> pd.DataFrame:
    return pd.DataFrame({
        "model": model,
        "lead_days": samples["lead_days"].to_numpy(int),
        "iceberg_id": samples["iceberg_id"].to_numpy(),
        "error_km": geodesic_km(pred_lat, pred_lon,
                                samples["target_lat"].to_numpy(float),
                                samples["target_lon"].to_numpy(float)),
    })


def summary_table(errors_long: pd.DataFrame, baseline: str = "constant_velocity",
                  n_boot: int = 1000, seed: int = 59) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    models = list(errors_long["model"].unique())

    for lead in sorted(errors_long["lead_days"].unique()):
        sub = errors_long[errors_long["lead_days"] == lead]
        # per-model, per-berg error arrays for this lead
        by_model_berg = {
            mdl: {b: g["error_km"].to_numpy()
                  for b, g in sub[sub["model"] == mdl].groupby("iceberg_id")}
            for mdl in models
        }
        bergs = sorted(sub["iceberg_id"].unique())
        # bootstrap: resample bergs once per iteration, score every model on it
        boot_med = {m: np.empty(n_boot) for m in models}
        for b in range(n_boot):
            pick = rng.choice(bergs, size=len(bergs), replace=True)
            for m in models:
                arrs = [by_model_berg[m][bg] for bg in pick if bg in by_model_berg[m]]
                boot_med[m][b] = np.median(np.concatenate(arrs)) if arrs else np.nan

        base_med_boot = boot_med.get(baseline)
        for m in models:
            e = sub[sub["model"] == m]["error_km"].to_numpy()
            lo, hi = np.nanpercentile(boot_med[m], [2.5, 97.5])
            row = {"model": m, "lead_days": int(lead), "n": int(len(e)),
                   "median_km": float(np.median(e)), "mean_km": float(np.mean(e)),
                   "p90_km": float(np.percentile(e, 90)),
                   "median_ci_lo": float(lo), "median_ci_hi": float(hi)}
            if base_med_boot is not None and m != baseline:
                skill = (base_med_boot - boot_med[m]) / base_med_boot * 100.0
                row["skill_vs_cv_pct"] = float(np.median(skill))
                row["skill_ci_lo"] = float(np.nanpercentile(skill, 2.5))
                row["skill_ci_hi"] = float(np.nanpercentile(skill, 97.5))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["lead_days", "model"]).reset_index(drop=True)
