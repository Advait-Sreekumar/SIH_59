"""Residual model: predict the (dE, dN) km correction to the constant-velocity
forecast, learned per lead time. Kept deliberately small — ridge first, gradient
boosting only if it clearly earns its place on grouped-by-berg CV.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ps59.geo import destination, enu_step_km, geodesic_km
from ps59.physics.baselines import predict_constant_velocity


# --------------------------- CV base + residual ---------------------------- #
def cv_forecast(samples: pd.DataFrame, segments, best_n: int
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Constant-velocity forecast lat/lon for each sample (the residual base)."""
    return predict_constant_velocity(samples, segments, best_n)


def residual_target(cv_lat, cv_lon, samples: pd.DataFrame
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """ENU displacement (km) from the CV forecast to the true target position."""
    return enu_step_km(cv_lat, cv_lon, samples["target_lat"].to_numpy(float),
                       samples["target_lon"].to_numpy(float))


def apply_residual(cv_lat, cv_lon, dE, dN) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a predicted (dE, dN) km correction to the CV forecast position."""
    return destination(cv_lat, cv_lon, dE, dN)


# ------------------------------ estimators --------------------------------- #
def _make_estimator(model_type: str, params: dict):
    """Return a fresh multi-output (dE, dN) estimator for one lead."""
    if model_type == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=params.get("alpha", 1.0), random_state=None)
    if model_type == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        base = HistGradientBoostingRegressor(
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", None),
            max_iter=params.get("max_iter", 200),
            l2_regularization=params.get("l2", 0.0),
            random_state=59)
        return MultiOutputRegressor(base)
    raise ValueError(f"unknown model_type {model_type!r}")


@dataclass
class ResidualModel:
    """Per-lead residual regressor with a shared median-impute + standardise front
    end (both fit on training rows only)."""
    model_type: str = "ridge"
    params: dict = field(default_factory=dict)
    _pre: object = None
    _by_lead: Dict[int, object] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame, leads: np.ndarray, dE: np.ndarray, dN: np.ndarray):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        self.feature_names = list(X.columns)
        self._pre = Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())])
        Xt = self._pre.fit_transform(X.to_numpy(float))
        leads = np.asarray(leads)
        Y = np.column_stack([dE, dN])
        self._by_lead = {}
        for L in np.unique(leads):
            m = leads == L
            est = _make_estimator(self.model_type, self.params)
            est.fit(Xt[m], Y[m])
            self._by_lead[int(L)] = est
        return self

    def predict(self, X: pd.DataFrame, leads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xt = self._pre.transform(X.to_numpy(float))
        leads = np.asarray(leads)
        dE = np.zeros(len(X)); dN = np.zeros(len(X))
        for L, est in self._by_lead.items():
            m = leads == L
            if not m.any():
                continue
            pred = est.predict(Xt[m])
            dE[m], dN[m] = pred[:, 0], pred[:, 1]
        return dE, dN


# ----------------------- grouped-by-berg model choice ---------------------- #
def _fold_error(model_type, params, Xtr, ltr, dEtr, dNtr,
                Xva, lva, cv_lat_va, cv_lon_va, tlat_va, tlon_va) -> float:
    mdl = ResidualModel(model_type, params).fit(Xtr, ltr, dEtr, dNtr)
    dE, dN = mdl.predict(Xva, lva)
    plat, plon = apply_residual(cv_lat_va, cv_lon_va, dE, dN)
    return float(np.median(geodesic_km(plat, plon, tlat_va, tlon_va)))


def select_model(X: pd.DataFrame, leads, dE, dN, groups,
                 cv_lat, cv_lon, tlat, tlon, candidates: List[Tuple[str, dict]],
                 n_splits: int = 4, prefer_simple_margin: float = 0.02,
                 seed: int = 59) -> dict:
    """GroupKFold (by iceberg) CV over candidate configs, on the *proper-train*
    only. Returns the selected config, all CV scores, and the simplest-that-wins
    decision. Metric = median CV+ML geodesic error, averaged over folds.
    """
    from sklearn.model_selection import GroupKFold
    X = X.reset_index(drop=True)
    leads = np.asarray(leads); dE = np.asarray(dE); dN = np.asarray(dN)
    groups = np.asarray(groups)
    cv_lat = np.asarray(cv_lat); cv_lon = np.asarray(cv_lon)
    tlat = np.asarray(tlat); tlon = np.asarray(tlon)
    n_splits = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    scored = []
    for model_type, params in candidates:
        errs = []
        for tr, va in gkf.split(X, leads, groups):
            errs.append(_fold_error(
                model_type, params,
                X.iloc[tr], leads[tr], dE[tr], dN[tr],
                X.iloc[va], leads[va], cv_lat[va], cv_lon[va], tlat[va], tlon[va]))
        scored.append({"model_type": model_type, "params": params,
                       "cv_median_km": float(np.mean(errs)),
                       "cv_folds_km": [round(e, 3) for e in errs]})

    scored.sort(key=lambda d: d["cv_median_km"])
    best = scored[0]
    # simplest-that-wins: prefer ridge unless a more complex model beats the best
    # ridge by more than prefer_simple_margin (relative).
    ridge = min((s for s in scored if s["model_type"] == "ridge"),
                key=lambda d: d["cv_median_km"], default=None)
    chosen = best
    if ridge is not None and best["model_type"] != "ridge":
        rel = (ridge["cv_median_km"] - best["cv_median_km"]) / ridge["cv_median_km"]
        if rel < prefer_simple_margin:
            chosen = ridge
    return {"chosen": {"model_type": chosen["model_type"], "params": chosen["params"]},
            "chosen_cv_median_km": chosen["cv_median_km"],
            "all_scores": scored, "n_splits": n_splits}
