"""M3 unit tests: residual model, split-conformal coverage, and the
IcebergForecast contract mapping. All synthetic — no data files needed."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from ps59.geo import destination, enu_step_km, geodesic_km
from ps59.ml import conformal
from ps59.ml.forecast_map import to_forecast
from ps59.ml.model import (ResidualModel, apply_residual, residual_target,
                           select_model)


def test_residual_target_apply_roundtrip():
    """apply_residual(cv, residual_target(cv, target)) == target."""
    cv_lat = np.array([-65.0, -60.0, -70.0])
    cv_lon = np.array([-45.0, 10.0, 100.0])
    samples = pd.DataFrame({"target_lat": [-65.2, -60.1, -69.7],
                            "target_lon": [-45.1, 10.2, 100.3]})
    dE, dN = residual_target(cv_lat, cv_lon, samples)
    plat, plon = apply_residual(cv_lat, cv_lon, dE, dN)
    assert geodesic_km(plat, plon, samples["target_lat"].to_numpy(),
                       samples["target_lon"].to_numpy()).max() < 1e-3


def test_residual_model_learns_constant_shift_per_lead():
    """A constant (dE, dN) per lead must be recovered by the per-lead model."""
    rng = np.random.default_rng(59)
    n = 400
    leads = rng.choice([1, 3], size=n)
    X = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n)})
    dE = np.where(leads == 1, 2.0, -5.0)
    dN = np.where(leads == 1, 1.0, 3.0)
    mdl = ResidualModel("ridge", {"alpha": 1e-6}).fit(X, leads, dE, dN)
    pE, pN = mdl.predict(X, leads)
    assert np.allclose(pE, dE, atol=0.2)
    assert np.allclose(pN, dN, atol=0.2)


def test_residual_model_unseen_lead_is_zero():
    """A lead absent from training gets no correction (residual = 0), never a crash."""
    X = pd.DataFrame({"f0": np.arange(10.0), "f1": np.arange(10.0)})
    leads = np.ones(10, int)
    mdl = ResidualModel("ridge", {"alpha": 1.0}).fit(X, leads, np.ones(10), np.ones(10))
    pE, pN = mdl.predict(X, np.full(10, 7))  # lead 7 never trained
    assert np.all(pE == 0) and np.all(pN == 0)


def test_select_model_prefers_ridge_when_gbm_not_clearly_better():
    """On a linear residual, ridge should win or be kept by the simplicity margin."""
    rng = np.random.default_rng(59)
    n = 600
    groups = rng.integers(0, 8, size=n)          # 8 bergs
    leads = rng.choice([1, 3], size=n)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    dE = 1.5 * X["a"].to_numpy() + 0.3
    dN = -0.7 * X["b"].to_numpy()
    cv_lat = np.full(n, -65.0); cv_lon = np.full(n, -45.0)
    tlat, tlon = destination(cv_lat, cv_lon, dE, dN)
    out = select_model(X, leads, dE, dN, groups, cv_lat, cv_lon, tlat, tlon,
                       candidates=[("ridge", {"alpha": 1.0}),
                                   ("gbm", {"learning_rate": 0.1, "max_depth": 3,
                                            "max_iter": 50, "l2": 0.0})],
                       n_splits=3)
    assert out["chosen"]["model_type"] == "ridge"
    assert out["n_splits"] == 3


def test_conformal_radius_matches_finite_sample_formula():
    scores = np.array([1.0, 2.0, 3.0, 4.0])  # n=4
    # q=0.8 -> k = ceil((4+1)*0.8) = ceil(4.0) = 4 -> s[3] = 4.0
    assert conformal.radius_at(scores, 0.8) == 4.0
    # q=0.5 -> k = ceil(5*0.5) = 3 -> s[2] = 3.0
    assert conformal.radius_at(scores, 0.5) == 3.0
    # q so large k>n -> falls back to max
    assert conformal.radius_at(scores, 0.99) == 4.0


def test_conformal_radius_monotone_in_level():
    rng = np.random.default_rng(59)
    s = rng.exponential(size=500)
    rs = [conformal.radius_at(s, q) for q in (0.5, 0.8, 0.9)]
    assert rs[0] <= rs[1] <= rs[2]


def test_conformal_coverage_is_near_nominal():
    """Split-conformal on exchangeable data must give ~nominal marginal coverage."""
    rng = np.random.default_rng(59)
    lead = np.ones(4000, int)
    cal = rng.exponential(scale=3.0, size=4000)
    test = rng.exponential(scale=3.0, size=4000)
    radii = conformal.conformal_radii(cal, lead, levels=(0.5, 0.8, 0.9))
    cov = conformal.coverage(test, lead, radii, levels=(0.5, 0.8, 0.9))
    for row in cov:
        assert abs(row["empirical_coverage"] - row["nominal"]) < 0.05


def test_cross_conformal_folds_are_berg_disjoint_and_complete():
    """K berg-folds must partition the bergs: disjoint and covering every berg once."""
    bergs = np.array([f"b{i}" for i in range(20)])
    folds = conformal._berg_folds(bergs, k_folds=6, seed=59)
    union = set().union(*folds)
    assert union == set(bergs)                      # every berg assigned
    assert sum(len(f) for f in folds) == len(set(bergs))  # no berg in two folds


def test_cross_conformal_near_nominal_on_exchangeable_multi_berg():
    """On exchangeable, berg-structured data the out-of-fold cross-conformal
    coverage is ~nominal even though each berg is calibrated on the others."""
    rng = np.random.default_rng(59)
    n_bergs, per = 24, 250
    bergs = np.repeat([f"b{i}" for i in range(n_bergs)], per)
    leads = np.ones(n_bergs * per, int)
    err = rng.exponential(scale=4.0, size=n_bergs * per)  # exchangeable across bergs
    cc = conformal.cross_conformal(err, leads, bergs, levels=(0.5, 0.8, 0.9),
                                   k_folds=6, seed=59)
    for row in cc["coverage"]:
        assert abs(row["empirical_coverage"] - row["nominal"]) < 0.05
        assert row["radius_km"] > 0


def test_cross_conformal_deployed_radius_monotone_in_level():
    rng = np.random.default_rng(59)
    bergs = np.repeat([f"b{i}" for i in range(18)], 200)
    leads = np.ones(18 * 200, int)
    err = rng.exponential(scale=5.0, size=18 * 200)
    cc = conformal.cross_conformal(err, leads, bergs, levels=(0.5, 0.8, 0.9),
                                   k_folds=6, seed=59)
    r = cc["radii"][1]
    assert r[0.5] <= r[0.8] <= r[0.9]


def test_to_forecast_maps_sigma_and_sorts_leads():
    t0 = datetime(2022, 1, 1, tzinfo=timezone.utc)
    per_lead = [  # deliberately out of order
        {"lead_days": 3, "time": t0, "lat": -65.3, "lon": -45.3},
        {"lead_days": 1, "time": t0, "lat": -65.1, "lon": -45.1},
    ]
    fc = to_forecast("a23a", t0, -65.0, -45.0, per_lead,
                     sigma_by_lead={1: 5.0, 3: 12.0})
    assert fc.uncertainty_method == "conformal"
    assert [p.lead_time_h for p in fc.track] == [24.0, 72.0]  # sorted, in hours
    p1 = fc.track[0]
    assert p1.sigma_km == p1.sigma_along_km == p1.sigma_cross_km == 5.0
    assert fc.track[1].sigma_km == 12.0

