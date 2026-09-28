"""M3 driver: `python -m ps59.ml.train` (Makefile: `make ml`).

Learns a residual correction to the constant-velocity forecast, selects the
simplest model that wins by grouped-by-berg CV (ridge vs gradient boosting),
scores CV+ML vs the M2 baselines on all three leakage-proof splits, calibrates
split-conformal uncertainty on a berg-disjoint calibration set, ablates feature
groups, and writes artifacts/m3/ + reports/m3_ml_residual.md + the calibration
plot. Everything is regenerated from the raw data; no numbers are hand-entered.

Three-way berg-disjoint partition (headline combined split):
  test bergs        - 30% hash (seed 59), origin years 2022-2023
  calibration bergs - 25% hash (seed 159) of the remaining train bergs
  proper-train      - the rest; physics fit, CV tuning, feature scaling and the
                      ML fit + hyper-parameter CV all live here only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ps59.physics import baselines, dataset, drift
from ps59.physics.qc import QCConfig, clean_tracks
from ps59.physics.train import _load_manifest, _load_icebergs
from ps59.features.ml_features import StateStatics, build_features
from ps59.eval.metrics import position_errors, summary_table
from ps59.geo import geodesic_km
from ps59.ml import conformal
from ps59.ml.model import (ResidualModel, apply_residual, cv_forecast,
                           residual_target, select_model)
from ps59.ml.forecast_map import to_forecast

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "m3"
REPORTS = REPO / "reports"
REGIMES = ("time", "iceberg", "combined")
HEADLINE = "combined"

CAL_SEED = 159      # independent hash for the calibration-berg partition
CAL_PCT = 25
CC_FOLDS = 6        # berg-disjoint folds for deployed cross-conformal calibration
CC_SEED = 59

CANDIDATES = [
    ("ridge", {"alpha": 0.1}),
    ("ridge", {"alpha": 1.0}),
    ("ridge", {"alpha": 10.0}),
    ("ridge", {"alpha": 100.0}),
    ("gbm", {"learning_rate": 0.1, "max_depth": 3, "max_iter": 300, "l2": 0.0}),
    ("gbm", {"learning_rate": 0.05, "max_depth": None, "max_iter": 400, "l2": 1.0}),
]

FEATURE_GROUPS = {
    "own_velocity": ["recent_vE_kmday", "recent_vN_kmday",
                     "recent_speed_kmday", "recent_heading_rad"],
    "physics": ["phys_dE_km", "phys_dN_km"],
    "sic": ["sic_at_berg"],
    "coast_bathymetry": ["dist_coast_km", "bathymetry_m"],
    "season": ["sin_doy", "cos_doy"],
    "size": ["size_km2"],
}


def _load_statics():
    """StateStatics from the cached canonical State (dist-to-coast + bathymetry).
    Returns None if no State file is present (features then fall back to NaN)."""
    files = sorted((REPO / "artifacts" / "state").glob("state_*.nc"))
    if not files:
        return None
    try:
        import xarray as xr
        ds = xr.open_dataset(files[0])
        return StateStatics.from_state(ds)
    except Exception as e:  # noqa: BLE001 - statics are optional
        print(f"[m3] statics unavailable ({e}); dist_coast/bathymetry -> NaN")
        return None


def _calibration_bergs(train_bergs) -> set:
    """Berg-disjoint calibration partition carved from the training bergs."""
    return {b for b in set(train_bergs)
            if dataset._berg_is_test(b, CAL_SEED, CAL_PCT)}


def _target_ll(df):
    return df["target_lat"].to_numpy(float), df["target_lon"].to_numpy(float)


def _median_skill_vs_cv(err_model, err_cv):
    """Overall (all leads pooled) median-error skill of a model vs CV, in %."""
    m, c = float(np.median(err_model)), float(np.median(err_cv))
    return 100.0 * (c - m) / c if c > 0 else float("nan")


def _fit_predict_err(chosen, Xp, leads_p, dEp, dNp, Xt, leads_t,
                     cvt_lat, cvt_lon, ttlat, ttlon):
    mdl = ResidualModel(**chosen).fit(Xp, leads_p, dEp, dNp)
    dE, dN = mdl.predict(Xt, leads_t)
    plat, plon = apply_residual(cvt_lat, cvt_lon, dE, dN)
    return geodesic_km(plat, plon, ttlat, ttlon)


def _ablation(chosen, Xp, leads_p, dEp, dNp, Xt, leads_t,
              cvt_lat, cvt_lon, ttlat, ttlon, err_cv):
    """Leave-one-feature-group-out on the headline split. Reports each group's
    skill contribution = (full skill) - (skill with that group zeroed)."""
    full_err = _fit_predict_err(chosen, Xp, leads_p, dEp, dNp, Xt, leads_t,
                                cvt_lat, cvt_lon, ttlat, ttlon)
    full_skill = _median_skill_vs_cv(full_err, err_cv)
    rows = [{"ablation": "full_model", "median_km": float(np.median(full_err)),
             "skill_vs_cv_pct": full_skill, "contribution_pct": 0.0}]
    for group, cols in FEATURE_GROUPS.items():
        Xp2, Xt2 = Xp.copy(), Xt.copy()
        present = [c for c in cols if c in Xp2.columns]
        Xp2[present] = 0.0
        Xt2[present] = 0.0
        err = _fit_predict_err(chosen, Xp2, leads_p, dEp, dNp, Xt2, leads_t,
                               cvt_lat, cvt_lon, ttlat, ttlon)
        sk = _median_skill_vs_cv(err, err_cv)
        rows.append({"ablation": f"drop_{group}", "median_km": float(np.median(err)),
                     "skill_vs_cv_pct": sk, "contribution_pct": full_skill - sk})
    return rows


def _sample_forecast(test, mlat, mlon, sigma_by_lead):
    """Build one IcebergForecast from the test berg with the most leads, as a
    contract-mapping demo. Skips points north of -40 (contract lat bound)."""
    tb = test.copy()
    tb["mlat"] = mlat; tb["mlon"] = mlon
    # pick a berg+origin with a full set of leads and all points south of -40
    for (berg, otime), g in tb.groupby(["iceberg_id", "origin_time"], sort=False):
        g = g.sort_values("lead_days")
        if (g["mlat"] <= -40).all() and len(g) >= 3:
            per_lead = [{"lead_days": int(r.lead_days), "time": pd.Timestamp(r.target_time),
                         "lat": float(r.mlat), "lon": float(r.mlon)} for r in g.itertuples()]
            fc = to_forecast(berg, pd.Timestamp(otime), float(g.iloc[0].origin_lat),
                             float(g.iloc[0].origin_lon), per_lead,
                             size_km2=float(g.iloc[0].origin_size)
                             if pd.notna(g.iloc[0].origin_size) else None,
                             sigma_by_lead=sigma_by_lead)
            return json.loads(fc.model_dump_json())
    return None


def _run_regime(regime, samples, segments, forcing, statics, do_conformal):
    """Fit physics + residual model on the proper-train, score CV+ML vs baselines
    on the held-out test. For the headline regime a berg-disjoint 25% calibration
    split is carved from train for split-conformal (never touches proper-train)."""
    train, test = dataset.split(samples, regime)
    dataset.assert_no_leakage(train, test, regime)
    if len(train) == 0 or len(test) == 0:
        return None

    if do_conformal:  # berg-disjoint calibration carved from train bergs only
        cal_bergs = _calibration_bergs(train["iceberg_id"])
        proper = train[~train["iceberg_id"].isin(cal_bergs)].reset_index(drop=True)
        calib = train[train["iceberg_id"].isin(cal_bergs)].reset_index(drop=True)
    else:
        cal_bergs, proper, calib = set(), train, None

    # physics + CV tuned on the proper-train ONLY
    model = drift.DriftModel(forcing)
    params = model.fit(proper)
    best_n = baselines.tune_constant_velocity_n(proper, segments)

    Xp = build_features(proper, segments, forcing, statics, model)[0]
    Xt = build_features(test, segments, forcing, statics, model)[0]
    cvp_lat, cvp_lon = cv_forecast(proper, segments, best_n)
    dEp, dNp = residual_target(cvp_lat, cvp_lon, proper)
    leads_p = proper["lead_days"].to_numpy(int)

    # hyper-parameter choice: GroupKFold by berg on the proper-train only
    sel = select_model(Xp, leads_p, dEp, dNp, proper["iceberg_id"].to_numpy(),
                       cvp_lat, cvp_lon, proper["target_lat"].to_numpy(float),
                       proper["target_lon"].to_numpy(float), CANDIDATES)
    chosen = sel["chosen"]

    mdl = ResidualModel(**chosen).fit(Xp, leads_p, dEp, dNp)
    cvt_lat, cvt_lon = cv_forecast(test, segments, best_n)
    leads_t = test["lead_days"].to_numpy(int)
    dE, dN = mdl.predict(Xt, leads_t)
    mlat, mlon = apply_residual(cvt_lat, cvt_lon, dE, dN)
    ttlat, ttlon = _target_ll(test)

    preds = [("persistence", baselines.predict_persistence(test)),
             ("constant_velocity", (cvt_lat, cvt_lon)),
             ("physics", model.predict(test, params)),
             ("cv+ml", (mlat, mlon))]
    errs = []
    for name, (plat, plon) in preds:
        e = position_errors(name, test, plat, plon)
        e["regime"] = regime
        errs.append(e)

    res = {"regime": regime, "errors": errs, "selection": sel, "chosen": chosen,
           "n_proper": int(len(proper)), "n_calib": int(0 if calib is None else len(calib)),
           "n_test": int(len(test)), "cv_best_n": int(best_n),
           "physics_params": model.params.__dict__}

    if do_conformal:
        Xc = build_features(calib, segments, forcing, statics, model)[0]
        cvc_lat, cvc_lon = cv_forecast(calib, segments, best_n)
        leads_c = calib["lead_days"].to_numpy(int)
        dEc, dNc = mdl.predict(Xc, leads_c)
        clat, clon = apply_residual(cvc_lat, cvc_lon, dEc, dNc)
        cal_err = geodesic_km(clat, clon, *_target_ll(calib))
        test_err = geodesic_km(mlat, mlon, ttlat, ttlon)
        test_bergs = test["iceberg_id"].to_numpy()

        # BEFORE (naive split-conformal): calibrate on the earlier-year train-carved
        # bergs. Exchangeability with the later-year test bergs is broken by design,
        # so this is expected to be biased — kept only to document the recalibration.
        radii = conformal.conformal_radii(cal_err, leads_c)
        res["coverage_naive"] = conformal.coverage(test_err, leads_t, radii)
        res["curve_naive"] = conformal.calibration_curve(cal_err, leads_c,
                                                         test_err, leads_t)

        # AFTER (deployed): berg-disjoint K-fold cross-conformal over the test-era
        # bergs. Every test berg is scored against a radius calibrated on the other
        # folds' bergs (model never trained on any of them), removing the temporal
        # bias and averaging out the small-berg-count variance.
        cc = conformal.cross_conformal(test_err, leads_t, test_bergs,
                                       k_folds=CC_FOLDS, seed=CC_SEED)
        res["coverage"] = cc["coverage"]
        res["curve"] = conformal.cross_conformal_curve(test_err, leads_t, test_bergs,
                                                       k_folds=CC_FOLDS, seed=CC_SEED)
        res["sigma"] = conformal.cross_conformal_sigma(test_err, leads_t, test_bergs,
                                                       k_folds=CC_FOLDS, seed=CC_SEED)
        res["cc_folds"] = CC_FOLDS
        res["n_test_bergs"] = int(len(set(test_bergs)))
        res["ablation"] = _ablation(chosen, Xp, leads_p, dEp, dNp, Xt, leads_t,
                                    cvt_lat, cvt_lon, ttlat, ttlon,
                                    geodesic_km(cvt_lat, cvt_lon, ttlat, ttlon))
        res["sample"] = _sample_forecast(test, mlat, mlon, res["sigma"])
        res["n_calib_bergs"] = int(len(cal_bergs))
    return res


def main():
    ART.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()

    print("[m3] loading real BYU tracks (2020-2023)...")
    raw = _load_icebergs(manifest)
    clean_df, qc = clean_tracks(raw, QCConfig())
    samples_all, segments = dataset.build_samples(clean_df, dataset.DEFAULT_LEADS)
    samples = dataset.apply_inclusion(samples_all, segments,
                                      dataset.INCLUDE_THRESHOLD_KMDAY,
                                      dataset.INCLUDE_WINDOW_DAYS)
    grounded = dataset.grounded_bergs(samples_all, segments)
    print(f"[m3] samples: {len(samples_all)} built -> {len(samples)} kept "
          f"(thr={dataset.INCLUDE_THRESHOLD_KMDAY}, win={dataset.INCLUDE_WINDOW_DAYS}d); "
          f"grounded bergs (separate)={len(grounded)}")

    statics = _load_statics()
    print("[m3] building climatology forcing (GLORYS current + monthly NSIDC SIC)...")
    t0 = time.time()
    forcing = drift.ForcingField.build(manifest, train_years=dataset.TRAIN_YEARS)
    print(f"[m3] forcing built in {time.time()-t0:.1f}s", flush=True)

    # Causal-inclusion sensitivity: sample count kept as the trailing-speed threshold
    # and window vary. The default (1.0 km/day, 5 d) is chosen on the train split; this
    # table documents that the kept-sample count moves smoothly with the filter (the
    # physics-vs-CV skill sweep over the same grid lives in reports/m2_baselines.md).
    sweep = []
    for win in (3, 5, 7):
        for thr in (0.5, 1.0, 2.0):
            kept = dataset.apply_inclusion(samples_all, segments, thr, win)
            gnd = dataset.grounded_bergs(samples_all, segments, window_days=win)
            sweep.append({"window_days": win, "threshold_kmday": thr,
                          "n_kept": int(len(kept)), "n_grounded_bergs": int(len(gnd)),
                          "is_default": (win == dataset.INCLUDE_WINDOW_DAYS
                                         and thr == dataset.INCLUDE_THRESHOLD_KMDAY)})
    pd.DataFrame(sweep).to_csv(ART / "inclusion_sensitivity.csv", index=False)
    print(f"[m3] inclusion sensitivity sweep written ({len(sweep)} configs)", flush=True)

    run = {"n_samples_built": int(len(samples_all)), "n_samples": int(len(samples)),
           "inclusion": {"threshold_kmday": dataset.INCLUDE_THRESHOLD_KMDAY,
                         "window_days": dataset.INCLUDE_WINDOW_DAYS,
                         "n_grounded_bergs": int(len(grounded))},
           "calibration": {"seed": CAL_SEED, "pct": CAL_PCT},
           "forcing_provenance": forcing.provenance, "candidates": CANDIDATES,
           "regimes": {}}
    all_errors, selections, headline = [], {}, None

    for regime in REGIMES:
        ts = time.time()
        res = _run_regime(regime, samples, segments, forcing, statics,
                          do_conformal=(regime == HEADLINE))
        if res is None:
            print(f"[m3] {regime}: empty split - skipped", flush=True)
            continue
        all_errors.extend(res["errors"])
        selections[regime] = res["selection"]
        run["regimes"][regime] = {k: res[k] for k in
                                  ("n_proper", "n_calib", "n_test", "cv_best_n",
                                   "physics_params", "chosen")}
        if regime == HEADLINE:
            headline = res
            run["regimes"][regime]["n_calib_bergs"] = res["n_calib_bergs"]
        print(f"[m3] {regime}: chosen={res['chosen']} cvN={res['cv_best_n']} "
              f"in {time.time()-ts:.1f}s", flush=True)

    errors = pd.concat(all_errors, ignore_index=True)
    errors.to_csv(ART / "errors.csv", index=False)
    summaries = {}
    for regime in errors["regime"].unique():
        tbl = summary_table(errors[errors["regime"] == regime])
        tbl.to_csv(ART / f"summary_{regime}.csv", index=False)
        summaries[regime] = tbl.to_dict(orient="records")
    run["summaries"] = summaries

    # headline conformal + ablation artifacts
    covdf = pd.DataFrame(headline["coverage"])            # deployed cross-conformal
    covdf.to_csv(ART / "coverage.csv", index=False)
    pd.DataFrame(headline["coverage_naive"]).to_csv(ART / "coverage_naive.csv", index=False)
    pd.DataFrame(headline["ablation"]).to_csv(ART / "ablation.csv", index=False)
    mean_radius = {float(q): float(covdf[covdf["nominal"] == q]["radius_km"].mean())
                   for q in conformal.DEFAULT_LEVELS}
    with open(ART / "calibration.json", "w") as f:
        json.dump({"curve": headline["curve"], "curve_naive": headline["curve_naive"],
                   "mean_radius_km": mean_radius, "sigma_by_lead": headline["sigma"],
                   "levels": list(conformal.DEFAULT_LEVELS),
                   "cc_folds": headline["cc_folds"],
                   "n_test_bergs": headline["n_test_bergs"]},
                  f, indent=2, default=str)
    with open(ART / "model_selection.json", "w") as f:
        json.dump(selections, f, indent=2, default=str)
    with open(ART / "sample_forecast.json", "w") as f:
        json.dump(headline["sample"], f, indent=2, default=str)
    with open(ART / "run.json", "w") as f:
        json.dump(run, f, indent=2, default=str)
    print(f"[m3] wrote {ART}/errors.csv, summary_*.csv, coverage.csv, "
          f"ablation.csv, calibration.json, model_selection.json, "
          f"sample_forecast.json, run.json")
    print("[m3] regenerating reports/m3_ml_residual.md ...", flush=True)
    from ps59.ml import report
    report.main()


if __name__ == "__main__":
    main()


