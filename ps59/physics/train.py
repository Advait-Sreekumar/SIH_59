"""M2 driver: `python -m ps59.physics.train`.

QC the real BYU tracks -> build (berg, t0, lead) samples -> for each of the
three leakage-proof split regimes: tune constant-velocity N on train, learn the
climatological-drift field on train, fit the physics coefficients on train, then
score persistence / constant_velocity / climatological_drift / physics on the
held-out TEST set. All predictions, errors, QC counts and fitted coefficients
are cached under artifacts/m2/ so `make eval` regenerates the report offline.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ps59.physics import baselines, dataset, drift
from ps59.physics.qc import QCConfig, clean_tracks
from ps59.eval.metrics import position_errors, summary_table

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "m2"
REGIMES = ("time", "iceberg", "combined")

# Causal-inclusion sensitivity sweep (Decision 2): trailing drift-speed threshold
# x trailing-window length. Default (1.0 km/day, 5 d) is chosen on the train split
# and set in ps59.physics.dataset; the sweep shows the headline is robust to it.
SENS_THRESHOLDS = (0.5, 1.0, 2.0)
SENS_WINDOWS = (3, 5, 7)


def _load_manifest():
    import yaml
    return yaml.safe_load(open(REPO / "config" / "data_manifest.yaml"))


def _load_icebergs(manifest):
    import sys
    if str(REPO / "Code") not in sys.path:
        sys.path.insert(0, str(REPO / "Code"))
    from state_builder.adapters.iceberg import IcebergAdapter
    scope = manifest["scope"]
    berg_dir = Path(manifest["data_root"]) / manifest["icebergs"]["dir"]
    db = IcebergAdapter.load_database(berg_dir, time_start=scope["time_start"],
                                      time_end=scope["time_end"])
    return db["records"]


def _train_domain(clean_df, regime, test_bergs):
    df = clean_df
    if regime in ("iceberg", "combined"):
        df = df[~df["iceberg_id"].isin(test_bergs)]
    if regime in ("time", "combined"):
        yr = pd.to_datetime(df["timestamp"]).dt.year
        df = df[yr.isin(dataset.TRAIN_YEARS)]
    return df


def _sensitivity(samples_all, segments, fitted_combined):
    """Sweep the causal-inclusion (threshold x window) on the combined split.

    Reuses the combined-regime fitted physics params + tuned CV N (we are probing
    how the *inclusion population* moves sample size and the physics-vs-CV gap,
    not re-fitting per combo). Reports n and physics skill vs CV per lead.
    """
    model, params, best_n = fitted_combined
    rows = []
    for thr in SENS_THRESHOLDS:
        for win in SENS_WINDOWS:
            sc = dataset.apply_inclusion(samples_all, segments, thr, win)
            train_c, test_c = dataset.split(sc, "combined")
            if len(train_c) == 0 or len(test_c) == 0:
                continue
            preds = {
                "persistence": baselines.predict_persistence(test_c),
                "constant_velocity": baselines.predict_constant_velocity(test_c, segments, best_n),
                "physics": model.predict(test_c, params),
            }
            errs = []
            for mdl, (plat, plon) in preds.items():
                errs.append(position_errors(mdl, test_c, plat, plon))
            tbl = summary_table(pd.concat(errs, ignore_index=True))
            for _, r in tbl[tbl["model"] == "physics"].iterrows():
                cv = tbl[(tbl["model"] == "constant_velocity") &
                         (tbl["lead_days"] == r["lead_days"])]
                rows.append({
                    "threshold_kmday": thr, "window_days": win,
                    "lead_days": int(r["lead_days"]),
                    "n_train": int(len(train_c)), "n_test": int(len(test_c)),
                    "cv_median_km": float(cv["median_km"].iloc[0]) if len(cv) else float("nan"),
                    "physics_skill_vs_cv_pct": float(r.get("skill_vs_cv_pct", float("nan"))),
                })
    return rows


def main():
    ART.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()

    print("[m2] loading real BYU tracks (2020-2023)...")
    raw = _load_icebergs(manifest)
    clean_df, qc = clean_tracks(raw, QCConfig())
    print(f"[m2] QC: {qc['input']} -> {qc['output']}; removed={qc['removed']}")

    samples_all, segments = dataset.build_samples(clean_df, dataset.DEFAULT_LEADS)
    # Causal grounded/stationary filter (past-only trailing-window drift speed).
    samples = dataset.apply_inclusion(samples_all, segments,
                                      dataset.INCLUDE_THRESHOLD_KMDAY,
                                      dataset.INCLUDE_WINDOW_DAYS)
    grounded = dataset.grounded_bergs(samples_all, segments)
    lead_counts = samples["lead_days"].value_counts().sort_index().to_dict()
    print(f"[m2] samples: {len(samples_all)} built -> {len(samples)} kept "
          f"(causal thr={dataset.INCLUDE_THRESHOLD_KMDAY} km/day, "
          f"win={dataset.INCLUDE_WINDOW_DAYS}d); by lead={lead_counts}; "
          f"grounded bergs (separate set)={len(grounded)}")

    print("[m2] building climatology forcing (GLORYS current + monthly NSIDC SIC)...")
    t0 = time.time()
    forcing = drift.ForcingField.build(manifest, train_years=dataset.TRAIN_YEARS)
    print(f"[m2] forcing built in {time.time()-t0:.1f}s", flush=True)

    all_errors = []
    run = {"qc": qc, "lead_counts": {int(k): int(v) for k, v in lead_counts.items()},
           "n_samples_built": int(len(samples_all)), "n_samples": int(len(samples)),
           "inclusion": {"threshold_kmday": dataset.INCLUDE_THRESHOLD_KMDAY,
                         "window_days": dataset.INCLUDE_WINDOW_DAYS,
                         "n_grounded_bergs": int(len(grounded)),
                         "grounded_berg_ids": grounded},
           "forcing_provenance": forcing.provenance, "regimes": {}}
    fitted = {}  # regime -> (model, params, best_n) for the sensitivity reuse

    for regime in REGIMES:
        train, test = dataset.split(samples, regime)
        dataset.assert_no_leakage(train, test, regime)
        if len(train) == 0 or len(test) == 0:
            print(f"[m2] regime {regime}: empty split (train={len(train)}, test={len(test)}) - skipped")
            continue
        test_bergs = dataset.berg_test_set(samples["iceberg_id"])

        # tune / fit on TRAIN only
        ts = time.time()
        best_n = baselines.tune_constant_velocity_n(train, segments)
        clim = baselines.build_drift_climatology(_train_domain(clean_df, regime, test_bergs))
        model = drift.DriftModel(forcing)
        params = model.fit(train)
        print(f"[m2] {regime}: tune+fit done in {time.time()-ts:.1f}s", flush=True)
        fitted[regime] = (model, params, best_n)

        preds = {
            "persistence": baselines.predict_persistence(test),
            "constant_velocity": baselines.predict_constant_velocity(test, segments, best_n),
            "climatological_drift": baselines.predict_climatological_drift(test, clim),
            "physics": model.predict(test, params),
        }
        for mdl, (plat, plon) in preds.items():
            err = position_errors(mdl, test, plat, plon)
            err["regime"] = regime
            all_errors.append(err)

        run["regimes"][regime] = {
            "n_train": int(len(train)), "n_test": int(len(test)),
            "n_test_bergs": int(test["iceberg_id"].nunique()),
            "cv_best_n_days": int(best_n),
            "physics_params": model.params.__dict__,
            "physics_fit": model.fit_result,
        }
        print(f"[m2] {regime}: train={len(train)} test={len(test)} "
              f"cvN={best_n} physics={model.params.__dict__}")

    errors = pd.concat(all_errors, ignore_index=True)
    errors.to_csv(ART / "errors.csv", index=False)

    # summary tables per regime
    summaries = {}
    for regime in errors["regime"].unique():
        tbl = summary_table(errors[errors["regime"] == regime])
        tbl.to_csv(ART / f"summary_{regime}.csv", index=False)
        summaries[regime] = tbl.to_dict(orient="records")
    run["summaries"] = summaries

    if "combined" in fitted:
        print("[m2] running causal-inclusion sensitivity sweep (combined split)...", flush=True)
        ts = time.time()
        run["sensitivity"] = _sensitivity(samples_all, segments, fitted["combined"])
        print(f"[m2] sensitivity sweep done in {time.time()-ts:.1f}s", flush=True)

    with open(ART / "run.json", "w") as f:
        json.dump(run, f, indent=2, default=str)
    print(f"[m2] wrote {ART/'errors.csv'}, summary_*.csv, run.json")
    print("[m2] now run `make eval` to regenerate reports/m2_baselines.md")


if __name__ == "__main__":
    main()
