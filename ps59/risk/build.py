"""M4 driver: `python -m ps59.risk.build` (Makefile: `make risk`).

Builds a time-indexed, fully explainable navigation risk map on the canonical
grid from three traceable hazard layers (iceberg-encounter Monte-Carlo,
sea-ice-from-SIC, static grounding), combines them by the YAML-configured
weighted sum, and validates it with a berg-disjoint leakage-free hindcast. All
outputs land in artifacts/risk/ and reports/m4_risk.md; nothing is hand-entered.

Leakage discipline: CV+ML is fit on the berg-disjoint TRAIN set only. The map is
built from the HELD-OUT test bergs' out-of-sample forecasts (origin = the cached
State time), and the hindcast scores only those held-out bergs' true positions.
The single cached State week is 2020-07 (a train *year*), so the hold-out is
berg-disjoint rather than also later-year — stated plainly in the report.
"""
from __future__ import annotations

import json
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

from ps59.physics import baselines, dataset, drift
from ps59.physics.qc import QCConfig, clean_tracks
from ps59.physics.train import _load_manifest, _load_icebergs
from ps59.features.ml_features import StateStatics, build_features
from ps59.geo import geodesic_km
from ps59.ml import conformal
from ps59.ml.model import ResidualModel, apply_residual, cv_forecast, residual_target, select_model
from ps59.ml.train import CANDIDATES
from ps59.contracts.state import GridSpec
from ps59.risk import layers as L
from ps59.risk import combine as C
from ps59.risk.hindcast import hindcast_discrimination

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "risk"
REPORTS = REPO / "reports"
STATE_DIR = REPO / "artifacts" / "state"


def _load_cfg() -> dict:
    import yaml
    return yaml.safe_load(open(REPO / "config" / "risk.yaml"))


def _load_state():
    files = sorted(STATE_DIR.glob("state_*.nc"))
    if not files:
        raise FileNotFoundError("no cached State in artifacts/state/ — run `make build-state`")
    import xarray as xr
    return xr.open_dataset(files[0]), files[0].name


def _forecast(samples, segments, best_n, mdl, forcing, statics, drift_model):
    """CV+ML forecast lat/lon for each sample row."""
    X = build_features(samples, segments, forcing, statics, drift_model)[0]
    cvlat, cvlon = cv_forecast(samples, segments, best_n)
    dE, dN = mdl.predict(X, samples["lead_days"].to_numpy(int))
    return apply_residual(cvlat, cvlon, dE, dN)


def _eval_bergs_at_t0(test, t0):
    """Held-out test samples whose origin fix is at the map's origin time (widen to
    +/-1 day only if the exact day is too sparse). Returns (eval_samples, window_note)."""
    o = pd.to_datetime(test["origin_time"])
    if o.dt.tz is not None:                          # berg fixes are tz-aware UTC;
        o = o.dt.tz_localize(None)                   # State t0 is tz-naive -> align
    o = o.dt.normalize()
    exact = test[o == t0.normalize()]
    if exact["iceberg_id"].nunique() >= 5:
        return exact.reset_index(drop=True), "origin == t0"
    near = test[(o >= t0.normalize() - pd.Timedelta(days=1)) &
                (o <= t0.normalize() + pd.Timedelta(days=1))]
    return near.reset_index(drop=True), "origin within t0 +/- 1 day (t0 alone too sparse)"


def _build_maps(cfg, ds, grid, t0, state_days, n_state, test, segments, best_n,
                mdl, forcing, statics, dmodel, sigma_by_lead, sel, state_name):
    leads = list(cfg["leads_days"])
    weights = {k: float(v["weight"]) for k, v in cfg["layers"].items()}
    conf_cfg = cfg["confidence"]
    mc = cfg["monte_carlo"]

    eval_s, window_note = _eval_bergs_at_t0(test, t0)
    print(f"[m4] encounter/hindcast bergs: {eval_s['iceberg_id'].nunique()} "
          f"held-out bergs active at t0 ({window_note})")

    # CV+ML forecast for the held-out bergs from t0 (used both for the displayed
    # map and, against their true targets, for the hindcast).
    if len(eval_s):
        elat, elon = _forecast(eval_s, segments, best_n, mdl, forcing, statics, dmodel)
    else:
        elat = elon = np.array([])
    eval_s = eval_s.copy()
    eval_s["fc_lat"] = elat
    eval_s["fc_lon"] = elon

    # origin positions per berg (for lead 0, known exactly)
    origins = (eval_s.sort_values("lead_days")
               .groupby("iceberg_id", as_index=False)
               .agg(origin_lat=("origin_lat", "first"),
                    origin_lon=("origin_lon", "first")))

    static_lr = L.static_layer(ds["land_mask"].values, ds["bathymetry"].values,
                               cfg["layers"]["static"]["shallow_water_m"],
                               cfg["layers"]["static"]["deep_water_m"],
                               cfg["layers"]["static"]["base_confidence"])

    si = cfg["layers"]["sea_ice"]; ie = cfg["layers"]["iceberg_encounter"]
    risk_by_lead, dominant_by_lead, conf_by_lead = {}, {}, {}
    layer_stacks, provenance_by_lead = {}, {}
    layer_names = ["iceberg_encounter", "sea_ice", "static"]

    for Ld in leads:
        # sea-ice at the matching State day (clamp past the window, flag it)
        idx = min(int(Ld), n_state - 1)
        clamped = int(Ld) > n_state - 1
        sic = ds["sic"].values[idx]
        valid_sic = ds["valid_sic"].values[idx].astype(bool)
        sea = L.sea_ice_layer(sic, valid_sic, si["sic_low"], si["sic_high"],
                              si["base_confidence"], clamped, conf_cfg["clamp_penalty"])

        # encounter forecasts for this lead
        if int(Ld) == 0:
            fcs = [{"berg_id": r.iceberg_id, "lat": float(r.origin_lat),
                    "lon": float(r.origin_lon), "sigma_km": 0.0}
                   for r in origins.itertuples()]
        else:
            rows = eval_s[eval_s["lead_days"] == int(Ld)]
            sig = float(sigma_by_lead.get(int(Ld), 0.0))
            fcs = [{"berg_id": r.iceberg_id, "lat": float(r.fc_lat),
                    "lon": float(r.fc_lon), "sigma_km": sig}
                   for r in rows.itertuples()]
        enc = L.iceberg_encounter_layer(grid, fcs, int(Ld), cfg["safety_radius_km"],
                                        int(mc["n_samples"]), int(mc["seed"]),
                                        ie["base_confidence"])
        # encounter uses climatology-forced physics feature -> climatology penalty
        enc.confidence = enc.confidence * conf_cfg["climatology_penalty"]

        ordered = [enc, sea, static_lr]
        total, dom, confidence = C.combine_layers(ordered, weights)
        risk_by_lead[int(Ld)] = total
        dominant_by_lead[int(Ld)] = dom
        conf_by_lead[int(Ld)] = confidence
        layer_stacks[int(Ld)] = np.stack([lr.hazard for lr in ordered])
        provenance_by_lead[int(Ld)] = {lr.name: lr.provenance for lr in ordered}
        print(f"[m4] lead {Ld}d: risk mean={total.mean():.4f} max={total.max():.3f} "
              f"n_fc={len(fcs)}{' [SIC clamped]' if clamped else ''}", flush=True)

    # ---- hindcast on held-out bergs' true positions ----
    eval_rows = [{"berg_id": r.iceberg_id, "lead": int(r.lead_days),
                  "truth_lat": float(r.target_lat), "truth_lon": float(r.target_lon)}
                 for r in eval_s.itertuples() if int(r.lead_days) in risk_by_lead]
    hind = hindcast_discrimination(risk_by_lead, grid, ds["land_mask"].values,
                                   eval_rows, controls_per_point=20,
                                   lat_halfwidth_deg=2.0, n_boot=1000, seed=59)
    on_grid = sum(1 for r in eval_rows if grid.lat_min <= r["truth_lat"] <= grid.lat_max)
    print(f"[m4] hindcast: {on_grid}/{len(eval_rows)} truth points on-grid "
          f"(lat<=-60); pooled AUC={[h for h in hind if h['lead']=='all'][0]['auc']:.3f}")

    _save(cfg, grid, t0, state_name, leads, weights, layer_names, risk_by_lead,
          dominant_by_lead, conf_by_lead, layer_stacks, provenance_by_lead,
          sigma_by_lead, sel, eval_s, hind, window_note, n_state)


def _save(cfg, grid, t0, state_name, leads, weights, layer_names, risk_by_lead,
          dominant_by_lead, conf_by_lead, layer_stacks, provenance_by_lead,
          sigma_by_lead, sel, eval_s, hind, window_note, n_state):
    from ps59.contracts.risk import RiskMap

    # per-lead arrays -> one compressed npz
    arrs = {}
    for Ld in leads:
        arrs[f"total_{Ld}"] = risk_by_lead[int(Ld)].astype(np.float32)
        arrs[f"dominant_{Ld}"] = dominant_by_lead[int(Ld)]
        arrs[f"confidence_{Ld}"] = conf_by_lead[int(Ld)].astype(np.float32)
        arrs[f"layers_{Ld}"] = layer_stacks[int(Ld)].astype(np.float32)
    np.savez_compressed(ART / "risk_maps.npz", layer_names=np.array(layer_names),
                        leads=np.array(leads), **arrs)

    pd.DataFrame(hind).to_csv(ART / "hindcast.csv", index=False)

    # explain() traceability examples at held-out bergs' true positions (lead 3 if present)
    Lrep = 3 if 3 in risk_by_lead else leads[len(leads) // 2]
    rm = RiskMap(time=t0.to_pydatetime(), grid=grid, total_risk=risk_by_lead[Lrep],
                 layers={n: layer_stacks[Lrep][k] for k, n in enumerate(layer_names)},
                 weights=weights, lead_time_h=Lrep * 24.0,
                 provenance=provenance_by_lead[Lrep])
    examples = []
    rows = eval_s[eval_s["lead_days"] == Lrep].drop_duplicates("iceberg_id").head(3)
    for r in rows.itertuples():
        if not (grid.lat_min <= r.target_lat <= grid.lat_max):
            continue
        ex = rm.explain(float(r.target_lat), float(r.target_lon))
        examples.append({"berg": r.iceberg_id, "lead_days": Lrep,
                         "lat": float(r.target_lat), "lon": float(r.target_lon),
                         "contributions": ex,
                         "sum_layers": float(sum(v for k, v in ex.items() if k != "total"))})
    with open(ART / "explain_examples.json", "w") as f:
        json.dump(examples, f, indent=2, default=str)

    # Per-berg CV+ML forecast blobs (position + calibrated sigma) for every lead.
    # The M5 route planner samples Monte-Carlo iceberg "worlds" from these — it is
    # the generative model behind the encounter layer, persisted so `make route`
    # need not re-fit the ML pipeline. Lead 0 = known origin position (sigma 0).
    fb = []
    for r in eval_s.itertuples():
        Ld = int(r.lead_days)
        if Ld not in risk_by_lead:
            continue
        if Ld == 0:
            flat, flon, sig = float(r.origin_lat), float(r.origin_lon), 0.0
        else:
            flat, flon, sig = float(r.fc_lat), float(r.fc_lon), float(sigma_by_lead.get(Ld, 0.0))
        fb.append({"berg_id": r.iceberg_id, "lead_days": Ld,
                   "fc_lat": flat, "fc_lon": flon, "sigma_km": sig,
                   "truth_lat": float(r.target_lat), "truth_lon": float(r.target_lon)})
    with open(ART / "forecast_bergs.json", "w") as f:
        json.dump({"t0": str(t0.date()), "safety_radius_km": cfg["safety_radius_km"],
                   "sigma_by_lead_km": sigma_by_lead, "bergs": fb}, f, indent=2, default=str)

    # diagnostic PNG (EPSG:4326 quicklook; the M6 dashboard renders EPSG:3031)
    png = ART / f"risk_lead{Lrep}.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3.2))
        im = ax.imshow(risk_by_lead[Lrep], origin="lower",
                       extent=[grid.lon_min, grid.lon_max, grid.lat_min, grid.lat_max],
                       aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_title(f"PS59 total navigation risk — lead {Lrep} d (t0 {t0.date()})")
        ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
        fig.colorbar(im, ax=ax, label="risk [0,1]")
        fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)
    except Exception as e:  # noqa: BLE001 - plot is a nicety
        print(f"[m4] plot skipped ({e})")
        png = None

    run = {
        "state_file": state_name, "t0": str(t0.date()), "n_state_days": int(n_state),
        "leads_days": [int(x) for x in leads], "weights": weights,
        "combination": cfg["combination"], "safety_radius_km": cfg["safety_radius_km"],
        "monte_carlo": cfg["monte_carlo"], "sigma_by_lead_km": sigma_by_lead,
        "eval_window": window_note,
        "n_eval_bergs": int(eval_s["iceberg_id"].nunique()),
        "chosen_model": sel["chosen"], "cv_median_km": sel["chosen_cv_median_km"],
        "hindcast": hind, "layer_names": layer_names,
        "plot": (png.name if png else None),
    }
    with open(ART / "run.json", "w") as f:
        json.dump(run, f, indent=2, default=str)
    print(f"[m4] wrote {ART}/risk_maps.npz, hindcast.csv, explain_examples.json, run.json")
    print("[m4] regenerating reports/m4_risk.md ...", flush=True)
    from ps59.risk import report
    report.main()


def main():
    ART.mkdir(parents=True, exist_ok=True)
    cfg = _load_cfg()
    manifest = _load_manifest()
    ds, state_name = _load_state()
    grid = GridSpec()
    t0 = pd.Timestamp(pd.to_datetime(ds["time"].values[0]))
    state_days = pd.to_datetime(ds["time"].values)
    n_state = len(state_days)
    print(f"[m4] State {state_name}: t0={t0.date()} ({n_state} daily steps)")

    print("[m4] loading + cleaning BYU tracks (2020-2023)...")
    raw = _load_icebergs(manifest)
    clean_df, _ = clean_tracks(raw, QCConfig())
    samples_all, segments = dataset.build_samples(clean_df, dataset.DEFAULT_LEADS)
    samples = dataset.apply_inclusion(samples_all, segments,
                                      dataset.INCLUDE_THRESHOLD_KMDAY,
                                      dataset.INCLUDE_WINDOW_DAYS)

    # Berg-disjoint hold-out (leakage-free). Fit on train bergs only.
    train, test = dataset.split(samples, "iceberg")
    dataset.assert_no_leakage(train, test, "iceberg")
    print(f"[m4] iceberg split: {train['iceberg_id'].nunique()} train bergs, "
          f"{test['iceberg_id'].nunique()} held-out test bergs")

    statics = StateStatics.from_state(ds)
    print("[m4] building climatology forcing...", flush=True)
    ts = _time.time()
    forcing = drift.ForcingField.build(manifest, train_years=dataset.TRAIN_YEARS)
    print(f"[m4] forcing built in {_time.time()-ts:.1f}s", flush=True)

    dmodel = drift.DriftModel(forcing)
    dmodel.fit(train)
    best_n = baselines.tune_constant_velocity_n(train, segments)
    Xtr = build_features(train, segments, forcing, statics, dmodel)[0]
    cvtr_lat, cvtr_lon = cv_forecast(train, segments, best_n)
    dEtr, dNtr = residual_target(cvtr_lat, cvtr_lon, train)
    leads_tr = train["lead_days"].to_numpy(int)
    sel = select_model(Xtr, leads_tr, dEtr, dNtr, train["iceberg_id"].to_numpy(),
                       cvtr_lat, cvtr_lon, train["target_lat"].to_numpy(float),
                       train["target_lon"].to_numpy(float), CANDIDATES)
    mdl = ResidualModel(**sel["chosen"]).fit(Xtr, leads_tr, dEtr, dNtr)
    print(f"[m4] CV+ML fit (chosen={sel['chosen']}, cvN={best_n})", flush=True)

    # Deployed cross-conformal sigma per lead, from the held-out bergs' errors.
    tlat, tlon = _forecast(test, segments, best_n, mdl, forcing, statics, dmodel)
    test_err = geodesic_km(tlat, tlon, test["target_lat"].to_numpy(float),
                           test["target_lon"].to_numpy(float))
    sigma_by_lead = conformal.cross_conformal_sigma(
        test_err, test["lead_days"].to_numpy(int), test["iceberg_id"].to_numpy(),
        k_folds=6, seed=59)
    print(f"[m4] cross-conformal sigma/lead (km): "
          f"{ {k: round(v,1) for k,v in sigma_by_lead.items()} }", flush=True)

    _build_maps(cfg, ds, grid, t0, state_days, n_state, test, segments, best_n,
                mdl, forcing, statics, dmodel, sigma_by_lead, sel, state_name)


if __name__ == "__main__":
    main()
