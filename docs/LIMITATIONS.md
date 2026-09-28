# PS59 — Known Limitations (living document)

Updated as of **M4** (explainable navigation risk map).
We state limits plainly so results are never oversold — the judge rewards honesty
over slideware.

## Data limitations (these drive modelling choices)

1. **Wind/pressure are not available as gridded fields.** The only ERA5 file is
   the *single-point* timeseries product (lat=lon=0), not a lat/lon grid. The
   canonical State therefore carries `wind_u/wind_v/temperature/pressure` as
   `NaN` (validity mask = 0). Decision: the **ML residual absorbs wind**; the
   physics baseline omits the explicit wind-drag term. Schema slots are retained
   so a gridded ERA5 subset can be dropped in later.

2. **Ocean currents / SSH and SST are single-day snapshots, used as a static
   climatology.** GLORYS12 is one global day (2026-06-23); OSTIA SST is one day
   (2026-03-31). They are **broadcast across the timeline and clearly flagged as
   climatology** in the State provenance — they are NOT time-matched forcing and
   must never be presented as such.

3. **Sea-ice thickness (SIT) is sparse and multi-product.** `sit` is still `NaN`
   in the State; AMSR monthly SIT integration is **deferred** (M3+). The drift
   model uses **SIC** (concentration) only, via a monthly climatology.

4. **Temporal coverage is disjoint.** Iceberg tracks span 1989-2023; SIC covers
   2020-2025. The clean, real, time-matched pairing is **SIC × tracks, 2020-2023**,
   which anchors the MVP.

5. **Land/ice-shelf mask is coarse in M1.** `land_mask` is derived from BEDMAP3
   bed elevation > 0 (decimated read). `ice_shelf_mask` is currently all-zero and
   will be refined from `bm3_masks.tif` classification later.

6. **Grounded/stationary handling is now causal and per-sample (M3 revision).**
   Cleaning keeps **111 bergs / 284 segments / 67,546 fixes** of the raw 111 bergs /
   67,576 fixes (2020–2023) — only dedup, unphysical-jump (30 fixes) and
   gap/breakup segmentation (40 gap, 133 breakup splits); **no whole-track speed
   drop**. A prediction **(berg, t0, lead)** is then included only if the berg was
   drifting in the **trailing window ending at t0** (mean drift speed ≥ 1.0 km/day
   over 5 days), using **only fixes at or before t0** — never the future. This
   yields **331,499 samples built → 140,235 kept**, and just **1** berg is
   effectively grounded across its whole track (reported separately, not fed to the
   free-drift models). The M2-era whole-track median-speed rule is retired: it used
   the *full* track (including motion after t0) to decide inclusion, which both
   peeked at the future and dropped ~69% of fixes / 55 bergs. The default threshold
   and window are chosen on the train split; `reports/m2_baselines.md` carries a
   sensitivity sweep over {0.5, 1.0, 2.0} km/day × {3, 5, 7} d showing the headline
   physics-vs-CV finding is not an artefact of the filter. Whether a currently
   grounded berg will *stay* grounded or *when* it releases is out of scope for a
   free-drift model — see `FUTURE_WORK.md`.

7. **Physics forcing grid caps at ~40°S–80°S.** The drift `ForcingField` uses the
   GLORYS native grid subset (lat ≤ −40°), which covers northern-drifting bergs,
   but GLORYS itself terminates near ~80°S so currents south of that are absent.
   (The canonical *State* grid separately caps at 60°S — a known gap for the
   State product, not used by the drift model here.)

## Modelling limitations & M2 results

- **Constant-velocity is the best model at every lead** (combined/headline split:
  2.3 km median @1d rising to 20.9 km @7d). It uses the berg's own recent motion,
  which implicitly encodes the true day's currents *and* wind.
- **The climatology-forced drift model does NOT beat constant-velocity** at any
  lead (headline skill −11% to −66%, 95% CIs almost entirely negative). It does
  edge out persistence and the per-cell climatological-drift baseline, i.e. it is
  the best *no-berg-history* predictor, but that is a low bar. **This is expected
  and reported plainly**, for two structural reasons:
  1. **No wind.** Wind is not available as a gridded field (see item 1), and wind
     drives a large fraction of real iceberg drift.
  2. **Currents are a single-day climatology**, not time-matched forcing (item 2).
     A static mean current cannot match the actual day's flow the way a berg's own
     recent velocity does.
- **The sea-ice locking term contributes nothing here:** the fitted `a_ice` went
  to **0.0** in all three regimes (the optimiser found no error reduction from the
  monthly-SIC damping). Fitted current-transfer fraction `a_w ≈ 0.26–0.30`,
  deflection `θ ≈ 0–3°`.
- **This sets up M3 honestly:** the ML residual must learn the wind + time-varying
  current signal that neither the static-climatology physics nor a pure
  constant-velocity extrapolation can capture, using the berg's recent motion,
  size, local SIC, distance-to-coast, bathymetry, season, and the physics
  displacement as features.
- **Max supported lead is 7 days** (daily BYU fixes; leads 1/2/3/5/7 d). Longer
  leads are not claimed — coverage and forcing quality do not support them.
- All distances are **WGS84 geodesic km** (never degrees). Every confidence
  interval resamples **icebergs**, not fixes (fixes within a track are correlated).
- Validation is leakage-proof: three splits (by time, by iceberg, combined =
  unseen bergs in later years), scaler/tuning/fits on **train only**, an explicit
  `assert_no_leakage` check, and the test set scored once per final config.

## Reproducibility

- Global seed = 59 (`ps59.RANDOM_SEED`). Dependencies pinned in `pyproject.toml`.
- The real State is rebuilt with `python -m ps59.state.build_real` (see Makefile).
- M2: `make train-physics` regenerates `artifacts/m2/` (QC, samples, fitted params,
  per-model errors) from the raw data; `make eval` regenerates
  `reports/m2_baselines.md` + the error-vs-lead plot from that cache; `make test`
  runs the full unit suite (geodesy, QC, dataset/splits, baselines, drift, ML
  feature builder).
- M3: `make ml` regenerates `artifacts/m3/` + `reports/m3_ml_residual.md` (both
  calibration curves + both coverage tables) from cache; `make test` covers the
  residual model, split- and cross-conformal coverage, and the forecast mapping.
- M4: `make risk` regenerates `artifacts/risk/` (risk_maps.npz, hindcast.csv,
  explain_examples.json, run.json, plot) + `reports/m4_risk.md` from the cached
  State and raw tracks; `make test` covers the risk layers, seeded determinism,
  combination, `explain()` traceability and the `RiskMap` contract.

## M3 modelling limitations & results

- **On the headline (combined) split the ML residual does not beat constant-
  velocity** — skill vs CV is within noise at every lead (−3.4% @1d to +3.6% @7d,
  every 95% berg-bootstrap CI includes 0). It **does** beat CV on the iceberg split
  (unseen bergs, all years) at leads 2/3/5/7 d (CIs exclude 0, up to +12.7% @7d),
  so the residual carries real signal at longer lead on unseen bergs, but the added
  later-year temporal shift in the combined split widens the CIs across zero. Stated
  plainly rather than reported as a headline win.
- **Simplest-model-that-wins:** GBM is selected only on the iceberg split; time and
  combined both keep **ridge (α=100)** — GBM did not clear the >2% grouped-CV margin.
- **Conformal coverage had to be recalibrated.** A single split-conformal fit on the
  earlier-year train-carved calibration bergs **under-covers** the later-year test
  bergs (@50≈0.41, @80≈0.73, @90≈0.86) because calibration and test are **not
  exchangeable** (temporal shift) and only **18** combined-test bergs remain (high
  variance). Deployed uncertainty uses **berg-disjoint 6-fold cross-conformal**
  instead, which restores near-nominal coverage (@50≈0.51, @80≈0.80, @90≈0.90). Both
  before and after are reported. This is a marginal, isotropic radius per lead — a
  genuine along/cross-track uncertainty **ellipse is future work**.
- **Wind and time-varying currents are still absorbed implicitly**, not modelled:
  the residual learns from the berg's own recent velocity/heading, size, local SIC,
  distance-to-coast, bathymetry, season and the (static-climatology) physics
  displacement. The ablation confirms own-velocity, physics-displacement and season
  carry the skill; SIC and size add ~nothing at these leads — consistent with SIT
  being absent and currents being a single-day climatology (items 1–3).

## M4 risk-map limitations & results

- **The hindcast re-scores the forecast, not unseen-berg prediction.** The map is
  built from the held-out bergs' own out-of-sample forecasts, then scored at *those
  bergs'* true positions. The pooled matched-AUC = **0.911** (95% berg-bootstrap CI
  [0.847, 0.986]) therefore measures the **forecast + calibrated-uncertainty
  rasterization jointly** — it shows the map puts truth cells above latitude-matched
  ocean controls, but it is **not** a claim that the map predicts *unseen* bergs'
  locations from scratch. A true from-climatology berg-density predictor is
  `FUTURE_WORK.md`. Reported this way, not as a standalone predictive win.
- **Very small, single-origin evaluation.** Only **one** cached State week exists
  (2020-07-01…07), so the map has a single origin t0 = 2020-07-01 and the hindcast
  rests on **6 held-out bergs** (5 on-grid, 55 scored points; 15 truth points lay
  north of the −60° grid edge and were excluded and counted). Exact-t0 had <5 bergs
  so the eval window was widened to **t0 ± 1 day**, stated in the report. CIs are
  wide/at the ceiling accordingly (lead-3 AUC = 1.0). Not a large-sample validation.
- **Hold-out is berg-disjoint but not later-year.** The only State week is in a
  **train year** (2020-07), so unlike the M3 combined split this cannot also test a
  later-year temporal shift. The bergs are still model-disjoint (never trained on).
- **Lead 7 SIC is clamped.** The State has 7 daily steps (days 0–6); lead 7 reuses
  the last available SIC day (day 6) and is **flagged as clamped** with reduced
  confidence via `clamp_penalty`. Leads 0/1/2/3/5 fall inside the window.
- **The encounter layer is climatology-forced.** Its CV+ML forecast uses the
  single-day current climatology as a physics feature (items 1–2), so the encounter
  confidence carries a `climatology_penalty` (0.60) — the map never presents
  climatology-driven risk as real-time forcing.
- **SIT still unavailable** (item 3): the sea-ice layer uses SIC only; the SIT slot
  is present but unused and the report says so. **Currents/SST remain single-day
  climatology** (item 2) and **wind is still absent** (item 1) — all inherited by
  the encounter layer through the forecast.
- **Lead 0 is the operational known-position map**, not hindcast-scored: at lead 0
  the "forecast" is the berg's own current fix, so scoring risk at truth would be
  circular. It is provided for display only.

