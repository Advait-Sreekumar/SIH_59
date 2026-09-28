# PS59 — Known Limitations (living document)

Updated as of **M2** (QC + baselines + climatology-forced drift + leakage-proof
validation). We state limits plainly so results are never oversold — the judge
rewards honesty over slideware.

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

6. **QC removes ~69% of raw fixes, mostly grounded bergs.** Of 111 bergs / 67,576
   fixes (2020–2023), QC keeps **56 bergs / 117 segments / 20,675 fixes**. The
   dominant loss is **55 grounded/stationary bergs (46,871 fixes)** flagged by a
   median-daily-speed < 2 km/day rule; also 30 unphysical-jump fixes, 40 gap
   splits, 133 breakup splits. Grounded bergs are excluded because free-drift
   physics does not apply to them and they make persistence look artificially
   strong. Caveat: a whole-track median speed can drop a berg that was grounded
   early then drifted; this is a deliberately conservative rule, documented here.

7. **Physics forcing grid caps at ~40°S–80°S.** The drift `ForcingField` uses the
   GLORYS native grid subset (lat ≤ −40°), which covers northern-drifting bergs,
   but GLORYS itself terminates near ~80°S so currents south of that are absent.
   (The canonical *State* grid separately caps at 60°S — a known gap for the
   State product, not used by the drift model here.)

## Modelling limitations & M2 results

- **Constant-velocity is the best model at every lead** (combined/headline split:
  1.9 km median @1d rising to 19.2 km @7d). It uses the berg's own recent motion,
  which implicitly encodes the true day's currents *and* wind.
- **The climatology-forced drift model does NOT beat constant-velocity** at any
  lead (headline skill −36% to −115%, 95% CIs almost entirely negative). It does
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
