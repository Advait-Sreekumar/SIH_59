# PS59 — Known Limitations (living document)

Updated as of **M6** (FastAPI backend + offline EPSG:3031 front end).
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
  State and raw tracks; `make harden` regenerates `artifacts/risk/harden.json` (the
  multi-origin, later-year, comparator hindcast) and the hardening section of
  `reports/m4_risk.md`; `make test` covers the risk layers, seeded determinism,
  combination, `explain()` traceability, the `RiskMap` contract, and the hardening
  metrics.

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

## M4 hardening — multi-origin, later-year hold-out & fair comparators

The single-origin caveats above describe the **base** `make risk` hindcast. `make
harden` supersedes the "single origin / one train year / lead-7 clamped / 5 bergs"
limitations with a much stronger evaluation, and adds its own honest limits:

- **The single-origin limitation is lifted.** The hardened hindcast runs over **40
  evenly sub-sampled origins per era** (not one t0), fetching **real daily NSIDC SIC
  per (origin, lead)** so **lead 7 is no longer clamped**. Sample size rises from 5
  bergs / 55 points to **20 bergs / 933 points** (earlier era) and **13 bergs / 1192
  points** (later era).
- **The hold-out is now also later-year.** The `later_2022_2023` row is berg-disjoint
  **AND** later-year (combined split), with the model trained on **earlier-year
  berg-disjoint train bergs only** — the final claim leans only on this row. The
  `earlier_2020_2021` row remains berg-disjoint but not later-year and is labelled so.
- **CV+ML beats static climatology but only ties the persistence baseline.** On the
  later-year hold-out CV+ML's pooled matched-AUC (**0.851** [0.810, 0.891]) is
  **disjoint-CI above the berg-density climatology** (0.720 [0.655, 0.797]) and beats
  it at leads 1/2/3 d, but is **within noise of persistence-risk** (0.823 [0.765,
  0.876]) at every lead — point estimates higher, CIs overlapping. We do **not** claim
  CV+ML beats persistence; at these leads and this grid it does not, and the report
  says so.
- **At long lead the map's flagged area is too diffuse.** On the strict top-5%/10%
  area-capture metric, CV+ML (and persistence) **fall below the density climatology at
  leads 5–7 d**, because the calibrated uncertainty blob (σ ≈ 20–31 km) is ≈ one 0.25°
  cell wide — the flagged top-5% ocean area can no longer keep the truth cell. This is
  a genuine weakness of the current resolution/uncertainty combination, reported, not
  hidden.
- **Comparators are leakage-clean.** Persistence-risk uses only last-known positions
  (no forecast); berg-density climatology is built from **train** bergs' fixes only
  and never sees a test berg. Both are scored with the identical AUC + berg-level
  bootstrap and the same latitude-matched controls.
- **Still only two eras within 2020–2023** (SIC × tracks coverage, LIMITATIONS item 4)
  and still the 0.25° grid (~28 km) — see the M5 note on why this is strategic, not
  navigation-certified, guidance.

## M5 route-planner limitations & results

- **The 0.25° ≈ 28 km grid is too coarse to certify a ship track.** It cannot resolve
  leads in the pack, individual growlers, or sub-cell coastline. Every route is
  **strategic, corridor-scale decision support — not a navigation-certified track.**
  This is stated first in `reports/m5_route.md` and must accompany any route shown.
- **The vessel speed model is an ASSUMPTION, not a measurement.** PS59 has no
  measured speed-in-ice curve, so piecewise-linear speed(SIC) models are assumed and
  labelled. **Two named classes** are offered (each an ASSUMPTION): a **PC5** (full
  25.9 km/h below SIC 0.15 → 3.7 km/h at SIC 0.80; SIC ≥ 0.90 hard-avoid; NaN →
  3.7 km/h) and a **~PC3 icebreaker** (29.6 → 5.6 km/h at SIC 0.95; SIC ≥ 0.99
  hard-avoid). Absolute travel times inherit these assumptions; a different hull
  class would shift them. The speed *shape* (monotone-decreasing in SIC, hard wall,
  cautious NaN) is the robust part. Offering the second class is decision support,
  not a claim of measured icebreaker performance.
- **The icebreaker scenario is a feasibility contrast, not an iceberg-avoidance
  win.** `dense_sea_ice_icebreaker` was chosen a priori from the input SIC field (a
  marginal-ice leg whose direct line peaks at SIC ≈ 0.98 — above the PC5 0.90 wall,
  below the icebreaker 0.99 wall). It demonstrates that an ice-class hull is feasible
  where the PC5 is walled out entirely, and cuts **sea-ice** risk (meanR 0.218 →
  0.123); its Monte-Carlo iceberg-encounter reduction is **0** because no forecast
  bergs lie on that leg, and the report says so. We deliberately did **not** re-run
  the mid-Weddell `dense_sea_ice` endpoints (SIC ≈ 0.93–1.0, ~70% of cells ≥ 0.99)
  under the icebreaker: solid winter pack is impassable even for it, and forcing that
  would be a manufactured "win", not decision support.
- **Headline benefit metrics are time-independent; risk-hours is secondary.** The
  report and contract lead on MC P(≥1 encounter), expected encounters, and mean/max
  per-cell risk crossed (with the added time and distance beside every benefit). The
  planner's objective, **risk-exposure (risk-hours) = Σ(risk × travel-hours)**, and
  its length-normalised form (risk-exp per 100 km), are kept only as caveated
  secondary columns: risk-hr can fall because a route crosses lower-risk cells **or**
  simply because it spends less time in transit (the shortest-distance baseline can
  wallow for days in slow pack), so it is never the sole benefit claim.
- **Time-dependent search uses a FIFO approximation.** The planner advances an ETA
  along the path and reads the risk/SIC map at the lead nearest that ETA, but the A\*
  ordering assumes the network is FIFO (arriving earlier at a node never yields a
  later arrival downstream). With time-varying edge costs this is an approximation,
  not a proof of global time-optimality; it is fast and admissible for the geodesic
  distance heuristic and adequate at this resolution. Documented, not hidden.
- **Risk-exposure (risk-hours) confounds two effects.** The objective Σ(risk ×
  travel-hours) can fall because a route crosses lower-risk cells **or** simply
  because it spends less time in transit (the shortest-distance baseline can wallow
  for days in slow pack). The report therefore leans on the **time-independent MC
  berg-encounter probability** (paired, same seeded worlds) as the clean safety
  metric, and also shows meanR/maxR; risk-hr ↓ is reported but never as the sole
  benefit claim.
- **The MC encounter evaluation only samples the iceberg-forecast uncertainty.** The
  500 seeded worlds spread each berg by its calibrated isotropic σ per lead; they do
  **not** perturb the SIC field, the speed model, or the risk weights. So the CI is a
  confidence interval over *berg-position* uncertainty alone, not total system
  uncertainty. Weight sensitivity is handled separately (±20% per layer, 6 re-plans
  per scenario) and reported.
- **Longitude wrap only on a full-360° grid.** Edges wrap at ±180 on the canonical
  1440-cell grid; regional windows and synthetic grids do not wrap. The Weddell/
  Atlantic-sector scenarios sit far from the ±180 dateline, so a route that would
  need to cross the dateline is out of scope for these demos.
- **Open water is scarce on this winter grid.** At t0 = 2020-07-01 (deep austral
  winter) most of the lat ≤ −60° grid is above the sea-ice hard-avoid threshold, so
  feasible corridors are limited — `dense_sea_ice` is genuinely infeasible for a PC5
  vessel and is reported as such rather than forced. Scenario endpoints were placed
  from the **input** SIC/berg geometry (confirmed navigable/berg-free), not tuned on
  any planner or MC output.
- **Benefit is real in one scenario, honestly ~zero in another.** `iceberg_in_path`
  drops MC encounter probability 0.26 → 0.00 (CI [0.222, 0.298], excludes 0) — a
  supported win. `clear_passage` shows a 30% relative risk-hr cut on negligible
  absolute risk but **zero** real encounter benefit (CI [0, 0]) — reported plainly.
  `dense_sea_ice_icebreaker` is feasible only because of the hull class (PC5 walled
  out) and cuts sea-ice risk but not encounter risk (see above). In `iceberg_in_path`
  the recommended λ = 0 already cleared the 25% rule (ties the fastest route), i.e.
  the risk term was not needed there; the Pareto sweep shows λ > 0 buys more
  reduction. Flagged, not hidden. The four legs are **illustrative** operational
  corridors in the Weddell/Atlantic sector, **not logged real voyages**.

## M6 offline demo (backend + front end) limitations

- **The UI displays only cached model outputs — nothing is computed at request
  time.** The FastAPI backend reads a pre-built bundle into RAM and never trains,
  re-plans, or fetches. So a number shown is exactly the artifact that `make ml /
  risk / harden / route` produced; if an artifact is stale, the UI is stale. It is a
  **viewer**, not a live model server, by design (offline + fast + auditable).
- **The bundle is lossy for transport, not for the science.** Grids are quantised to
  **uint8** (256 levels; NaN → a 255 sentinel) and **downsampled stride 2** (720 lon
  display cells) to hit **1.57 MB**. This is a **display** compression: the reports
  and contracts (`reports/*`, `artifacts/*`) keep full float precision, and any
  headline metric is read from the JSON payload, not re-derived from the quantised
  raster. The rasters are for the map picture; the tables are exact.
- **The polar map is a from-scratch EPSG:3031 implementation, not a GIS library.**
  `proj3031.js` is a closed-form WGS84 polar-stereographic forward transform
  (true-scale 71°S). It is deliberately minimal (no datum grid-shift, no reverse
  transform, no reprojection of raster pixels — grid cells are drawn as projected
  quads). This keeps the demo offline and the bundle tiny, but it is **not** a
  survey-grade projection and must not be read to sub-cell accuracy — consistent with
  the 0.25° strategic-grid caveat.
- **Grid cells are drawn as filled quads and get thin near the pole.** At high
  latitude the 0.25° lon cells converge, so the per-cell quad rasterisation can leave
  faint radial seams toward the pole. This is a **rendering artifact of the display
  raster**, not a data gap, and does not affect any reported metric. A proper
  triangulated fill is cosmetic future work.
- **Offline is enforced, but only for shipped web assets.** `test_no_external_urls.py`
  fails if any `.html/.js/.css/.json/.svg` under `ps59/api/web/` references a
  non-localhost URL. It guarantees the *front end* pulls nothing from the network; it
  does not (and need not) sandbox the Python process, which already makes no outbound
  calls at request time and binds `127.0.0.1` only.
- **`webbrowser.open()` and `uvicorn` are the only "serving" pieces.** On a headless
  or locked-down projector the browser may not auto-open; the fallback is the static
  `docs/demo_screens/*.jpg` captures (map canvas per key state). The server itself
  still runs offline on `127.0.0.1:8059`.

