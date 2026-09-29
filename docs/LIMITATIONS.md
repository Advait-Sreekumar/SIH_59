# PS59 — Known Limitations

One consolidated, topic-organised record of every material limitation, so results are
never oversold. Organised by **topic**, not by milestone. Numbers are regenerated from
code (see [`reports/SUMMARY.md`](../reports/SUMMARY.md)); we state limits plainly
because honesty is worth more than slideware.

Cross-cutting rule of the whole project: **strategic, corridor-scale decision support
on a 0.25° ≈ 28 km grid, forecasting to 7 days — not a certified navigation product**
(see §8).

## 1. Data gaps (what is real, what is climatology, what is absent)

1. **Wind/pressure are not available as gridded fields.** The only ERA5 file is the
   *single-point* timeseries product (lat = lon = 0), not a lat/lon grid. The canonical
   State carries `wind_u/wind_v/temperature/pressure` as `NaN` (validity = 0). Decision:
   the **ML residual absorbs wind**; the physics baseline omits the explicit wind-drag
   term. Schema slots are retained so a gridded ERA5 subset can be dropped in later.
2. **Ocean currents/SSH and SST are single-day snapshots, used as a static
   climatology.** GLORYS12 is one global day; OSTIA SST is one day. They are broadcast
   across the timeline and **flagged as climatology** in the State provenance — never
   time-matched forcing, and never to be presented as such. They feed the physics
   *feature* only.
3. **Sea-ice thickness (SIT) is absent.** `sit` is all-`NaN` in the State; AMSR/CCI SIT
   integration is deferred. The drift model and sea-ice hazard use **SIC only**.
4. **Land/ice-shelf mask is coarse.** `land_mask` is from BEDMAP3 bed elevation > 0
   (decimated read); `ice_shelf_mask` is currently all-zero (refinement from
   `bm3_masks.tif` is future work). Temporal coverage is disjoint across sources; the
   clean real time-matched pairing is **SIC × tracks, 2020–2023**, which anchors the MVP.

## 2. QC & sampling (leakage discipline)

- **Track QC keeps almost everything, causally.** Cleaning (dedup, unphysical-jump
  removal of 30 fixes, gap/breakup segmentation: 40 gap + 133 breakup splits — **no**
  whole-track speed drop) yields **111 bergs / 284 segments / 67,546 fixes** from the
  raw 111 bergs / 67,576 fixes (2020–2023).
- **Inclusion is causal and per-sample.** A `(berg, t0, lead)` sample is kept only if
  the berg was drifting in the **trailing window ending at t0** (mean drift ≥ 1.0 km/day
  over 5 d), using **only fixes at or before t0** — never the future → **331,499 built
  → 140,235 kept**. Just **1** berg is effectively grounded across its whole track
  (reported separately, never fed to the free-drift models). The old M2-era whole-track
  median-speed rule (which peeked at post-t0 motion and dropped ~69% of fixes) is
  retired; a sensitivity sweep ({0.5, 1.0, 2.0} km/day × {3, 5, 7} d) in
  `reports/m2_baselines.md` shows the headline finding is not an artefact of the filter.
- **Physics forcing grid caps at ~40°S–80°S.** The GLORYS native subset (lat ≤ −40°)
  covers northern-drifting bergs but terminates near ~80°S; the canonical State grid
  separately caps at −60°.
- **Validation is leakage-proof.** Three splits (time / iceberg / combined = unseen
  bergs in later years); scaler, tuning and fits on **train only**; an explicit
  `assert_no_leakage` check; the test set scored **once** per final config. Distances
  are **WGS84 geodesic km**; every CI resamples **icebergs**, not fixes (fixes within a
  track are correlated).

## 3. Drift model (M2 baselines, M3 residual)

- **Constant-velocity is the strongest model at every lead** (combined split: 2.3 km
  median @1 d → 20.9 km @7 d): it uses the berg's own recent motion, which implicitly
  encodes the true day's currents *and* wind.
- **The climatology-forced physics model does NOT beat constant-velocity** at any lead
  (skill −66% @1 d to −11% @7 d, CIs almost entirely negative). It edges persistence and
  climatological drift (best *no-history* predictor), but that is a low bar — expected,
  because there is no wind (§1) and currents are a single-day climatology (§2). The
  fitted sea-ice damping `a_ice` went to **0** in all three regimes.
- **The ML residual (CV + learned dE/dN) is within noise of CV on the headline
  (combined) split** — skill −3.4% @1 d to +3.6% @7 d, every CI includes 0. It **does
  beat CV on the iceberg split** (unseen bergs, all years) at leads 2/3/5/7 d (CIs
  exclude 0, up to +12.7% @7 d); the ablation attributes the gain to own-velocity +
  physics-displacement + season (SIC and size add ~nothing at these leads). Reported
  plainly, not as a headline win. **Model selection is "simplest that wins":** ridge
  (α=100) on time/combined; GBM only on iceberg (it cleared the >2% grouped-CV margin
  only there).
- **Max supported lead is 7 days** (daily BYU fixes; leads 1/2/3/5/7 d). Longer leads
  are not claimed — coverage and forcing quality do not support them.

## 4. Uncertainty calibration (M3)

- **Naive split-conformal under-covered.** Calibrated on earlier-year train-carved
  bergs, it under-covers the later-year test bergs (@50≈0.41, @80≈0.73, @90≈0.86)
  because calibration and test are **not exchangeable** (temporal shift) and only **18**
  combined-test bergs remain (high variance).
- **Deployed = berg-disjoint 6-fold cross-conformal**, which restores near-nominal
  coverage (@50≈0.51, @80≈0.80, @90≈0.90; mean radius 50%→10.0, 80%→20.8, 90%→30.6 km).
  Both before/after are reported.
- **Intervals are isotropic** (one radial radius per lead). A genuine along/cross-track
  **ellipse is future work**; the `IcebergForecast` contract already carries the
  separate fields (set equal for now).

## 5. Risk map (M4 + hardening)

- **The hindcast AUC measures the forecast + calibrated-uncertainty rasterization
  jointly — NOT prediction of unseen bergs from scratch.** The map is built from
  held-out bergs' own out-of-sample forecasts, then scored on those same bergs'
  truth positions vs latitude-matched controls. A high matched-AUC means the map
  concentrates risk where those bergs go; it is **not** a berg-density predictor
  (that needs a climatology — see FUTURE_WORK). Stated this way, never rounded up.
- **CV+ML ties persistence-risk; it only clearly beats density climatology.** On the
  hardened, headline **later_2022_2023** era (berg-disjoint AND later-year, 40
  origins, 13 bergs, 1192 pts): pooled matched-AUC **0.851** [0.810, 0.891] vs
  persistence-risk **0.823** [0.765, 0.876] (**within noise — CIs overlap at every
  lead**) vs berg-density climatology **0.720** [0.655, 0.797] (**beats** it, CIs
  disjoint). CV+ML clears **both** comparators at **no** lead. Persistence-risk is
  strong because at short lead the forecast sits near the last-known position.
- **On strict top-5%/10% area-capture, CV+ML falls BELOW density climatology at long
  lead (5–7 d).** Later era top-5%: CV+ML 0.19–0.24 vs density 0.32–0.34, because the
  calibrated uncertainty blob (σ ≈ 20–31 km ≈ one 0.25° cell) spreads too far to keep
  truth inside the flagged top-5% area. CV+ML's edge over persistence on this metric
  is real only at leads 1–3 d. Reported plainly.
- **Single cached State week is in a train YEAR.** The non-hardened single-origin
  hindcast (t0 = 2020-07-01, pooled AUC 0.911, 5 on-grid bergs, 55 pts) is
  berg-disjoint but **not** also later-year, and rests on very few bergs at one t0;
  the widened t0 ± 1 day window (exact-t0 had < 5 bergs) is noted. **The final claim
  leans only on the hardened later-year era.**
- **Lead 0 is not hindcast-scored** (it is the operational known-position map;
  scoring it would be circular). Leads with < 5 scored bergs are marked *insufficient*
  rather than shown with a tight CI.
- **SIT is unused in the sea-ice layer** (all-NaN, §1); the layer says so. The
  encounter layer's currents are single-day climatology (§2), so the map's confidence
  is provenance-aware and down-weights climatology-forced / clamped inputs.

## 6. Routing (M5)

- **Routes are strategic, corridor-scale — NOT navigation-certified tracks.** The
  planning grid is 0.25° ≈ 28 km/cell (§8): too coarse to resolve leads in the pack,
  individual growlers, or sub-cell coastline. Illustrative Weddell/Atlantic corridors,
  not logged real voyages.
- **Both vessel speed curves are stated ASSUMPTIONS.** PS59 has no measured
  speed-in-ice data; PC5 (25.9→3.7 km/h, hard-avoid SIC ≥ 0.90) and ~PC3 icebreaker
  (29.6→5.6 km/h, hard-avoid SIC ≥ 0.99) are *assumed* piecewise-linear speed(SIC)
  shapes, labelled ASSUMPTION everywhere. Neither is calibrated. Offering a second
  class is decision support, not a claim.
- **A\* uses a FIFO time-dependence approximation.** The time-dependent search assumes
  first-in-first-out edge traversal; a full time-expanded graph would drop this
  approximation (FUTURE_WORK). Longitude wraps at ±180 **only** on a full-360° grid;
  dateline-crossing regional corridors are out of scope.
- **Only 1 of 4 scenarios is a statistically-supported encounter win.**
  `iceberg_in_path` drops MC encounter-prob 0.260 → 0.000 (CI [+0.222, +0.298],
  excludes 0) — a real win — but its recommended **λ = 0** (it ties the fastest route;
  the risk term never had to engage to clear the 25% rule). `clear_passage` has **zero
  real encounter benefit** (MC 0.0 [0, 0]) despite a 30%-relative risk-hr cut on
  negligible absolute risk — the honest small/zero case. `dense_sea_ice_icebreaker`'s
  benefit is a **sea-ice-risk** reduction, **not** iceberg-encounter (Δenc = 0; no
  bergs on that leg). `dense_sea_ice` (PC5) is **genuinely infeasible** (SIC ≈
  0.93–1.0, ~70% of cells ≥ 0.99, impassable even for the icebreaker) — we do **not**
  re-run those endpoints under the icebreaker to manufacture a win.
- **The risk-hours objective confounds "less time in transit" with "avoids hazard".**
  Because risk-hr = Σ(risk × dwell-hours), a route that spends less time in slow pack
  scores lower regardless of hazard avoided. It is kept for transparency but is **not**
  the headline; the safety claim rests on the time-independent MC encounter metric.

## 7. Offline demo / dashboard (M6)

- **No dashboard framework — by design and permanently.** No Streamlit / Gradio /
  Dash / Panel / NiceGUI anywhere, not even in `pyproject.toml`: a hand-written
  FastAPI backend + plain vendored HTML/JS front end. Recorded as a hard constraint in
  FUTURE_WORK so it is never reintroduced.
- **The demo is a hindcast VIEWER, not a live nowcast.** It reads only the cached,
  committed `demo_bundle/` into RAM; it never touches `data/`, never trains, and never
  fetches at request time. A real-time ingest feed is future work.
- **The bundle is lossy.** Grids are quantised to **uint8** (0..1 → 0..254, NaN → 255
  sentinel) and **downsampled stride 2** (1440 → 720 lon for display). It is for
  visualisation only (1.57 MB); the un-quantised source artifacts remain the
  scientific record. Everything shown decodes from real cached outputs — no
  hand-entered demo values.
- **Polar-map fill leaves faint radial seams near the pole** (cosmetic): grid cells
  are drawn as projected EPSG:3031 quads; a triangulated fill would remove them
  (FUTURE_WORK). The projection is hand-rolled (`proj3031.js`, true-scale 71°S) to
  keep the demo offline and the bundle tiny.
- **Server binds `127.0.0.1` only** (the entrypoint refuses a non-loopback host);
  there is **no authentication** because it is a single-user, loopback-only offline
  demo, not a network service. Missing bundle → HTTP 503 with a build hint;
  unknown scenario/lead → 404.

## 8. Grid resolution (cross-cutting)

- **The entire product lives on the 0.25° ≈ 28 km canonical grid.** This is the single
  cross-cutting limit behind every scope caveat above: it is **strategic,
  corridor-scale decision support, forecasting to 7 days — not a certified navigation
  product**. It cannot resolve individual growlers, leads in the pack, or sub-cell
  coastline, and no claim in this repo should be read as navigation-grade.
- Moving toward navigation-relevant resolution requires a **finer grid AND matching
  finer forcing** (FUTURE_WORK) — a finer grid alone, over 28 km climatology forcing,
  would be false precision.
