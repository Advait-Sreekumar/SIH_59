# PS59 — Future Work (deferred, deliberately out of scope for the MVP)

Honest scoping: these are known, worthwhile extensions we chose **not** to build for
the hackathon MVP, each with the reason it is deferred. Nothing here is required for the
M1–M6 claims to hold; each is additive. Items are grouped by pipeline stage and cross-
referenced to [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Data & forcing

- **Gridded wind forcing (ERA5).** Wind is currently absorbed by the ML residual
  because only a single-point ERA5 timeseries is available, not a lat/lon grid
  (LIMITATIONS §1). A real gridded ERA5 subset would let the physics baseline carry an
  explicit wind-drag term and would sharpen the residual target — likely the single
  highest-value addition.
- **Time-varying currents.** GLORYS is used as a single-day static climatology
  (LIMITATIONS §2). Time-matched daily currents would remove the largest known source
  of physics error.
- **AMSR / CCI sea-ice thickness (SIT).** `sit` is all-NaN in the State
  (LIMITATIONS §3); only SIC is used. A monthly SIT channel is a natural added
  feature/forcing for both drift and the sea-ice hazard layer.
- **Ice-shelf mask refinement.** `ice_shelf_mask` is all-zero in M1 (LIMITATIONS §4);
  classification from `bm3_masks.tif` would improve coast/shelf-aware features and
  hazard zones.

## Model & evaluation

- **Grounded-berg release dynamics.** The pipeline decides *per sample* whether a berg
  was drifting in the trailing window ending at t0 (causal). It does **not** predict
  whether a *currently grounded* berg will stay grounded, nor *when* it releases —
  that depends on keel depth vs bathymetry, tides and basal melt, outside a free-drift
  transfer model. Effectively-grounded bergs are reported separately, never silently
  dropped.
- **Berg-density climatology as a first-class model, not just a comparator.** Today the
  smoothed historical train-berg occupancy is only a *baseline* the risk map is scored
  against (M4 hardening). Blending it with the forecast (e.g. a density prior that the
  forecast updates) could recover the long-lead skill where the diffuse σ-blob
  currently underperforms density on top-5% area capture (LIMITATIONS, M4 §).
- **More origins / more eras.** The hardened hindcast uses 40 sub-sampled origins per
  era across 2020–2023 (SIC × tracks coverage). Extending SIC coverage (2020–2025 is
  available) and scoring many more origins would tighten every CI and let us test
  whether CV+ML can move from *tying* to *beating* persistence-risk.
- **Finer grid.** The whole product is on the 0.25° ≈ 28 km canonical grid. A finer
  grid (and matching finer forcing) is required before any claim moves from
  strategic/corridor-scale toward navigation-relevant resolution.

## Uncertainty

- **Along/cross ellipse decomposition.** M3 conformal intervals are **isotropic** (one
  radial radius per lead); the `IcebergForecast` contract already carries separate
  `sigma_along_km` / `sigma_cross_km` fields (currently set equal). Decomposing the
  conformal radius into a genuine along/cross ellipse (via the residual covariance in
  the local ENU frame) is future work — real drift error is larger along-track.
- **Conditional / adaptive intervals.** Cross-conformal gives near-nominal *marginal*
  coverage; Mondrian or normalized conformal (conditioning on lead, region or berg
  size) would tighten per-regime coverage.

## Product & routing

- **Real-time data feed.** Everything runs from cached artifacts offline. A live
  ingest of the latest SIC / berg fixes (with the same leakage discipline) would turn
  the demo from a hindcast viewer into an operational nowcast.
- **More vessel classes, calibrated speed curves.** Two speed-in-ice curves (PC5, ~PC3)
  are labelled **ASSUMPTIONS** (M5). Real per-class speed(SIC) data — and more classes —
  would replace the assumed piecewise-linear shapes with measurements.
- **Anisotropic / true-time-optimal routing.** The A\* search uses a FIFO
  time-dependence approximation (LIMITATIONS, M5 §); a full time-expanded graph would
  drop that approximation. Dateline-crossing corridors are also out of scope for the
  current regional scenarios.
- **Triangulated polar-map fill.** The demo draws grid cells as projected quads, which
  leaves faint radial seams near the pole (cosmetic; LIMITATIONS, M6 §). A proper
  triangulated fill would remove them.

> **Hard constraint recorded here so it is not reintroduced:** the product layer uses a
> hand-written FastAPI backend + vendored HTML/JS front end. **No Streamlit / Gradio /
> Dash / Panel / NiceGUI**, ever.
