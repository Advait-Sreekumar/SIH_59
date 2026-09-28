# PS59 — Future Work (deferred, deliberately out of scope for the MVP)

Honest scoping: these are known, worthwhile extensions we chose **not** to build
for the hackathon MVP, with the reason each is deferred. Nothing here is required
for the M1–M3 claims to hold; each is additive.

## Modelling

- **Grounded-berg release dynamics.** The current pipeline decides *per sample*
  whether a berg was drifting in the trailing window ending at t0 (causal). It does
  **not** predict whether a *currently grounded* berg will stay grounded, nor *when*
  it will release and resume free drift. Grounding/ungrounding depends on keel
  depth vs bathymetry, tides, and basal melt — outside a free-drift transfer model.
  Effectively-grounded bergs are reported as a separate set, never silently dropped.
- **Gridded wind forcing (ERA5).** Wind is currently absorbed by the ML residual
  because only a single-point ERA5 timeseries is available, not a lat/lon grid
  (LIMITATIONS item 1). A real gridded ERA5 subset would let the physics baseline
  carry an explicit wind-drag term and would sharpen the residual target.
- **Time-varying currents.** GLORYS is used as a single-day climatology
  (LIMITATIONS item 2). Time-matched daily currents would remove the largest known
  source of physics error.
- **AMSR monthly sea-ice thickness (SIT).** `sit` is still `NaN` in the State
  (LIMITATIONS item 3); only SIC (concentration) is used. A monthly SIT channel is
  a natural added feature/forcing.
- **Ice-shelf mask refinement.** `ice_shelf_mask` is all-zero in M1
  (LIMITATIONS item 5); classification from `bm3_masks.tif` would improve
  coast/shelf-aware features and hazard zones.

## Uncertainty

- **Along/cross ellipse decomposition.** M3 conformal intervals are **isotropic**
  (a single radial radius per lead), and the `IcebergForecast` contract is populated
  with `sigma_along_km = sigma_cross_km = sigma_km` accordingly. Real drift error is
  anisotropic (larger along-track than cross-track); decomposing the conformal
  radius into a genuine along/cross ellipse (e.g. via the residual covariance in the
  local ENU frame) is future work. The contract already carries the separate fields.
- **Conditional / adaptive intervals.** Split-conformal gives marginal coverage;
  Mondrian or normalized conformal (conditioning on lead, region, or berg size)
  would tighten per-regime coverage where it is currently loose.

## Product (M4–M6, not started)

- Risk map, route planner, and the offline FastAPI + custom polar-map frontend
  (EPSG:3031, vendored JS/CSS, tile-free basemap, `make demo` < 30 s). **No
  Streamlit/Gradio/Dash** — this is a hard constraint recorded here so it is not
  reintroduced.
