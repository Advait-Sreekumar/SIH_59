# PS59 — Progress Log

Antarctic Iceberg Trajectory & Navigation Decision-Support System.
Milestone-by-milestone status. Numbers here are regenerated from code, never
hand-edited (`make train-physics` → `artifacts/m2/`, `make eval` → `reports/`).

## M1 — Foundation + real-data State ✅ (approved)

- Canonical gridded **State** builder (EPSG:4326, 0.25°, 121×1440), real-data
  adapters (icebergs, ocean currents/SSH, SST, SIC, bathymetry), provenance +
  validity masks, QC report. `python -m ps59.state.build_real`.
- Honest data inventory (`docs/data_inventory.md`) and limitations
  (`docs/LIMITATIONS.md`). 37 State-builder tests passing.

## M2 — QC, baselines, climatology-forced drift, leakage-proof validation ✅

**Housekeeping:** git repo initialised, M1 tagged `m1-foundation`, `.gitignore`
for data/artifacts/caches, stale `d:/SIH/` README paths fixed, `make test` green
from a clean checkout (fixtures regenerated offline by `conftest.py`).

**Track QC & dataset** (`ps59/physics/qc.py`, `dataset.py`): dedup, unphysical-jump
removal, gap/breakup segmentation, grounded-berg exclusion — all counted. Raw
**111 bergs / 67,576 fixes → 56 bergs / 117 segments / 20,675 fixes** (see
LIMITATIONS item 6). Samples are (berg, t0, lead) with leads **1/2/3/5/7 days**,
geodesic (WGS84) distances throughout.

**Baselines** (`baselines.py`): persistence; constant-velocity (last-N-days ENU
velocity, N tuned on train → **N=2d**); per-cell/season climatological drift
(train only).

**Physics** (`drift.py`): empirical free-drift transfer
`v_iceberg = a_w·R(θ)·v_current·(1 − a_ice·SIC)`, forced by a single-day GLORYS
current climatology + monthly NSIDC SIC climatology (train years only), **no
wind**. 3 coefficients fitted on **train only** (Nelder-Mead, seed 59):
`a_w ≈ 0.26–0.30`, `θ ≈ 0–3°`, `a_ice = 0.0` (SIC term added nothing).

**Validation** (`dataset.py`, `eval/metrics.py`): three leakage-proof splits
(time / iceberg / combined), `assert_no_leakage`, berg-level bootstrap CIs,
paired skill-vs-CV CIs.

### Headline (combined split — unseen bergs, later years), median position error

| lead | persistence | clim-drift | **constant-velocity** | physics | physics skill vs CV |
| --- | --- | --- | --- | --- | --- |
| 1 d | 4.3 km | 4.5 km | **1.9 km** | 4.1 km | −115% (CI −131,−70) |
| 2 d | 8.4 km | 8.7 km | **4.4 km** | 7.9 km | −79% (CI −92,−47) |
| 3 d | 12.3 km | 12.8 km | **6.9 km** | 11.6 km | −66% (CI −80,−27) |
| 5 d | 20.5 km | 20.6 km | **12.7 km** | 19.1 km | −49% (CI −68,−11) |
| 7 d | 29.1 km | 28.5 km | **19.2 km** | 26.5 km | −36% (CI −60,+1) |

**What works:** constant-velocity is the strong model at every lead; physics
beats persistence and climatological drift (best *no-history* predictor).
**What doesn't:** physics does **not** beat constant-velocity — expected, because
it has no wind and uses static-climatology currents. Full tables + plot +
interpretation in `reports/m2_baselines.md`.

**M3 groundwork (built, not trained):** tested feature builder
(`ps59/features/ml_features.py`) — recent velocity/heading, size, SIC-at-berg,
distance-to-coast, bathymetry, season, and physics-predicted displacement.

## M3 — ML residual (next, pending approval)

Learn the wind + time-varying-current residual that neither static-climatology
physics nor constant-velocity captures, on top of the M2 features and splits.
Deferred from earlier: AMSR monthly SIT channel, `ice_shelf_mask` refinement.
