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
removal, gap/breakup segmentation — all counted. Raw **111 bergs / 67,576 fixes →
111 bergs / 284 segments / 67,546 fixes**. Grounded/stationary bergs are no longer
dropped by a whole-track rule; instead each **(berg, t0, lead) sample** is kept only
if the berg was drifting in the **trailing window ending at t0** (past-only, causal):
threshold **1.0 km/day / 5 d** → **331,499 samples built → 140,235 kept**, with only
**1** effectively-grounded berg reported separately (see `FUTURE_WORK.md` and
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
| 1 d | 4.1 km | 4.2 km | **2.3 km** | 3.8 km | −66% (CI −91,−40) |
| 2 d | 7.9 km | 8.0 km | **4.9 km** | 7.3 km | −50% (CI −68,−29) |
| 3 d | 11.5 km | 11.7 km | **7.6 km** | 10.8 km | −40% (CI −56,−20) |
| 5 d | 18.7 km | 18.6 km | **13.9 km** | 17.6 km | −24% (CI −45,−3) |
| 7 d | 25.5 km | 25.3 km | **20.9 km** | 23.6 km | −11% (CI −31,+8) |

**What works:** constant-velocity is the strong model at every lead; physics
beats persistence and climatological drift (best *no-history* predictor).
**What doesn't:** physics does **not** beat constant-velocity — expected, because
it has no wind and uses static-climatology currents. Full tables + plot +
interpretation + causal-inclusion sensitivity sweep in `reports/m2_baselines.md`.

**M3 groundwork (built, not trained):** tested feature builder
(`ps59/features/ml_features.py`) — recent velocity/heading, size, SIC-at-berg,
distance-to-coast, bathymetry, season, and physics-predicted displacement.

## M3 — ML residual (next, pending approval)

Learn the wind + time-varying-current residual that neither static-climatology
physics nor constant-velocity captures, on top of the M2 features and splits.
Deferred from earlier: AMSR monthly SIT channel, `ice_shelf_mask` refinement.
