# PS59 — Antarctic Iceberg Trajectory & Navigation Decision-Support System

Real-data iceberg drift forecasting and navigation risk support for the Antarctic
(Smart India Hackathon, PS59). Trajectories are learned and validated on the BYU
Antarctic Iceberg Database with strict leakage-proof splits; every number in the
reports is regenerated from code (`make …`), never hand-entered. Distances are
WGS84 geodesic km; the global random seed is **59** throughout.

Pipeline (milestones): canonical gridded **State** (M1) → track QC + physics/
constant-velocity **baselines** (M2) → **ML residual + conformal uncertainty**
(M3) → **risk map** (M4) → route planner (M5) → FastAPI + offline EPSG:3031
front end (M6). No Streamlit/Gradio/Dash anywhere.

## Reproducibility — clean checkout to `make demo`

The `data/` folder is **not** in git (multi-GB real datasets). Place the datasets
below under `data/`, then run:

```bash
# 1. Editable install with dev dependencies (Python ≥ 3.10)
make install                       # == python -m pip install -e ".[dev]"

# 2. Verify the environment (offline; regenerates synthetic fixtures itself)
make test                          # full suite, currently 127 tests

# 3. Build artifacts from the real data in data/ (each caches under artifacts/)
make build-state                   # canonical State  -> artifacts/state/
make train-physics                 # physics + baselines -> artifacts/m2/
make eval                          # M2 validation report -> reports/
make ml                            # ML residual + conformal -> artifacts/m3/ + reports/m3_ml_residual.md
make risk                          # risk map -> artifacts/risk/ + reports/m4_risk.md

# 4. Offline end-to-end demo from cached artifacts (no network, cold start < 30 s)
make demo                          # == python -m ps59.demo --offline
```

On Windows, run these through Git Bash / `make`, or use the equivalent
`python -m …` commands shown by `make help`. Every build target is offline once
its artifacts are cached; `make demo` never touches the network.

### Offline demo (M6) — FastAPI + custom EPSG:3031 front end

`make demo` builds a compact bundle (`demo_bundle/`, **1.57 MB**, regenerable and
git-ignored) from the cached artifacts, then serves a hand-written FastAPI backend
+ **fully-vendored** HTML/JS polar-map UI on `http://127.0.0.1:8059/`. **No
dashboard framework** (no Streamlit/Gradio/Dash), **no CDN / online tiles / web
fonts** — a test (`test_no_external_urls.py`) fails the build if any external URL
appears. Everything the UI shows is decoded from **real cached model outputs**;
nothing is hand-entered. Server ready in **~3.6 s cold / ~0.6 s cached** (measured,
< 30 s target); usable at 1280×720 with no scrolling. Walkthrough + Q&A:
[`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md); fallback screenshots in
[`docs/demo_screens/`](docs/demo_screens/).

### Datasets to place in `data/`

Full provenance, dimensions and CRS for each file are in
[`docs/data_inventory.md`](docs/data_inventory.md); the modelling consequences of
the real (disjoint, partly single-day) coverage are in
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md). Minimum set for the M1–M4 pipeline:

| Path under `data/` | What it is | Source |
|---|---|---|
| `data/stats_database_v7.1/*.csv` | BYU per-iceberg tracks (191 bergs, 1989–2023) — **the training/eval target** | BYU / NIC Antarctic Iceberg Database (Budge & Long) |
| `data/sic/sic_pss25_YYYYMMDD-YYYYMMDD_v06r00.nc` | Daily sea-ice concentration 2020–2025 | NOAA/NSIDC CDR G02202 v06r00 (DOI 10.7265/b18j-z797) |
| `data/bed/bedmap3.nc` | Bathymetry / bed / ice mask (500 m, EPSG:3031) | BEDMAP3, British Antarctic Survey (CC-BY-4.0) |
| `data/cmems_mod_glo_phy_my_0.083deg_P1D-m_*.nc` | GLORYS12 currents/SSH (single-day → **static current climatology only**) | Copernicus Marine (CMEMS) GLORYS12 reanalysis |
| `data/METOFFICE-GLO-SST-L4-REP-OBS-SST_*.nc` | OSTIA L4 SST (single-day → static climatology feature) | Copernicus Marine (CMEMS) / Met Office OSTIA |
| `data/sit/…` *(optional)* | Sea-ice thickness (sparse, product-dependent) | ESA-CCI / AMSR / SMOS+CS2 (auxiliary channel) |

The exact filenames the loaders expect are declared in
[`config/data_manifest.yaml`](config/data_manifest.yaml). Wind/pressure forcing is
**not** available as a grid (the ERA5 file is a degenerate single-point time
series), so the physics baseline omits the explicit wind-drag term and the ML
residual absorbs it — see LIMITATIONS.

## Status

Milestone status and headline numbers: [`docs/PROGRESS.md`](docs/PROGRESS.md).
Honest limitations: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md). Deferred work:
[`FUTURE_WORK.md`](FUTURE_WORK.md).
