# PS59 — Antarctic Iceberg Trajectory & Navigation Decision-Support System

*Smart India Hackathon · Problem Statement 59*

## The problem

Ships in the Southern Ocean face two **moving** hazards: drifting icebergs and
seasonal sea ice. Crews need more than a static chart — they need to know *where a
berg will be in a few days*, *how confident that is*, and *which corridor is safer*,
on a laptop, often without a network. PS59 turns real BYU iceberg tracks and NSIDC
sea-ice data into a **short-range iceberg drift forecast**, a **transparent
navigation-risk map**, and a **risk-aware route recommendation** — each with **honest,
calibrated uncertainty**, and each auditable down to the individual cell.

## The solution (one paragraph)

From a canonical gridded ocean **State**, PS59 forecasts each iceberg's position 1–7
days ahead using **constant-velocity + a learned ML residual**, wraps every forecast
in a **berg-disjoint cross-conformal** uncertainty radius, rasterises those forecasts
(plus sea-ice and land/bathymetry) into an **explainable weighted-sum risk map**, and
plans a **risk-aware route** whose benefit is measured on **seeded Monte-Carlo iceberg
worlds** with a *time-independent* encounter metric. The whole thing ships as an
**offline demo**: a hand-written FastAPI backend and a fully-vendored EPSG:3031
polar-map UI over a 1.57 MB bundle of the real cached outputs — **no dashboard
framework, no CDN, no network**. Every number in this README is regenerated from code
into a linked report; the global seed is **59**; distances are WGS84 geodesic km.

> **Honest framing, up front.** This is **strategic, corridor-scale decision support
> on a 0.25° ≈ 28 km grid — not a certified navigation track.** We forecast to **7
> days and no further**. Where our model only *ties* a strong baseline, we say so.

## Architecture

Data → **State** → baselines + causal samples → **CV + ML residual** (+ conformal
uncertainty) → **risk map** → **route planner** → **offline FastAPI + EPSG:3031 UI**.
Full module list and the four typed contracts (`StateSlice`, `IcebergForecast`,
`RiskMap`, `RouteRecommendation`) that pass data between stages are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```
data/ ─▶ State (M1) ─▶ baselines (M2) ─▶ CV+ML+conformal (M3) ─▶ risk map (M4) ─▶ route (M5) ─▶ offline demo (M6)
         StateSlice      splits            IcebergForecast          RiskMap            RouteRecommendation
```

## Data — labelled by what it actually is

We are explicit about which inputs are real time-matched observations, which are
single-day snapshots used as a static climatology, and which are absent. This drives
every modelling choice (see [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) and
[`docs/data_inventory.md`](docs/data_inventory.md)).

| Input | Status | Use |
| --- | --- | --- |
| **BYU iceberg tracks** (191 bergs; 111 in 2020–2023) | ✅ **real** — the training/eval target | drift forecast target + berg-density comparator |
| **NSIDC daily SIC** (CDR G02202 v06r00, 2020–2025) | ✅ **real, time-matched** | sea-ice hazard layer; speed-in-ice input |
| **BEDMAP3** bathymetry / bed / ice mask | ✅ **real, static** (bathymetry is static by nature) | grounding + land/ice-shelf hazard |
| **GLORYS12** currents / SSH | ⚠️ **single-day → static climatology** | physics-baseline **feature** only, flagged as climatology |
| **OSTIA** L4 SST | ⚠️ **single-day → static climatology** | static feature, flagged as climatology |
| **ERA5 wind / pressure** | ❌ **absent as a grid** (only a degenerate single-point series) | omitted from physics; **absorbed by the ML residual** |
| **AMSR / CCI sea-ice thickness (SIT)** | ❌ **absent** (all-NaN in the State) | not used; SIC only |

The clean, real, time-matched anchor is **SIC × tracks, 2020–2023**. Exact filenames
the loaders expect are in [`config/data_manifest.yaml`](config/data_manifest.yaml). The
multi-GB raw datasets are **not** in git; place them under `data/` to rebuild from
scratch (below), or run the demo from the committed bundle with no raw data at all.

## Results — the real numbers (each links to its report)

Full tables, plots and CIs: [`reports/SUMMARY.md`](reports/SUMMARY.md). Every CI
resamples **icebergs**; the headline split is **combined** (unseen bergs, later years).

**M2 — baselines** ([`reports/m2_baselines.md`](reports/m2_baselines.md)): median
position error, combined split.

| lead | persistence | clim-drift | **constant-velocity** | physics | physics skill vs CV |
| --- | --- | --- | --- | --- | --- |
| 1 d | 4.1 km | 4.2 km | **2.3 km** | 3.8 km | −66% (CI −91, −40) |
| 3 d | 11.5 km | 11.7 km | **7.6 km** | 10.8 km | −40% (CI −56, −20) |
| 7 d | 25.5 km | 25.3 km | **20.9 km** | 23.6 km | −11% (CI −31, +8) |

Constant-velocity wins at every lead; the climatology-forced physics model does **not**
beat it (no wind, single-day currents) — expected and reported plainly.

**M3 — ML residual + uncertainty** ([`reports/m3_ml_residual.md`](reports/m3_ml_residual.md)):
on the **combined** split CV+ML is **within noise of constant-velocity at every lead**
(skill −3.4% @1 d to +3.6% @7 d, every 95% CI includes 0). On the **iceberg** split
(unseen bergs, all years) CV+ML **beats CV at leads 2/3/5/7 d** (CIs exclude 0, up to
**+12.7% @7 d**). Uncertainty: naive split-conformal **under-covered** the later-year
bergs (@50≈0.41, @80≈0.73, @90≈0.86); the deployed **berg-disjoint cross-conformal**
restores near-nominal coverage (**@50≈0.51, @80≈0.80, @90≈0.90**).

**M4 — risk map** ([`reports/m4_risk.md`](reports/m4_risk.md)): on the hardened
**berg-disjoint AND later-year** hold-out (`later_2022_2023`, 40 origins, 13 bergs,
1192 pts), pooled matched-AUC:

| risk map | pooled AUC (95% CI) | verdict |
| --- | --- | --- |
| **CV+ML (ours)** | **0.851** [0.810, 0.891] | — |
| persistence-risk | 0.823 [0.765, 0.876] | CV+ML **ties** it (CIs overlap) |
| berg-density climatology | 0.720 [0.655, 0.797] | CV+ML **beats** it (CIs disjoint) |

We **beat density climatology, and only tie persistence** — we do not claim otherwise.
On the strict top-5%/10% area-capture metric, CV+ML (and persistence) **fall below
density at leads 5–7 d**, because the calibrated blob (σ ≈ 20–31 km) is ≈ one grid cell
wide. Reported, not hidden.

**M5 — route planner** ([`reports/m5_route.md`](reports/m5_route.md)): benefit on 500
seeded MC iceberg worlds, four a-priori scenarios (headline metric is
*time-independent*).

| scenario | vessel | feasible | MC P(≥1 enc) sh→rec | Δ enc-prob [95% CI] | +time / +dist |
| --- | --- | --- | --- | --- | --- |
| `iceberg_in_path` | PC5 | yes | 0.260 → 0.000 | **+0.260 [+0.222, +0.298]** | −45 h / +80 km (+10%) |
| `dense_sea_ice` | PC5 | **no** | — | — | walled out (SIC ≥ 0.90) |
| `clear_passage` | PC5 | yes | 0.000 → 0.000 | +0.000 [0, 0] | +0 h / +0 km |
| `dense_sea_ice_icebreaker` | ~PC3 | yes | 0.000 → 0.000 | +0.000 [0, 0] | −17 h / +21 km (+3%) |

One scenario is a **real, CI-supported safety win**; the others are honestly zero,
infeasible, or a vessel-class feasibility contrast (meanR 0.218 → 0.123, but **0**
iceberg benefit). Vessel speed curves are labelled **ASSUMPTIONS**.

## Reproducibility

### Judges' fast path — run the demo with **no raw data** (offline, seconds)

The repository ships the committed **`demo_bundle/`** (1.57 MB of the real cached
outputs), so the offline demo runs straight from a clean clone — no multi-GB datasets,
no model training, no network:

```bash
git clone <this-repo> && cd SIH_59
make setup          # editable install with dev + dashboard deps (Python ≥ 3.11)
make demo           # builds nothing new; serves the committed bundle at http://127.0.0.1:8059/
```

Server ready in **~0.6 s** from the committed bundle (measured; < 30 s target). Walk it
with [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md); if the projector has no browser, use
the fallback screenshots in [`docs/demo_screens/`](docs/demo_screens/).

### Full rebuild — from the raw datasets

To regenerate every artifact from scratch, place the datasets (table above; exact
paths in [`config/data_manifest.yaml`](config/data_manifest.yaml)) under `data/`, then:

```bash
make setup            # editable install with dev + dashboard deps
make test             # full offline suite (regenerates synthetic fixtures itself)
make build-state      # canonical State           -> artifacts/state/
make train-physics    # physics + baselines       -> artifacts/m2/
make eval             # M2 validation report       -> reports/m2_baselines.md
make ml               # ML residual + conformal     -> artifacts/m3/ + reports/m3_ml_residual.md
make risk             # risk map                    -> artifacts/risk/ + reports/m4_risk.md
make harden           # multi-origin later-year hindcast -> updates reports/m4_risk.md
make route            # route planner + MC eval     -> artifacts/route/ + reports/m5_route.md
make demo             # offline end-to-end demo (< 30 s cold)
```

On Windows, run these through Git Bash / `make`, or use the equivalent `python -m …`
commands shown by `make help`. Every target is offline once its inputs are cached;
`make demo` never touches the network. Global seed **59**; deps pinned in
[`pyproject.toml`](pyproject.toml).

## Tech stack

- **Language / core:** Python ≥ 3.11, NumPy, pandas, xarray + netCDF4, SciPy,
  scikit-learn, pyproj / rasterio / rioxarray, Pydantic (typed contracts), PyYAML.
- **Demo backend:** **FastAPI + uvicorn** — a hand-written API. **No dashboard
  framework** (no Streamlit / Gradio / Dash / Panel / NiceGUI anywhere, not even in
  `pyproject.toml`).
- **Demo front end:** hand-written **HTML / JS / CSS**, all assets **vendored**; the
  polar map is a from-scratch **EPSG:3031** transform (`proj3031.js`) — no map library,
  no tiles, no web fonts. Offline is enforced by `test_no_external_urls.py`.
- **Testing:** pytest (**127 tests**, two test trees: `ps59/tests` + `Code/state_builder/tests`).

## Impact — who this helps, and with what (validated claims only)

- **Polar research & resupply vessels** (e.g. PC5-class): a 1–7 day iceberg-drift
  forecast with calibrated uncertainty and a risk-aware corridor recommendation for
  **strategic passage planning** — demonstrated to cut modelled encounter probability
  0.26 → 0.00 on one scenario with a CI-supported margin.
- **Ice-class / icebreaker operators:** **vessel-class decision support** — the planner
  reports when a leg is feasible for a heavier hull but *infeasible* for a PC5, instead
  of faking a route.
- **Coast-guard / maritime authorities:** an **explainable** risk field (every cell
  traceable to named layers and fixed weights) for situational awareness.

This is **decision support and risk-aware routing**, not a certified navigation product,
and not an unqualified "predicts iceberg locations" claim: the hindcast re-scores our
own forecasts, we forecast to 7 days only, and we only *tie* the persistence baseline on
the hardened AUC. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Status & honesty

- Milestones + headline numbers: [`docs/PROGRESS.md`](docs/PROGRESS.md).
- Known limitations (one topic-organised doc): [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).
- Deferred work: [`FUTURE_WORK.md`](FUTURE_WORK.md).
- Submission checklist: [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md).
- License: [MIT](LICENSE) (code). Input datasets are **not** redistributed; the demo
  bundle contains only lossy, derived model outputs — sources credited in the data table.


## Deploy on Vercel

The **`app` service only** (FastAPI backend + vendored front end) can be deployed to Vercel as a single serverless Python function. The `state_builder` pipeline is a build-time data tool and is **not** deployed.

### What's included

| File | Purpose |
|---|---|
| `app.py` (repo root) | Vercel entrypoint — re-exports the FastAPI `app` |
| `vercel.json` | Routes all traffic to the function; bundles `demo_bundle/` and `config/` |
| `requirements.txt` | Lean production deps (~40–50 MB installed; well under the 250 MB limit) |

### One-time setup

1. **Push the repo to GitHub** (or GitLab / Bitbucket).
2. Go to [vercel.com](https://vercel.com) -> **Add New Project** -> import your repo.
3. Vercel auto-detects Python. No framework preset needed — leave it blank.
4. Under **Build & Output Settings**, confirm the root directory is `.` (the repo root).
5. Click **Deploy**. Vercel reads `vercel.json` and `requirements.txt` automatically.

### Exact git commands

```bash
git add app.py vercel.json requirements.txt
git add ps59/api/web/sw.js ps59/tests/test_plan_vs_cached.py .gitignore README.md
git commit -m "feat: Vercel deploy entrypoint, requirements, sw.js v9, /tmp test fix"
git push origin main
```

Vercel picks up the push and redeploys automatically once the repo is connected.

### What to click in Vercel

After the first deploy:
- **Domains** tab: copy your `.vercel.app` URL and test it.
- **Functions** tab: confirm `app.py` appears as a function with maxDuration 60.
- Open `https://<your-url>/health` — you should see status `ok`.

### Known limits

| Limit | Detail |
|---|---|
| **Cold starts** | First request after inactivity takes 3–8 s. Subsequent requests are fast. |
| **No persistent state** | Each invocation is stateless; in-process caches warm only for one container lifetime. |
| **Function timeout** | Set to 60 s in vercel.json. `/plan` typically completes in < 2 s. |
| **No disk writes** | The function runs read-only. Tests now write reports to `/tmp`. |
| **Service worker scope** | `sw.js` is served at `/sw.js`, covering the whole origin. |

### Local dev (unchanged)

```bash
python -m ps59.demo --offline --no-open   # http://127.0.0.1:8059/
uvicorn app:app --reload
```

