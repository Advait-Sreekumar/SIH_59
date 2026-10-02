# PS59 AUDIT — Phase 0: Repository Analysis

**Date:** 2026-10-02  
**Purpose:** Audit the current SIH PS59 prototype to understand the hardcoded routing system and plan conversion to user-driven routing.

---

## Executive Summary

The PS59 prototype is an **Antarctic Iceberg Trajectory & Navigation Decision-Support System** for the Southern Ocean. Currently, it has **4 hardcoded scenarios** defined in `config/route_scenarios.yaml`. The system can compute routes for these predefined cases but does **not** support arbitrary user-selected start/destination points.

**Key Finding:** The system already has a `/plan` API endpoint that computes routes for arbitrary points, but the UI restricts users to the 4 predefined scenarios. The routing core (A* planner, risk field, vessel speed model) is already general-purpose.

---

## 1. Technology Stack

### Backend
- **Language:** Python ≥ 3.11
- **Core dependencies:** NumPy, pandas, xarray, netCDF4, SciPy, scikit-learn, pyproj, rasterio, rioxarray, PyYAML, Pydantic
- **API framework:** FastAPI + uvicorn
- **Routing:** Custom A* implementation over a 16-connected grid graph
- **ML:** scikit-learn (ML residual for iceberg drift forecast)

### Frontend
- **Framework:** None (hand-written vanilla JS)
- **Map rendering:** Custom canvas-based rendering with EPSG:3031 polar projection
- **No external dependencies:** All assets vendored, no CDN, no external fonts

### Data Sources
- **BYU iceberg tracks:** Real training/eval target (191 bergs, 111 in 2020-2023)
- **NSIDC daily SIC:** Real, time-matched sea-ice concentration
- **BEDMAP3:** Static bathymetry/land/ice-shelf mask
- **GLORYS12 currents:** Single-day snapshot used as static climatology
- **OSTIA SST:** Single-day snapshot used as static climatology

---

## 2. Folder Structure

```
SIH_59/
├── ps59/                      # Main Python package
│   ├── api/                   # FastAPI backend
│   │   ├── app.py            # Main FastAPI app with all endpoints
│   │   ├── live_route.py     # REAL route computation for arbitrary points
│   │   ├── bundle.py         # Bundle loader (reads demo_bundle/)
│   │   ├── ports.py          # Reference port locations
│   │   └── web/              # Frontend assets
│   │       ├── index.html    # UI structure
│   │       ├── app.js        # UI controller
│   │       ├── style.css     # Styling
│   │       └── proj3031.js   # EPSG:3031 projection transform
│   ├── contracts/            # Pydantic data contracts
│   ├── demo/                 # Demo build script
│   ├── eval/                 # Evaluation code
│   ├── features/             # Feature engineering
│   ├── ml/                   # ML residual model
│   ├── physics/              # Physics baseline model
│   ├── risk/                 # Risk map construction
│   ├── route/                # Route planning
│   │   ├── demo_scenarios.py # Driver for 4 hardcoded scenarios
│   │   ├── graph.py          # 16-connected grid graph
│   │   ├── planner.py        # A* route planner
│   │   ├── risk_field.py     # Time-dependent risk field
│   │   ├── speed.py          # Vessel speed model
│   │   ├── pareto.py         # Pareto front sweep
│   │   ├── evaluate.py       # Monte-Carlo encounter evaluation
│   │   └── explain.py        # Route explanation generator
│   ├── state/                # State construction
│   └── tests/                # Unit tests
├── config/                   # Configuration files
│   ├── data_manifest.yaml    # Data file locations
│   ├── risk.yaml             # Risk map configuration
│   ├── route.yaml            # Route planner configuration
│   └── route_scenarios.yaml  # THE 4 HARDCODED SCENARIOS
├── data/                     # Raw datasets (not in git)
├── artifacts/                # Cached computation outputs
│   ├── state/                # Canonical State grids
│   ├── m2/                   # Physics baseline outputs
│   ├── m3/                   # ML residual outputs
│   ├── risk/                 # Risk maps
│   └── route/                # Route outputs
├── demo_bundle/              # Committed offline demo bundle (1.57 MB)
│   ├── manifest.json
│   ├── scenarios.json
│   ├── routes_geojson.json
│   ├── route_recs.json
│   ├── forecast_bergs.json
│   ├── coastline.json
│   ├── provenance.json
│   └── risk/                 # Per-lead risk grids (decimated)
├── docs/                     # Documentation
├── reports/                  # Generated reports
└── Code/                     # Legacy state_builder code
```

---

## 3. The 4 Hardcoded Scenarios

**Location:** `config/route_scenarios.yaml`

The scenarios are:

1. **iceberg_in_path** (PC5 vessel)
   - Start: (-61.0, -50.0)
   - Goal: (-63.0, -64.0)
   - Description: Northern Weddell Sea crossing through forecast iceberg cluster
   - Expected: Detour reduces encounter risk

2. **dense_sea_ice** (PC5 vessel)
   - Start: (-68.0, -56.0)
   - Goal: (-72.0, -44.0)
   - Description: Mid-Weddell winter crossing through heavy seasonal pack ice
   - Expected: May be infeasible for PC5 (SIC ≥ 0.90 hard-avoid)

3. **clear_passage** (PC5 vessel)
   - Start: (-61.5, -68.0)
   - Goal: (-63.0, -61.0)
   - Description: Far-western Weddell crossing in confirmed-navigable, berg-free water
   - Expected: Little or no detour (benefit ~ 0)

4. **dense_sea_ice_icebreaker** (Icebreaker vessel)
   - Start: (-60.5, -55.0)
   - Goal: (-63.5, -46.0)
   - Description: Marginal-ice-zone crossing for heavier hull
   - Expected: Feasible for ice-class, PC5 walled out

**How they are used:**
- Loaded by `ps59/route/demo_scenarios.py:_run_scenario()`
- Each scenario is processed through the full pipeline: risk field → graph → planner → Pareto sweep → MC evaluation
- Results cached in `artifacts/route/` and bundled into `demo_bundle/`

---

## 4. How Routing Currently Works

### 4.1 Offline Pipeline (Hardcoded Scenarios)

**Entry point:** `ps59/route/demo_scenarios.py:main()`

Flow:
1. Load risk field from `artifacts/risk/risk_maps.npz`
2. Load vessel speed model from `config/route.yaml`
3. For each scenario in `config/route_scenarios.yaml`:
   - Extract start/goal coordinates
   - Build grid graph with spatial window around start/goal
   - Snap points to nearest navigable cell
   - Run Pareto sweep (shortest, fastest, risk-aware with varying λ)
   - Select recommended λ using rule from config
   - Evaluate on Monte-Carlo iceberg worlds
   - Generate explanation
   - Write GeoJSON (EPSG:4326 + EPSG:3031) and RouteRecommendation contract
4. Write outputs to `artifacts/route/`
5. Generate report in `reports/m5_route.md`

### 4.2 Runtime API (Demo Bundle)

**Entry point:** `ps59/api/app.py:create_app()`

The FastAPI app serves two modes:

**Mode A: Cached Scenario Routes (current UI)**
- Endpoints: `/scenarios`, `/routes/{id}`, `/metrics/{id}`, `/explain/{id}`
- These read from pre-computed bundle files
- UI restricts users to selecting from the 4 scenarios

**Mode B: Live Route Computation (hidden capability)**
- Endpoint: `POST /plan`
- Implemented in `ps59/api/live_route.py:plan_voyage()`
- Accepts: `{start: {lat, lon}, goal: {lat, lon}, vessel_class: string}`
- Computes: REAL A* route between arbitrary points using the bundle's decimated grids
- Returns: Shortest, fastest, recommended routes with metrics and explanation
- **Current limitation:** UI does not expose this endpoint; validation prevents using it

### 4.3 The Routing Core (General-Purpose)

**Graph:** `ps59/route/graph.py`
- 16-connected grid (8 king + 8 knight moves)
- Nodes: ocean cells (land/ice-shelf blocked)
- Edge weights: WGS84 geodesic distance in km
- Supports spatial windowing for performance
- Wraps longitude at ±180 (global grid)

**Planner:** `ps59/route/planner.py:plan()`
- A* with admissible heuristic (geodesic / geodesic/v_max)
- Objectives: shortest, fastest, risk_aware
- Time-dependent: risk and speed evaluated at ETA
- Hard-avoid: SIC ≥ threshold, risk > cap
- Returns: Route with waypoints, distance, time, risk exposure

**Risk Field:** `ps59/route/risk_field.py`
- Time-indexed (lead days: 0, 1, 2, 3, 5, 7)
- Interpolates between leads
- Returns risk and confidence at any (cell, eta_h)
- Layers: iceberg_encounter, sea_ice, static (weighted sum)

**Vessel Speed:** `ps59/route/speed.py`
- Piecewise-linear SIC → speed curve
- Different curves per vessel class (PC5, icebreaker)
- Hard-avoid SIC threshold per class

---

## 5. How the Model is Invoked

### 5.1 ML Model (Iceberg Drift Forecast)

**Location:** `ps59/ml/`

**Training:** `python -m ps59.ml.train`
- Takes constant-velocity forecast as baseline
- Learns residual using features: SIC, currents, SST, berg properties
- Uses cross-conformal prediction for uncertainty intervals
- Outputs: forecast_bergs.json with per-lead positions and sigma

**Inference:**
- ML model is **not invoked at request time**
- All forecasts are pre-computed and cached in the bundle
- Risk map uses these cached forecasts to compute encounter probability

### 5.2 Risk Map (Model Output)

**Location:** `ps59/risk/risk_field.py`

**Construction:** `python -m ps59.risk.build`
- Takes ML forecasts + SIC + static hazards
- Runs Monte-Carlo sampling of forecast uncertainty
- Computes encounter probability per cell per lead
- Combines layers with weighted sum
- Outputs: risk_maps.npz (per-lead risk, confidence, layer stacks)

**Runtime:**
- Risk field is reconstructed from bundle's decimated grids
- Interpolates between leads based on ETA
- No ML inference at request time

---

## 6. Data Files

### Raw Data (not in git, placed in `data/`)
- `data/sic/` — NSIDC daily SIC netCDF files
- `data/bed/` — BEDMAP3 bathymetry
- `data/consolidated_database_v8.0/` — BYU iceberg tracks
- `data/cmems_mod_glo_phy_my_*.nc` — GLORYS12 currents
- `data/METOFFICE-GLO-SST-L4-REP-OBS-SST_*.nc` — OSTIA SST

### Cached Artifacts (in `artifacts/`)
- `artifacts/state/state_*.nc` — Canonical State (land, bathy, SIC by day)
- `artifacts/m2/` — Physics baseline outputs
- `artifacts/m3/` — ML residual outputs
- `artifacts/risk/risk_maps.npz` — Per-lead risk maps
- `artifacts/risk/forecast_bergs.json` — Iceberg forecasts with sigma
- `artifacts/route/run.json` — Full scenario run results
- `artifacts/route/route_recs.json` — RouteRecommendation contracts
- `artifacts/route/route_*_4326.geojson` — Routes in WGS84
- `artifacts/route/route_*_3031.geojson` — Routes in polar projection

### Demo Bundle (committed, 1.57 MB)
- `demo_bundle/manifest.json` — Bundle metadata
- `demo_bundle/scenarios.json` — Scenario cards
- `demo_bundle/routes_geojson.json` — Route geometries
- `demo_bundle/route_recs.json` — Route recommendations
- `demo_bundle/forecast_bergs.json` — Iceberg forecasts
- `demo_bundle/coastline.json` — Land/ice-shelf mask (base64)
- `demo_bundle/provenance.json` — Data/model origins
- `demo_bundle/risk/lead_*.json` — Decimated per-lead risk/SIC/confidence (base64)

---

## 7. Current Limitations (User-Driven Routing)

### UI Restrictions
- `ps59/api/web/app.js:activateVoyage()` validates that user input matches one of the 4 hardcoded scenarios
- If coordinates don't match exactly, it shows error: "This offline bundle can display only its real precomputed scenario route"
- The `/plan` endpoint exists but is not called by the UI

### Backend Capabilities
- **✅ Already supports arbitrary start/goal** via `POST /plan`
- **✅ Already validates points against grid bounds**
- **✅ Already snaps to nearest navigable cell**
- **✅ Already returns shortest, fastest, recommended routes**
- **✅ Already provides explanation text**
- **❌ No geocoding (place name → coordinates)**
- **❌ No reverse geocoding (coordinates → place name)**
- **❌ No map tiles (only grid-based rendering)**
- **❌ No draggable pins or click-to-place in current UI**
- **❌ No autocomplete for location search**

### Model Limitations
- ML model is **pre-computed**, not real-time
- Risk field is **time-indexed to 7 days**, not real-time
- SIC is **climatology for demo**, not real-time
- No live iceberg tracking
- All forecasts are based on t0 = 2020-07-01 (demo snapshot)

---

## 8. Implementation Plan

### Phase 1: Dynamic Routing Core ✅ (Partially Done)
**Status:** The core routing system is already general-purpose. The `/plan` endpoint computes routes for arbitrary points.

**Remaining work:**
- [ ] Expose `/plan` endpoint in the UI (remove validation that restricts to hardcoded scenarios)
- [ ] Add error handling for out-of-region points, no nearby road, disconnected graph
- [ ] Remove hardcoded scenarios from runtime code (keep as test fixtures only)
- [ ] Add unit tests for the `/plan` endpoint with random start/end pairs
- [ ] Benchmark route computation time (target: < 2 seconds)

**Note:** The current system already uses a grid graph, not OpenStreetMap. This is appropriate for the Antarctic use case where road networks don't exist. The "road graph" concept maps to the ocean grid with navigable cells.

### Phase 2: Model Integration ✅ (Already Done)
**Status:** The model is already integrated into the cost function via the risk field.

**Current implementation:**
- Risk field combines ML forecast outputs (iceberg encounter) with SIC and static hazards
- Cost function: `travel_h + lambda * (risk * travel_h)`
- Explanation payload already provided via `/explain/{id}` and in `/plan` response

**Remaining work:**
- [ ] Ensure explanation payload is included in `/plan` response (already partially done)
- [ ] Add more detailed explanation features (e.g., "12% faster, avoids 2 high-risk segments")
- [ ] Document the ML residual model's accuracy and limitations

### Phase 3: Location Input UI
**Status:** UI has coordinate inputs but no geocoding or rich map interaction.

**Required work:**
- [ ] Integrate Nominatim/Photon for place name autocomplete (with caching and rate limiting)
- [ ] Add "Use my location" button (already exists but needs improvement)
- [ ] Add click-to-place on the map (partially exists for destination only)
- [ ] Add draggable pins for start and destination
- [ ] Add swap button for start/destination
- [ ] Replace custom canvas map with MapLibre GL or Leaflet for better interaction
- [ ] Show color-coded route polylines (already exists but limited)
- [ ] Add comparison card (distance, ETA, key stats)
- [ ] Add turn-by-turn directions (currently just waypoints)
- [ ] Ensure mobile responsiveness

**Major change:** The current EPSG:3031 polar projection is custom-built. Switching to MapLibre/Leaflet would require either:
- Using a polar projection plugin, or
- Switching to Web Mercator (less accurate for polar regions)

### Phase 4: Offline Mode
**Status:** The system is already designed for offline use (demo bundle).

**Current capabilities:**
- All data bundled locally (1.57 MB)
- No network calls at runtime
- FastAPI serves from bundle

**Required work:**
- [ ] Add "Download region for offline use" flow with size estimate and progress bar
- [ ] Cache map tiles (PMTiles/MBTiles or service worker + IndexedDB)
- [ ] Add small local place index for offline geocoding
- [ ] Implement fallback order: online → cached → error
- [ ] Show online/offline badge in UI
- [ ] Test with network disabled

### Phase 5: Differentiators
**Status:** Not implemented.

**Required work (in order):**
1. [ ] "Avoid this road" tap with live rerouting
2. [ ] Multilingual UI (English, Hindi, +1-2 regional languages) and voice guidance via Web Speech API
3. [ ] Accessibility: high contrast, large touch targets, screen-reader labels
4. [ ] Scenario simulator (flood, closure, accident) for demo
5. [ ] Analytics dashboard, shareable link/QR, GPX export

---

## 9. Key Differences from Task Description

The task description assumes a road-based routing system (OpenStreetMap, OSRM, Valhalla). However, PS59 is an **ocean routing system** for Antarctica. Key differences:

1. **No road network:** Uses a grid graph over ocean cells instead of OSM roads
2. **No map tiles needed:** Polar region has no standard map tile coverage; custom grid rendering is appropriate
3. **No place names:** Antarctica has few named locations; geocoding is less relevant
4. **Domain-specific hazards:** Risk field includes sea ice, iceberg forecasts, bathymetry—not traffic or road conditions
5. **Demo region:** Southern Ocean (60°S–90°S), not a city

**Adaptation needed:**
- Replace "road graph" with "ocean grid graph" (already exists)
- Replace "OSM/OSRM" with existing A* planner over grid
- Replace "city-scale" with "regional ocean-scale"
- Keep the spirit of the task (user-driven routing) but adapt to the domain

---

## 10. Acceptance Criteria Adaptation

Original criteria adapted for PS59:

- [ ] Any 5 random start/end pairs in the region return valid routes via the API (integration test)
  - **Feasible:** Grid covers entire Southern Ocean (60°S–90°S), `/plan` already works for arbitrary points

- [ ] The 4 original cases are reproduced by the generalized router (fixture tests pass)
  - **Feasible:** Use the 4 scenarios as test fixtures for the `/plan` endpoint

- [ ] Route computation under 2 seconds for city-scale graphs
  - **Adapted:** Route computation under 2 seconds for regional ocean grids (current windowing should achieve this)

- [ ] With the network disabled, a route in the downloaded region still works
  - **Feasible:** System is already offline-first; just need to formalize the download flow

- [ ] Blocking a segment triggers a different route
  - **Feasible:** Add "avoid this cell" feature to the planner

- [ ] Unit tests cover the cost function, the router, and input validation
  - **Partially done:** Tests exist in `ps59/tests/`; need to add `/plan` endpoint tests

- [ ] No API keys in the repo
  - **Current status:** ✅ No API keys used (all data is local)

- [ ] Setup works from a clean clone in 5 commands or fewer
  - **Current status:** ✅ `make setup && make demo` (2 commands)

---

## 11. Next Steps

**Immediate (Phase 0 complete):**
1. Create this AUDIT.md document ✅
2. Proceed to Phase 1 implementation

**Phase 1 priority:**
1. Remove UI restriction to hardcoded scenarios
2. Expose `/plan` endpoint in the UI
3. Add comprehensive tests for `/plan` endpoint
4. Benchmark performance
5. Keep 4 scenarios as test fixtures

**Critical decision point:**
Should we switch from the custom EPSG:3031 canvas map to MapLibre GL/Leaflet?
- **Pros:** Better map interaction, draggable pins, standard tile support
- **Cons:** Polar projection support is limited, would lose custom polar rendering
- **Recommendation:** Keep custom map for polar accuracy, enhance interaction with additional UI controls

---

## Appendix: Key Files Reference

| File | Purpose |
|------|---------|
| `config/route_scenarios.yaml` | The 4 hardcoded scenarios |
| `ps59/route/demo_scenarios.py` | Driver for hardcoded scenarios |
| `ps59/api/app.py` | FastAPI app with `/plan` endpoint |
| `ps59/api/live_route.py` | Real route computation for arbitrary points |
| `ps59/api/web/app.js` | UI controller (restricts to scenarios) |
| `ps59/route/graph.py` | Grid graph construction |
| `ps59/route/planner.py` | A* route planner |
| `ps59/route/risk_field.py` | Time-dependent risk field |
| `ps59/route/speed.py` | Vessel speed model |
| `demo_bundle/` | Offline demo bundle (1.57 MB) |
