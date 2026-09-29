# PS59 — Architecture

How the pipeline fits together, module by module, and the **typed contracts** that
pass data between stages. Contracts are Pydantic models in `ps59/contracts/`;
downstream stages validate against them rather than importing upstream code, so each
stage can be regenerated or replaced independently.

## Data flow (one direction, each arrow a typed contract)

```
 real data/ (BYU tracks, NSIDC SIC, GLORYS, OSTIA, BEDMAP3)
        │
        ▼   ps59.state.build_real
 ┌─────────────────┐
 │  Canonical State│  EPSG:4326, 0.25°, 121×1440, per-var validity + provenance
 │   (StateSlice)  │
 └─────────────────┘
        │ StateSlice
        ▼   ps59.physics (qc → dataset → baselines, drift) + ps59.features
 ┌─────────────────┐
 │  Baselines +    │  persistence · constant-velocity(N) · clim-drift · physics
 │  causal samples │  leakage-proof splits (time / iceberg / combined)
 └─────────────────┘
        │
        ▼   ps59.ml (model → conformal → forecast_map)
 ┌─────────────────┐
 │  CV + ML residual│  + berg-disjoint cross-conformal σ per lead
 │ (IcebergForecast)│
 └─────────────────┘
        │ IcebergForecast
        ▼   ps59.risk (layers → combine → build; hindcast, harden)
 ┌─────────────────┐
 │  Risk map        │  3 traceable layers · YAML-weighted sum · explain()
 │   (RiskMap)      │
 └─────────────────┘
        │ RiskMap (per lead)
        ▼   ps59.route (graph → speed → risk_field → planner → evaluate)
 ┌──────────────────────┐
 │  Route recommendation │  A* (time+λ·risk) · MC iceberg worlds · benefit
 │ (RouteRecommendation) │
 └──────────────────────┘
        │
        ▼   ps59.demo.build_bundle → ps59.api (FastAPI) → ps59/api/web (EPSG:3031 UI)
 ┌─────────────────┐
 │ Offline demo     │  1.57 MB bundle · 127.0.0.1 · vendored HTML/JS polar map
 └─────────────────┘
```

There is **no dashboard framework** (Streamlit / Gradio / Dash / Panel / NiceGUI)
anywhere in the stack — the demo layer is a hand-written FastAPI backend plus a
vendored HTML/JS front end. See [`LIMITATIONS.md`](LIMITATIONS.md) for why each stage
is scoped the way it is.

## Modules by stage

| Stage | Modules | Entry point |
| --- | --- | --- |
| **State (M1)** | `ps59/state/build_real.py`; `Code/state_builder/*` adapters | `python -m ps59.state.build_real` |
| **QC + samples + baselines (M2)** | `ps59/physics/{qc,dataset,baselines,drift,train}.py`, `ps59/features/ml_features.py`, `ps59/eval/{metrics,report}.py` | `make train-physics` → `make eval` |
| **ML residual + uncertainty (M3)** | `ps59/ml/{model,conformal,forecast_map,train,report}.py` | `make ml` |
| **Risk map (M4)** | `ps59/risk/{layers,combine,build,hindcast,harden,report}.py`, `config/risk.yaml` | `make risk`, `make harden` |
| **Route planner (M5)** | `ps59/route/{graph,speed,risk_field,planner,pareto,evaluate,explain,demo_scenarios,report}.py`, `config/route.yaml` | `make route` |
| **Offline demo (M6)** | `ps59/demo/{build_bundle,__main__}.py`, `ps59/api/{app,bundle}.py`, `ps59/api/web/*` | `make demo` |
| **Contracts (all)** | `ps59/contracts/{state,forecast,risk,route}.py` | validated in every stage's tests |

## The four contracts

Each is the single hand-off between stages. Only the load-bearing fields are shown;
see `ps59/contracts/` for the full definitions and validators.

### `StateSlice` — one time step of the canonical grid (`contracts/state.py`)
- `time`, `grid: GridSpec` (frozen EPSG:4326, 0.25°, 121×1440, lat ∈ [−90, −60]).
- `variables: {sic, sit, sst, ocean_u/v, wind_u/v, temperature, pressure} → (121,1440)`.
- `validity: {valid_<var>} → (121,1440) ∈ {0,1}` and `land_mask`.
- `units`, `provenance` (per-var source + whether real / climatology / clamped).
- `.sample(var, lat, lon)` → nearest-cell value (NaN outside grid). Downstream loads a
  slice via `StateSlice.from_dataset` and never imports builder code.

### `IcebergForecast` — probabilistic track for one berg (`contracts/forecast.py`)
- `iceberg_id`, `origin_time/lat/lon`, `size_km2`, `model_name`, `seed=59`.
- `track: List[TrajectoryPoint]`, each with `lead_time_h`, `time`, `lat/lon`, and the
  uncertainty triple `sigma_along_km`, `sigma_cross_km`, `sigma_km` (currently
  isotropic: along = cross = σ, the cross-conformal radius@68.3%).
- `uncertainty_method`; validator enforces **non-decreasing** lead times.

### `RiskMap` — gridded, explainable hazard field (`contracts/risk.py`)
- `time`, `grid`, `lead_time_h`.
- `total_risk: (121,1440) ∈ [0,1]`, `layers: {iceberg_encounter, sea_ice, static} →
  (121,1440)`, `weights: {layer → w}` (0.60 / 0.25 / 0.15), `provenance`.
- `.explain(lat, lon)` → per-layer **weighted** contributions that reconstruct
  `total_risk` at that cell (before the [0,1] clip) — the traceability guarantee.

### `RouteRecommendation` — router → viewer (`contracts/route.py`)
- `scenario_id`, `origin_time`, `start`/`goal: Waypoint`.
- `recommended` / `baseline_shortest: List[Waypoint]` (each carries
  `cumulative_distance_km`, `cumulative_risk`, `eta_h`).
- Benefit fields: `recommended/baseline_distance_km`, `recommended/baseline_total_risk`,
  `risk_reduction_pct`, `distance_overhead_pct`, plus a human-readable `explanation`
  and `provenance`. (The **headline** safety metric — MC P(≥1 encounter) with its CI —
  is computed in `ps59/route/evaluate.py` and carried alongside in `run.json`.)

## Determinism & offline guarantees

- Global seed **59** (`ps59.RANDOM_SEED`); all Monte-Carlo (forecast blobs, risk
  encounter layer n=400, route eval n=500 worlds) is seeded and order-independent.
- Every artifact caches under `artifacts/`; every report regenerates from that cache.
- The demo binds `127.0.0.1` only, reads solely the committed `demo_bundle/`, and
  `test_no_external_urls.py` fails the build if any web asset references a non-localhost
  URL.
