# PS59 — Antarctic State Builder (Stage 1)

Standardized Spatio-Temporal Environmental State Builder for the PS59 Antarctic Predictive System.

---

## 1. Executive Summary & Purpose

The **State Builder** is the foundational data harmonization pipeline for the PS59 Antarctic project. It transforms heterogeneous, multi-resolution, multi-projection raw Antarctic observational and reanalysis datasets into a unified, clean, and rigorously standardized **spatio-temporal Antarctic state (`state.nc`)**.

Downstream modules (**Task 1: Sea-Ice Forecasting**, **Task 2: Iceberg Trajectory Forecasting**, and **Task 3: Risk & Navigation**) consume this standardized state directly without needing knowledge of raw dataset projections, file formats, unit conversions, or regridding algorithms.

```
RAW DATASETS
  ├── NSIDC G02202 V6 (SIC)
  ├── Copernicus OSTIA (SST)
  ├── Copernicus GLORYS12V1 (Ocean U/V)
  ├── ERA5 Single Levels (Wind U/V)
  ├── SCAR ADD v7.12 (Land/Ice Shelf Masks)
  ├── BEDMAP3 (Bathymetry)
  └── BYU/NIC Database v8 (Iceberg Tracks)
        │
        ▼
   STATE BUILDER (Pipeline, QC, Alignment, Masking)
        │
        ▼
STANDARDIZED ANTARCTIC STATE (`state.nc`)
        │
   ┌────┴───────────────────────────┐
   ▼                                ▼
Task 1: Sea-Ice Forecasting     Task 2: Iceberg Forecasting
(ConvLSTM / Spatio-Temporal)   (Lagrangian Physics + Drift)
   │                                │
   └───────────────┬────────────────┘
                   ▼
       Task 3: Risk & Navigation (A* Routing, API, Dashboard)
```

---

## 2. Supported Datasets & Scientific Specifications

| Domain | Dataset Name | Variable | Raw Resolution | Raw Projection | Target Variable | Units | Target Range | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SIC** | NSIDC G02202 V6 CDR | `cdr_sea_ice_conc` | 25 km | Polar Stereo (EPSG:3976) | `sic` | `fraction` | [0.0, 1.0] | Dynamic / Ingested |
| **SST** | Copernicus OSTIA | `analysed_sst` | 0.05° (~5.5 km) | Lat-Lon (EPSG:4326) | `sst` | `K` | [270.0, 315.0] | Dynamic / Ingested |
| **Ocean U/V**| Copernicus GLORYS12V1 | `uo`, `vo` (surface) | 1/12° (~9 km) | Lat-Lon (EPSG:4326) | `ocean_u`, `ocean_v` | `m s-1` | [-3.0, 3.0] | Dynamic / Ingested |
| **Wind U/V** | ERA5 Single Levels | `u10`, `v10` | 0.25° (~28 km) | Lat-Lon (EPSG:4326) | `wind_u`, `wind_v` | `m s-1` | [-50.0, 50.0] | Dynamic / Ingested |
| **Land/Ice** | SCAR ADD v7.12 | Grounded/Shelf | High-res vector | Antarctic Polar (EPSG:3031)| `land_mask`, `ice_shelf_mask` | `1` | {0, 1} | Static / Ingested |
| **Bathymetry**| BEDMAP3 | `bed` | 500 m | Polar Stereo (EPSG:3031)| `bathymetry` | `m` | [-9000, 5000] | Static / Ingested |
| **Icebergs** | BYU/NIC Database v8 | Trajectory points| Discrete points | EPSG:4326 (Points) | *Task 2 Trajectories* | `degrees`, `km` | N/A | Lagrangian / Separate |

### Critical Scientific Decisions & Caveats
1. **GLORYS12V1 Coverage Boundary at ~80°S**:
   GLORYS12V1 reanalysis domain terminates near 80°S; sub-ice-shelf cavities (Ross and Ronne-Filchner) and grounded ice are unrepresented.
   - **Enforced Policy**: Unobserved cells south of 80°S are explicitly set to `NaN`. They are **NEVER filled with 0.0 m/s** (which would falsely imply stagnant calm water).
   - An explicit companion mask `ocean_current_valid_mask` indicates where GLORYS ocean observations are physically defined (1 = valid ocean current data, 0 = unobserved / out-of-domain).
2. **Iceberg Tracks Protocol**:
   Iceberg tracks from BYU/NIC Database v8 are discrete Lagrangian trajectories. Per the authoritative handoff architecture, they are **not forced into the 3D Eulerian gridded tensor**. They are ingested and validated separately for Task 2 consumption.
3. **SIC Convention**:
   Standardized as fraction `[0.0, 1.0]`, with unit metadata `fraction`, matching CF conventions and directly consumable by standard ConvLSTM / CNN loss functions (BCE / MSE).
4. **SST Convention**:
   Stored in absolute Kelvin (`K`), with strict validation forbidding absolute zero (0.0 K). Land areas are masked with `NaN`.

---

## 3. Common Spatial Grid

The target spatial grid is configured in `configs/state_builder.yaml`:

- **Spatial Reference**: EPSG:4326 (WGS84 Regular Plate Carrée Equirectangular).
- **Latitude Domain**: `-90.0°S` to `-60.0°S` (Antarctic domain).
- **Latitude Spacing**: `0.25°` (121 grid lines, strictly ascending).
- **Longitude Domain**: `-180.0°` to `179.75°` (360° Antarctic circle).
- **Longitude Spacing**: `0.25°` (1440 grid points).
- **Spatial Tensor Shape**: `(latitude: 121, longitude: 1440)` = 174,240 cells per time slice.
- **Configurability**: Grid spacing, boundaries, and conventions are completely configurable via YAML without modifying code.

---

## 4. Common Temporal Alignment

- **Temporal Resolution**: Daily (`1D`), standard midnight UTC anchor (`00:00:00Z`).
- **Calendar**: Standard Gregorian.
- **Hourly-to-Daily Aggregation**: High-frequency fields (e.g. hourly ERA5 winds) are aggregated to 24-hour daily means.
- **Maximum Allowed Interpolation Gap**: Configurable (default: 48 hours). Never interpolates over large observation gaps; missing days are retained as `NaN`.

---

## 5. Spatial Regridding Methods

Regridding methods are variable-specific to preserve physical integrity:
- **Continuous Fields (SST, Winds, Ocean Currents, Bathymetry)**: Bilinear / 2D linear interpolation.
- **Polar Stereographic Fields (NSIDC SIC)**: Curvilinear KD-tree / nearest-neighbor interpolation from 2D coordinates.
- **Categorical Masks (`land_mask`, `ice_shelf_mask`)**: **Nearest-neighbor** interpolation, preserving strict binary `{0, 1}` values without fractional blurring.

---

## 6. Missing-Value Policy & Anti-Zero-Filling Protocol

The PS59 handoff mandates:
> *"Downstream modules must never interpret NaN/missing as a physical zero."*

### Enforced Rules:
1. `NaN` is strictly preserved for missing, cloudy, or unobserved ocean cells.
2. Physical zero (`0.0`) is only used for true physical measurements (e.g., 0% sea ice in open ocean, 0 m/s calm wind).
3. Grounded land cells for ocean variables (`sst`, `ocean_u`, `ocean_v`, `sic`) are explicitly masked with `NaN`.
4. Automated validation checks detect and block accidental zero-filling:
   - Fails if `sst` contains `0.0 K`.
   - Fails if `ocean_u` or `ocean_v` contain `0.0 m/s` south of 80°S where observations do not exist.

---

## 7. Standardized Output State Schema (`state.nc`)

Generated NetCDF files conform to CF-1.8 and ACDD conventions:

```
<xarray.Dataset>
Dimensions:
    time: 7
    latitude: 121
    longitude: 1440

Coordinates:
    time                     (time) datetime64[ns]
    latitude                 (latitude) float32 [-90.0 ... -60.0]
    longitude                (longitude) float32 [-180.0 ... 179.75]

Data variables:
    sic                      (time, latitude, longitude) float32 [units: fraction]
    sst                      (time, latitude, longitude) float32 [units: K]
    ocean_u                  (time, latitude, longitude) float32 [units: m s-1]
    ocean_v                  (time, latitude, longitude) float32 [units: m s-1]
    wind_u                   (time, latitude, longitude) float32 [units: m s-1]
    wind_v                   (time, latitude, longitude) float32 [units: m s-1]
    bathymetry               (latitude, longitude) float32 [units: m]
    land_mask                (latitude, longitude) int8 [units: 1] (1=land, 0=ocean)
    ice_shelf_mask           (latitude, longitude) int8 [units: 1] (1=shelf, 0=other)
    ocean_current_valid_mask (latitude, longitude) int8 [units: 1] (1=valid GLORYS, 0=unobserved)

Global Attributes:
    schema_version:          "1.0.0"
    model_version:           "state_builder_v1.0"
    generated_at:            "2026-09-27T09:17:05Z"
    input_time_range:        "2023-01-01T00:00:00+00:00 / 2023-01-07T00:00:00+00:00"
    spatial_reference:       "EPSG:4326"
    temporal_resolution:     "1D"
    Conventions:             "CF-1.8, ACDD-1.3"
```

---

## 8. CLI Usage Guide

The State Builder is fully executable from the command line without opening a notebook:

### 1. Audit Raw Datasets
Scan input directory, report file presence, dimensions, and pending downloads:
```bash
python -m state_builder inventory
# Or audit specific directory:
python -m state_builder inventory --dir data/mock/raw
```

### 2. Generate Synthetic Deterministic Mock Data
Creates full mock NetCDF and CSV raw files for all 7 datasets:
```bash
python -m state_builder generate-mock --days 7 --dir data/mock/raw
```

### 3. Build Standardized State
Harmonize raw/mock files and write `state.nc`:
```bash
python -m state_builder build --input-dir data/mock/raw --output outputs/state.nc
```

### 4. Validate State File
Run all 32 automated quality control checks:
```bash
python -m state_builder validate-output
# Or validate arbitrary file:
python -m state_builder validate --file outputs/state.nc
```

---

## 9. Automated Testing Suite

Run the full pytest suite (20 unit and integration tests):
```bash
python -m pytest state_builder/tests -v
```

### Tested Capabilities:
- `test_inventory_load_spec`: Spec loading and dataset catalog validation.
- `test_audit_missing_directory`: Safe reporting of missing/pending directories.
- `test_markdown_report_generation`: Markdown table formatting.
- `test_grid_manager_coordinates`: Grid boundaries and monotonic step sizing.
- `test_normalize_longitude`: Conversion of [0, 360) longitudes to [-180, 180).
- `test_regrid_regular_latlon`: Bilinear interpolation and coordinate ordering.
- `test_regrid_domain_cutoff`: GLORYS 80°S cutoff masking as NaN.
- `test_regrid_categorical_mask`: Nearest-neighbor binary mask retention ({0, 1}).
- `test_target_timestamps_generation`: DatetimeIndex generation and formatting.
- `test_hourly_to_daily_aggregation`: 24-hour mean aggregation for wind fields.
- `test_align_with_max_gap`: Temporal alignment cutoff over gaps > max allowed.
- `test_ocean_current_valid_mask`: Multi-condition domain mask creation.
- `test_anti_zero_filling_sst_detection`: Rejection of 0.0 K in SST.
- `test_anti_zero_filling_ocean_currents`: Rejection of 0.0 m/s south of 80°S.
- `test_schema_attributes`: CF-1.8, schema_version, model_version attributes.
- `test_validator_passes_valid_dataset`: End-to-end QC approval of valid datasets.
- `test_validator_detects_unphysical_sic`: Detection of unphysical values (> 1.0).
- `test_validator_detects_non_monotonic_coordinates`: Coordinate ordering checks.
- `test_full_pipeline_integration`: Mock raw data -> StateBuilder -> state.nc -> validation.
- `test_pipeline_reproducibility`: Deterministic bitwise reproducibility verification.

---

## 10. How Downstream Tasks Consume the State

### Task 1 — Sea-Ice Forecasting (Person 2)
Task 1 loads `state.nc` directly via xarray or netCDF4:
```python
import xarray as xr

ds = xr.open_dataset("outputs/state.nc")
# Extract input historical window for ConvLSTM
sic_history = ds["sic"].values  # Shape: (T, 121, 1440), fraction [0, 1]
ocean_u = ds["ocean_u"].values  # Shape: (T, 121, 1440)
ocean_v = ds["ocean_v"].values
wind_u = ds["wind_u"].values
wind_v = ds["wind_v"].values
land_mask = ds["land_mask"].values  # Shape: (121, 1440)
```

### Task 2 — Iceberg Trajectory Forecasting (Person 3)
Task 2 samples the environmental fields along Lagrangian iceberg tracks:
```python
# Extract environmental forcing at specific iceberg (lat, lon, time)
environmental_u_wind = ds["wind_u"].sel(latitude=iceberg_lat, longitude=iceberg_lon, method="nearest")
environmental_ocean_current = ds["ocean_u"].sel(latitude=iceberg_lat, longitude=iceberg_lon, method="nearest")
```

### Task 3 — Navigation & Risk Routing (Person 4)
Task 3 uses `land_mask`, `ice_shelf_mask`, and `bathymetry` to construct static traversability surfaces, combined with dynamic SIC and iceberg risks to compute A* paths.
