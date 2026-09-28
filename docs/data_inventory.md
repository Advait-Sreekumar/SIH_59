# PS59 — Data Inventory

Generated 2026-09-28 by inspecting every file under `data/`. Nothing here is
assumed; each entry was read with `xarray`/`rasterio`/`pandas`. Sizes are on-disk.
**Updated 2026-09-28 (audit resume)** to add the datasets the user downloaded:
iceberg tracks (BYU DB), ocean physics (GLORYS), SST (OSTIA), ERA5, and a
duplicate BEDMAP set. See §7–§10.

## 0. Summary of what exists vs. what the system needs

| Variable family (from State schema) | In `data/`? | Source found |
|---|---|---|
| Sea-ice concentration (`sic`) | ✅ yes | NSIDC-NOAA CDR daily 2020–2025 (§1) |
| Sea-ice thickness (`sit`) | ✅ yes | 3 products ESA-CCI/AMSR/SMOS+CS2 (§2) |
| Bathymetry / bed / coastline | ✅ yes | BEDMAP3 (§3) |
| **Iceberg observations / tracks** | ✅ **NOW yes** | **BYU Antarctic Iceberg DB (§7)** |
| Ocean currents `ocean_u/ocean_v` | ⚠️ 1 day only | GLORYS12 `uo/vo`, 2026-06-23 (§8) |
| Sea-surface temperature `sst` | ⚠️ 1 day only | OSTIA L4, 2026-03-31 (§8) |
| Sea-surface height / slope | ⚠️ 1 day only | GLORYS12 `zos`, 2026-06-23 (§8) |
| Wind `wind_u/wind_v` | ❌ not usable as grid | ERA5 "timeseries" is a single point (§9) |
| Atmospheric `pressure` / `temperature` | ❌ not usable as grid | same ERA5 file (§9) |

**Status change vs. first audit:** iceberg tracks are now present and excellent
(291k daily fixes, 191 named bergs, 1989–2023 — §7). Ocean currents, SSH and SST
are present but each is a **single-day global snapshot** (usable only as a static
climatology feature, not a time-varying forcing). Gridded wind/pressure is still
effectively missing: the ERA5 file is a degenerate single-point time series
(lat=lon=0), not a field. See §10 for the resulting modelling consequences.

## 1. Sea-Ice Concentration — `data/sic/`

- **Product:** NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice
  Concentration, G02202 **v06r00** (`cdr_seaice_conc`). DOI 10.7265/b18j-z797.
- **Files:** 6 × yearly NetCDF, `sic_pss25_YYYYMMDD-YYYYMMDD_v06r00.nc`,
  **2020, 2021, 2022, 2023, 2024, 2025** (~60–72 MB each, 392 MB total).
- **Dims:** `time × y × x` = 365 × 332 × 316 (per year; daily).
- **Temporal:** daily, `P1D`, full calendar years (2025 runs to 2025-12-31).
- **CRS:** NSIDC South Polar Stereographic, **EPSG:3412**
  (`+proj=stere +lat_0=-90 +lat_ts=-70 +lon_0=0 +a=6378273 +b=6356889.449`).
- **Grid:** 25 km. `x`: −3,937,500…3,937,500 m; `y`: −3,937,500…4,337,500 m.
  GeoTransform `-3950000 25000 0 4350000 0 -25000`.
- **Key variables:** `cdr_seaice_conc` (fraction **0–1**, `sea_ice_area_fraction`),
  `cdr_seaice_conc_stdev` (source std-dev), plus QA / spatial-interp /
  temporal-interp flag arrays (uint8, documented `flag_meanings`).
- **Units:** dimensionless fraction 0–1 (**not** 0–100).
- **Missing:** `NaN` off-grid / land / pole hole (~21% of cells at a timestep).
  No sentinel flag values remain in the float field (checked: no values >1).

## 2. Sea-Ice Thickness — `data/sit/` (three DIFFERENT products, 2.2 GB)

Three products with different grids, cadence, and coverage. They must be
regridded to the canonical grid separately; do **not** treat them as one series.

### 2a. ESA-CCI CryoSat-2 L3C — 50 km
- **Files:** 9 × monthly, `ESACCI-SEAICE-L3C-SITHICK-SIRAL_CRYOSAT2-SH_50KM_EASE2-YYYYMM-fv4p0.nc`.
- **Months present:** 2023-07, -08, -10, -11, -12; 2024-01, -02, -03, -04.
  (No summer months — radar altimetry has a melt-season gap. **2023-09 absent.**)
- **Dims:** `time × yc × xc` = 1 × 216 × 216 per file.
- **CRS:** Lambert Azimuthal Equal-Area South, **EPSG:6932**
  (`+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84`). 2-D `lat`/`lon` provided.
- **Grid:** 50 km. `xc`,`yc`: −5,375…5,375 km.
- **Variables:** `sea_ice_thickness` (m) **+ `sea_ice_thickness_uncertainty` (m)**,
  `sea_ice_freeboard`(+unc), `radar_freeboard`(+unc), `snow_depth`(+unc),
  `sea_ice_concentration` (**percent**), `region_code`, `quality_flag`, `status_flag`.

### 2b. AMSR / c2esa multi-mission — laea
- **Files:** 4 × `SIT_AMSR_sh_c2esaD1_*.nc` — 2020 (12 mo), 2021 (12), 2022 (12),
  2023 (Jan–Jun, 6). Monthly means centred on the 15th.
- **Dims:** `time × y × x` = 12 (or 6) × 712 × 712.
- **CRS:** LAEA (`projection: laea`); 2-D `lat`/`lon` provided. Note `x`,`y`
  run 6,250…8,893,750 m (0-based indexing, not centred — handle via lat/lon).
- **Variables:** `sea_ice_thickness` (m), `ice_concentration` (percent),
  `ice_density` (kg/m³), `radar_freeboard`/`raw_radar_freeboard` (m),
  `region_id`, `valid_mask`. **No explicit thickness-uncertainty field.**

### 2c. SMOS + CryoSat-2 + Sentinel-3A/3B merged L4 — 12.5 km
- **Files:** 180 NetCDF (≈151 unique dates; 29 are `(1)`/`(2)` duplicate downloads).
  `W_XX-ESA-SMOS_CS2_S3A_S3B-SH_12P5KM_EASE2_<start>_<end>_o_v300_01_l4sit.nc`.
- **Temporal:** rolling **7-day** windows, daily-stepped; **2025-04-15 → 2025-10-12**.
- **Dims:** `time × yc × xc` = 1 × 864 × 864 per file.
- **CRS:** EASE-Grid 2.0 South (LAEA WGS84), **EPSG:6932**. 2-D `lat`/`lon`.
- **Grid:** 12.5 km. `xc`,`yc`: −5,393.75…5,393.75 km.
- **Variables:** `sea_ice_thickness` (m) **+ `sea_ice_thickness_uncertainty` (m)**,
  `sea_ice_concentration` (percent), `density_of_ocean`, `status_flag`, `quality_flag`.

**SIT caveat:** SIC units differ (SIC product = 0–1; all SIT products = percent).
Freeze one convention in the State Builder and convert once. Coverage barely
overlaps SIC in time except 2025 (SMOS+CS2) and 2020–2023 (AMSR, monthly).

## 3. Bathymetry / Bed / Coastline — `data/bed/` (BEDMAP3, 3.0 GB)

- **Product:** BEDMAP3 (British Antarctic Survey; Pritchard et al.). CC-BY-4.0.
- **`bedmap3.nc`** (2.49 GB): `y × x` = 13,334 × 13,334, **500 m**, **EPSG:3031**
  (WGS-84 Antarctic Polar Stereographic). Vars: `bed_topography` (m),
  `surface_topography` (m), `ice_thickness` (m), `mask` (ice mask, 1),
  `bed_uncertainty` (m), `thickness_uncertainty` (m), `thickness_survey_count`.
  `x`,`y`: −3,333,250…3,333,250 m.
- **`bm3_bed.tif`** (345 MB): bed elevation, int16, EPSG:3031, 500 m, nodata −9999.
- **`bm3_masks.tif`** (345 MB): classification mask, int16, EPSG:3031, 500 m, nodata −9999.
- **Use:** static bathymetry layer + land/coast/grounded-ice mask (drives the
  navigation land mask and the coastline). 500 m is far finer than the sea-ice
  grids; will be coarsened to the canonical grid for masking.

## 4. Coordinate reference systems present

| Dataset | CRS | Native res |
|---|---|---|
| SIC (NSIDC CDR) | EPSG:3412 (S Polar Stereographic, +a=6378273) | 25 km |
| SIT ESA-CCI 50 km | EPSG:6932 (EASE-2 South, LAEA WGS84) | 50 km |
| SIT AMSR | LAEA South (WGS84) | ~25 km |
| SIT SMOS+CS2 12.5 km | EPSG:6932 (EASE-2 South) | 12.5 km |
| BEDMAP3 | EPSG:3031 (WGS-84 A. Polar Stereo) | 500 m |

Three distinct projections (3412, 6932, 3031). Reprojection to one canonical
grid is unavoidable and must be handled explicitly (State Builder §6). The
dashboard target EPSG:3031 differs from the SIC native 3412 — noted as a decision.

## 5. Temporal-overlap matrix (years with data)

| | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| SIC (daily) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| SIT AMSR (monthly) | ✅ | ✅ | ✅ | ½ (Jan–Jun) | — | — |
| SIT ESA-CCI (monthly) | — | — | — | ½ (Jul–Dec, no Sep) | ¼ (Jan–Apr) | — |
| SIT SMOS+CS2 (weekly) | — | — | — | — | — | ✅ (Apr–Oct) |
| BEDMAP3 (static) | — static, no time dimension — |||||

Only **SIC is continuous daily across all six years.** SIT is sparse and product-
dependent. This shapes the forecasting/ML design (SIC drives the state; SIT is a
lower-cadence auxiliary channel with gaps).

## 6. (superseded) — see §7–§10 for the datasets the user added

The first audit listed iceberg tracks / currents / SST / wind as missing and
proposed download options. The user has since downloaded most of them. Current
status of each is in §7–§10; the modelling consequences are in §10.

## 7. Iceberg tracks — BYU Antarctic Iceberg Database ⭐ (the key addition)

Two folders, both the Brigham Young University / NIC Antarctic iceberg tracking
database (ASCAT/scatterometer + NIC positions). Real Lagrangian tracks.

### 7a. `data/stats_database_v7.1/` — cleaned per-iceberg tracks (USE THIS)
- **191 CSV files**, one per named iceberg (`a23a.csv`, `a68a.csv`, `b09b.csv`…).
- **290,859 daily position fixes total.** Span **1989-08-13 → 2023-08-25**.
- Longest tracks: `b09b` 11,520 days (~31 yr), `a23a` 10,920, `c15` 8,468.
- **Columns:** `date` (YYYYDDD, e.g. `2017244`), `date_gap` (days since prev fix),
  `disp` (displacement km since prev fix → daily speed), `flags`, `lat`, `lon`,
  `mask`, `size` (area km²), `vel_angle` (heading). Iceberg id = filename stem.
- **CRS:** WGS84 lat/lon. **Missing:** gaps flagged via `date_gap`; `size`/`vel`
  can be 0 when unresolved.
- **Why it matters:** directly trains/validates the trajectory engine (module 5)
  and gives velocity + size (module 3) with a natural time/berg hold-out split.
  Enough overlap with SIC (2020–2023) to co-locate sea-ice forcing.

### 7b. `data/consolidated_database_v8.0/updated7_consol/` — raw dual-source
- **649 CSV files** (`a01.csv` … plus emacs lock/temp files like `#d15b.csv#`).
- **Columns:** `ascat_1/2/3` (lat, lon, flag from ASCAT), `nic_1/2/3` (lat, lon,
  flag from NIC charts), `date` (YYYYDDD), `size_1/size_2`. More bergs, dual
  position source, less cleaned than 7a. Skip the `#…#` lock files.

## 8. Ocean & SST snapshots (single-day — climatology only)

### 8a. `data/cmems_mod_glo_phy_my_0.083deg_P1D-m_*.nc` — GLORYS12 reanalysis (×2)
- Two files, **both a single day 2026-06-23**, global 1/12° (2041×4320), lat −80…90.
- **Variables (the important ones):** `uo`,`vo` (surface current m/s, depth 0.49 m),
  `zos` (sea-surface height m → slope term), `siconc`, `sithick`, `usi`,`vsi`
  (sea-ice velocity m/s), `thetao` (temp °C), `so` (salinity), `bottomT`, `mlotst`.
- **CRS:** EPSG:4326. The two files appear identical in date/vars (likely a repeat
  download; verify before using both).
- **Limitation:** one timestep only → use as a **static current/SSH climatology**
  feature, not a time-evolving forcing. Date (2026) does not overlap track years.

### 8b. `data/METOFFICE-GLO-SST-L4-REP-OBS-SST_*.nc` — OSTIA L4 SST
- **Single day 2026-03-31**, global 0.05° (3600×7200).
- **Variables:** `analysed_sst` (K) + `analysis_error` (K), `sea_ice_fraction`,
  `mask` (land/ice/lake). **CRS:** EPSG:4326.
- **Limitation:** one timestep → static SST climatology feature only.

## 9. ERA5 — present but NOT a usable gridded field

- `data/49c734f2cba7fb263207c58d64602332/reanalysis-era5-single-levels-timeseries-*.nc`
  (2 files). Hourly **2000-01-01 → 2026-09-23** (234,312 steps).
- File 1 vars: `u10`,`v10`,`u100`,`v100`,`fg10`,`t2m`,`d2m`,`msl`,`sp`,`sst`,`skt`,
  `tcc`,`tp`,`blh`, radiation fluxes. File 2: waves (`swh`,`mwp`,`mwd`).
- **Critical:** this is the ERA5 *timeseries* product for **one point**, and the
  stored `latitude`/`longitude` are **0.0** (location metadata not preserved). It
  is a scalar time series, **not** a lat/lon grid, so it cannot be regridded into
  the State as a wind/pressure field. Gridded ERA5 (`.nc` with lat/lon dims) would
  be needed for real wind forcing — see §10.

## 10. Modelling consequences (what the real data does and doesn't allow)

**Temporal coverage is disjoint across sources:**

| Source | Coverage | Cadence | Co-locatable with tracks? |
|---|---|---|---|
| Iceberg tracks | 1989–2023 | daily | — (the target) |
| SIC (NSIDC) | 2020–2025 | daily | ✅ 2020–2023 overlap |
| SIT (products) | 2020–2025 (sparse) | monthly/weekly | partial |
| GLORYS currents/SSH | **1 day (2026)** | snapshot | ⚠️ as climatology only |
| OSTIA SST | **1 day (2026)** | snapshot | ⚠️ as climatology only |
| ERA5 wind/pressure | 2000–2026 | hourly, **single point** | ❌ not a field |

**Therefore, honestly:**
1. The **iceberg drift model can be built and validated on real data** — tracks
   supply position, velocity (`disp`,`vel_angle`) and size; Coriolis is analytic;
   the GLORYS snapshot supplies a spatial **current climatology**; SIC supplies
   time-varying sea-ice forcing over 2020–2023.
2. **Time-varying wind forcing is not available** as a grid. Options: (a) omit the
   explicit wind-drag term and let the ML residual absorb it; (b) use the ERA5
   point series as a crude scalar regional wind proxy (clearly labelled); (c) ask
   for a gridded ERA5 subset later. Recommendation: (a) for the physics baseline,
   report the limitation, keep the wind slot in the schema.
3. **Currents/SST as single-day climatology** is defensible for a demo but must be
   labelled as such in the state provenance and `docs/LIMITATIONS.md` — never
   presented as time-matched to the tracks.
4. **SIC (2020–2023) × tracks** is the cleanest real, time-matched pairing and
   should anchor the MVP region/time window.

## 11. Duplicates / housekeeping

- `data/Results/` (4.7 GB) is a second BEDMAP3 download (same `bedmap3.nc` +
  extra per-layer GeoTIFFs `bm3_surface/thickness/...`). Redundant with
  `data/bed/`; pick one, exclude the other from processing to save space.
- `consolidated_database_v8.0/.../#*.csv#` are editor lock files — ignore.
- The two GLORYS files look identical — dedupe after verifying.

