"""
Deterministic Mock Data Generator for PS59 State Builder.
Creates synthetic, schema-accurate raw NetCDF & CSV files representing:
1. NSIDC G02202 V6 (Polar Stereographic / 2D SIC)
2. Copernicus OSTIA (Global / Southern SST)
3. Copernicus GLORYS12V1 (Ocean U/V with 80°S cutoff)
4. ERA5 Single Levels (10m Wind U/V)
5. SCAR ADD v7.12 (Land & Ice Shelf masks)
6. BEDMAP3 (Bed bathymetry)
7. BYU/NIC Antarctic Iceberg Database v8 (Lagrangian CSV)
"""
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import xarray as xr


def generate_mock_raw_datasets(
    output_dir: Path | str,
    start_date: str = "2023-01-01",
    days: int = 7,
    seed: int = 42,
) -> Path:
    """
    Generate deterministic mock raw files in target output_dir.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    times = pd.date_range(start_date, periods=days, freq="D", tz="UTC")
    time_values = times.tz_localize(None).to_numpy(dtype="datetime64[ns]")

    # Common mock spatial domain (Antarctica south of 60°S)
    lats_1d = np.linspace(-90.0, -60.0, 61)  # 0.5° resolution for mock
    lons_1d = np.linspace(-180.0, 179.5, 120)  # 3.0° resolution for mock
    n_lat = len(lats_1d)
    n_lon = len(lons_1d)

    lat_2d, lon_2d = np.meshgrid(lats_1d, lons_1d, indexing="ij")

    # 1. SCAR ADD v7.12 Mock (Land & Ice Shelf Mask)
    # Define simple Antarctic geometry: continent south of ~70°S
    # Distances from South Pole (-90°S)
    r = np.abs(lat_2d - (-90.0))  # 0 at pole, 30 at 60°S
    # Grounded land roughly within 16 degrees of pole, except Ross/Weddell bays
    land_mask = np.where((r < 16.0) & ~((lon_2d > -60) & (lon_2d < -20) & (r > 10)), 1, 0).astype(np.int8)
    # Floating ice shelf fringe between 14° and 19°
    ice_shelf_mask = np.where((r >= 14.0) & (r <= 19.0) & (land_mask == 0), 1, 0).astype(np.int8)

    ds_scar = xr.Dataset(
        data_vars={
            "land_mask": (["latitude", "longitude"], land_mask),
            "ice_shelf_mask": (["latitude", "longitude"], ice_shelf_mask),
        },
        coords={
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
        attrs={
            "title": "MOCK SCAR ADD v7.12 Coastlines and Ice Shelves",
            "is_mock": 1,
            "version": "7.12",
        },
    )
    scar_file = out_path / "mock_scar_add_v712_coastlines.nc"
    ds_scar.to_netcdf(scar_file)

    # 2. BEDMAP3 Mock (Bathymetry)
    # Deep ocean ~ -4000m, shelf ~ -500m, continent > 0m up to +2800m
    bathymetry = np.full((n_lat, n_lon), -4000.0, dtype=np.float32)
    # Continental shelf
    bathymetry[r <= 22.0] = -500.0 + rng.uniform(-100, 100, (n_lat, n_lon))[r <= 22.0]
    # Grounded land
    bathymetry[land_mask == 1] = 1500.0 + rng.uniform(-500, 1000, (n_lat, n_lon))[land_mask == 1]

    ds_bed = xr.Dataset(
        data_vars={
            "bed": (["latitude", "longitude"], bathymetry),
        },
        coords={
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
        attrs={
            "title": "MOCK BEDMAP3 Bed Topography and Bathymetry",
            "is_mock": 1,
            "units": "m",
        },
    )
    bed_file = out_path / "mock_bedmap3_bed_elevation.nc"
    ds_bed.to_netcdf(bed_file)

    # 3. NSIDC G02202 V6 Mock (SIC)
    # High ice concentration near continent (r < 24.0), decaying outwards
    sic_base = np.clip(1.0 - (r - 12.0) / 14.0, 0.0, 1.0)
    sic_base[land_mask == 1] = np.nan  # Land flag/NaN
    sic_series = np.zeros((days, n_lat, n_lon), dtype=np.float32)
    for d in range(days):
        noise = rng.uniform(-0.05, 0.05, (n_lat, n_lon))
        daily_sic = np.clip(sic_base + noise, 0.0, 1.0)
        daily_sic[land_mask == 1] = np.nan
        # Add flag values in raw format (>1.0) to test loader cleaning
        daily_sic[land_mask == 1] = 2.54  # NSIDC land code
        sic_series[d] = daily_sic

    ds_sic = xr.Dataset(
        data_vars={
            "cdr_sea_ice_conc": (["time", "latitude", "longitude"], sic_series),
        },
        coords={
            "time": time_values,
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
        attrs={
            "title": "MOCK NSIDC G02202 V6 Sea Ice Concentration CDR",
            "is_mock": 1,
            "units": "fraction",
        },
    )
    sic_file = out_path / "mock_seaice_conc_daily_sh_g02202.nc"
    ds_sic.to_netcdf(sic_file)

    # 4. Copernicus OSTIA Mock (SST)
    # Cold polar waters ~271.35 K (-1.8 °C freezing pt) warming to ~276 K at 60°S
    sst_base = 271.35 + np.clip((r - 12.0) * 0.25, 0.0, 5.0)
    sst_series = np.zeros((days, n_lat, n_lon), dtype=np.float32)
    for d in range(days):
        noise = rng.uniform(-0.1, 0.1, (n_lat, n_lon))
        daily_sst = sst_base + noise
        daily_sst[land_mask == 1] = -32768.0  # Raw OSTIA land fill value
        sst_series[d] = daily_sst

    ds_sst = xr.Dataset(
        data_vars={
            "analysed_sst": (["time", "lat", "lon"], sst_series),
        },
        coords={
            "time": time_values,
            "lat": lats_1d,
            "lon": lons_1d,
        },
        attrs={
            "title": "MOCK Copernicus OSTIA Foundation SST",
            "is_mock": 1,
            "units": "K",
        },
    )
    sst_file = out_path / "mock_OSTIA-GLOB-REP-v02.0-fv03.0.nc"
    ds_sst.to_netcdf(sst_file)

    # 5. Copernicus GLORYS12V1 Mock (Ocean U/V)
    # Antarctic Circumpolar Current (ACC) eastward flow (positive uo) ~0.1 - 0.4 m/s
    # Crucial property: coverage CUTS OFF south of 80°S!
    uo_base = np.where(r > 15.0, 0.25 + rng.uniform(-0.05, 0.05, (n_lat, n_lon)), 0.05).astype(np.float32)
    vo_base = rng.uniform(-0.1, 0.1, (n_lat, n_lon)).astype(np.float32)
    # Mask out south of 80°S (r < 10 degrees)
    cutoff_mask = lat_2d < -80.0
    uo_base[cutoff_mask] = np.nan
    vo_base[cutoff_mask] = np.nan
    uo_base[land_mask == 1] = np.nan
    vo_base[land_mask == 1] = np.nan

    uo_series = np.broadcast_to(uo_base[None, ...], (days, n_lat, n_lon)).copy()
    vo_series = np.broadcast_to(vo_base[None, ...], (days, n_lat, n_lon)).copy()

    ds_glorys = xr.Dataset(
        data_vars={
            "uo": (["time", "latitude", "longitude"], uo_series),
            "vo": (["time", "latitude", "longitude"], vo_series),
        },
        coords={
            "time": time_values,
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
        attrs={
            "title": "MOCK Copernicus GLORYS12V1 Ocean Physics Reanalysis",
            "is_mock": 1,
            "units": "m s-1",
            "coverage_warning": "Coverage stops at 80°S. South of 80°S is NaN.",
        },
    )
    glorys_file = out_path / "mock_mercatorglorys12v1_gl12_mean_surface.nc"
    ds_glorys.to_netcdf(glorys_file)

    # 6. ERA5 Single Levels Mock (10m Wind U/V)
    # Roaring Forties / Furious Fifties / Polar Easterlies
    # Westerlies in northern part of domain (u10 > 0), Easterlies near coast (u10 < 0)
    u10_base = np.where(lat_2d > -68.0, 10.0, -5.0).astype(np.float32) + rng.uniform(-2, 2, (n_lat, n_lon)).astype(np.float32)
    v10_base = rng.uniform(-4, 4, (n_lat, n_lon)).astype(np.float32)

    # Hourly mock times to verify hourly -> daily aggregation capability
    hourly_times = pd.date_range(start_date, periods=days * 24, freq="h", tz="UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    u10_series = np.repeat(u10_base[None, ...], days * 24, axis=0) + rng.uniform(-1, 1, (days * 24, n_lat, n_lon)).astype(np.float32)
    v10_series = np.repeat(v10_base[None, ...], days * 24, axis=0) + rng.uniform(-1, 1, (days * 24, n_lat, n_lon)).astype(np.float32)

    ds_era5 = xr.Dataset(
        data_vars={
            "u10": (["time", "latitude", "longitude"], u10_series),
            "v10": (["time", "latitude", "longitude"], v10_series),
        },
        coords={
            "time": hourly_times,
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
        attrs={
            "title": "MOCK ERA5 Single Levels Hourly Surface Wind",
            "is_mock": 1,
            "units": "m s-1",
        },
    )
    era5_file = out_path / "mock_era5_surface_winds_hourly.nc"
    ds_era5.to_netcdf(era5_file)

    # 7. BYU/NIC Iceberg Database v8 Mock (Discrete Lagrangian Tracks)
    iceberg_records = [
        {"iceberg_id": "A-68A", "timestamp": "2023-01-01T00:00:00Z", "latitude": -62.5, "longitude": -55.2, "length_km": 120.0, "width_km": 30.0},
        {"iceberg_id": "A-68A", "timestamp": "2023-01-02T00:00:00Z", "latitude": -62.3, "longitude": -54.9, "length_km": 120.0, "width_km": 30.0},
        {"iceberg_id": "A-68A", "timestamp": "2023-01-03T00:00:00Z", "latitude": -62.0, "longitude": -54.5, "length_km": 119.0, "width_km": 30.0},
        {"iceberg_id": "B-15A", "timestamp": "2023-01-01T00:00:00Z", "latitude": -72.1, "longitude": 175.4, "length_km": 80.0, "width_km": 25.0},
        {"iceberg_id": "B-15A", "timestamp": "2023-01-02T00:00:00Z", "latitude": -71.8, "longitude": 174.9, "length_km": 80.0, "width_km": 25.0},
        {"iceberg_id": "D-28", "timestamp": "2023-01-01T00:00:00Z", "latitude": -65.4, "longitude": 70.1, "length_km": 45.0, "width_km": 18.0},
    ]
    df_icebergs = pd.DataFrame(iceberg_records)
    iceberg_file = out_path / "mock_iceberg_database_v8.csv"
    df_icebergs.to_csv(iceberg_file, index=False)

    return out_path
