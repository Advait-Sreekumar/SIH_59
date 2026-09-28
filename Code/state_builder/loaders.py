"""
Raw Dataset Loaders for PS59 State Builder.
Encapsulates parsing logic for:
1. NSIDC G02202 V6 (SIC)
2. Copernicus OSTIA (SST)
3. Copernicus GLORYS12V1 (Ocean U/V)
4. ERA5 Single Levels (Wind U/V)
5. SCAR ADD v7.12 (Land/Ice Shelf Masks)
6. BEDMAP3 (Bathymetry)
7. BYU/NIC Antarctic Iceberg Database v8 (Lagrangian tracks)
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import xarray as xr


class NSIDCLoader:
    """Loader for NSIDC G02202 V6 Sea Ice Concentration."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        with xr.open_dataset(file_path) as ds:
            # Main variable: cdr_sea_ice_conc
            raw_var_name = "cdr_sea_ice_conc" if "cdr_sea_ice_conc" in ds else list(ds.data_vars.keys())[0]
            da = ds[raw_var_name]

            # In NSIDC raw CDR, values > 1.0 are flag codes (2.51=pole hole, 2.53=coast, 2.54=land, 2.55=missing)
            data = da.values.astype(np.float32)
            # Mask out flags > 1.0 or < 0.0
            data[(data > 1.0) | (data < 0.0)] = np.nan

            # Extract coordinates
            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=data.shape[0])

            # Lat/Lon coordinates (could be 1D or 2D)
            lats = ds["latitude"].values if "latitude" in ds else (ds["lat"].values if "lat" in ds else None)
            lons = ds["longitude"].values if "longitude" in ds else (ds["lon"].values if "lon" in ds else None)

            return {
                "variable": "sic",
                "data": data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "is_2d_coords": lats is not None and lats.ndim == 2,
                "units": "fraction",
                "source": "NSIDC G02202 V6",
            }


class OSTIALoader:
    """Loader for Copernicus OSTIA Reprocessed Foundation SST."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        with xr.open_dataset(file_path) as ds:
            raw_var = "analysed_sst" if "analysed_sst" in ds else list(ds.data_vars.keys())[0]
            da = ds[raw_var]
            data = da.values.astype(np.float32)

            # Mask fill values (-32768 or unphysical < 200 K)
            data[data < 200.0] = np.nan

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=data.shape[0])
            lats = ds["lat"].values if "lat" in ds else ds["latitude"].values
            lons = ds["lon"].values if "lon" in ds else ds["longitude"].values

            return {
                "variable": "sst",
                "data": data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "is_2d_coords": False,
                "units": "K",
                "source": "Copernicus OSTIA Reprocessed",
            }


class GLORYSLoader:
    """Loader for Copernicus GLORYS12V1 Ocean Physics Reanalysis (Surface U/V)."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        with xr.open_dataset(file_path) as ds:
            # Check for uo and vo
            uo_raw = ds["uo"] if "uo" in ds else None
            vo_raw = ds["vo"] if "vo" in ds else None

            # Surface layer extraction (depth index 0 if 4D)
            if uo_raw is not None and uo_raw.ndim == 4:
                uo_data = uo_raw.isel(depth=0).values.astype(np.float32)
                vo_data = vo_raw.isel(depth=0).values.astype(np.float32)
            else:
                uo_data = uo_raw.values.astype(np.float32) if uo_raw is not None else None
                vo_data = vo_raw.values.astype(np.float32) if vo_raw is not None else None

            # Mask fill values (>1e10 or <-1e10)
            if uo_data is not None:
                uo_data[np.abs(uo_data) > 1e10] = np.nan
            if vo_data is not None:
                vo_data[np.abs(vo_data) > 1e10] = np.nan

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=uo_data.shape[0])
            lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
            lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values

            return {
                "variable_u": "ocean_u",
                "variable_v": "ocean_v",
                "data_u": uo_data,
                "data_v": vo_data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "is_2d_coords": False,
                "units": "m s-1",
                "source": "Copernicus GLORYS12V1",
            }


class ERA5Loader:
    """Loader for ERA5 Single Levels 10m u/v wind."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        with xr.open_dataset(file_path) as ds:
            u_var = "u10" if "u10" in ds else ("u" if "u" in ds else None)
            v_var = "v10" if "v10" in ds else ("v" if "v" in ds else None)

            u_data = ds[u_var].values.astype(np.float32)
            v_data = ds[v_var].values.astype(np.float32)

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=u_data.shape[0])
            lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
            lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values

            return {
                "variable_u": "wind_u",
                "variable_v": "wind_v",
                "data_u": u_data,
                "data_v": v_data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "is_2d_coords": False,
                "units": "m s-1",
                "source": "ERA5 Single Levels",
            }


class SCARADDLoader:
    """Loader for SCAR ADD v7.12 Land and Ice Shelf Masks."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        with xr.open_dataset(file_path) as ds:
            land_data = ds["land_mask"].values.astype(np.int8) if "land_mask" in ds else ds["land"].values.astype(np.int8)
            ice_shelf_data = ds["ice_shelf_mask"].values.astype(np.int8) if "ice_shelf_mask" in ds else ds["ice_shelf"].values.astype(np.int8)

            lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
            lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values

            return {
                "land_mask": land_data,
                "ice_shelf_mask": ice_shelf_data,
                "lats": lats,
                "lons": lons,
                "units": "1",
                "source": "SCAR ADD v7.12",
            }


class BEDMAP3Loader:
    """Loader for BEDMAP3 Bathymetry/Bed Elevation."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        with xr.open_dataset(file_path) as ds:
            bed_var = "bathymetry" if "bathymetry" in ds else ("bed" if "bed" in ds else list(ds.data_vars.keys())[0])
            bed_data = ds[bed_var].values.astype(np.float32)

            lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
            lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values

            return {
                "variable": "bathymetry",
                "data": bed_data,
                "lats": lats,
                "lons": lons,
                "units": "m",
                "source": "BEDMAP3",
            }


class IcebergTracksLoader:
    """Loader for BYU/NIC Antarctic Iceberg Database v8 (Lagrangian Trajectories)."""

    @staticmethod
    def load(file_path: Path | str) -> pd.DataFrame:
        df = pd.read_csv(file_path)
        required_cols = ["iceberg_id", "latitude", "longitude"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required iceberg track column: {col}")

        # Ensure timestamp is parsed
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        elif "year" in df.columns and "day_of_year" in df.columns:
            df["timestamp"] = pd.to_datetime(df["year"].astype(str) + df["day_of_year"].astype(str), format="%Y%j", utc=True)

        return df
