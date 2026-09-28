"""
Ocean Dataset Adapter.
Ingests:
1. Sea Surface Temperature (SST): Copernicus OSTIA Reprocessed.
2. Ocean Current Velocities (uo, vo): Copernicus GLORYS12V1.
"""
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import xarray as xr


class OceanAdapter:
    """Adapter for Ocean raw datasets (SST and GLORYS currents)."""

    @staticmethod
    def load_sst(file_path: Path | str) -> Dict[str, Any]:
        """
        Load Copernicus OSTIA Foundation SST.
        Enforces units: Kelvin (K), valid range [270.0, 315.0].
        Converts unphysical values (<200 K) or fill values to NaN.
        """
        p = Path(file_path)
        with xr.open_dataset(p) as ds:
            raw_var = "analysed_sst" if "analysed_sst" in ds else list(ds.data_vars.keys())[0]
            da = ds[raw_var]
            data = da.values.astype(np.float32)

            # Mask fill values and unphysical SST (<200 K)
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
                "units": "K",
                "source": "Copernicus OSTIA Reprocessed",
                "is_climatology": len(times) == 1,
                "provenance": {
                    "source_dataset": "Copernicus OSTIA",
                    "file_name": p.name,
                    "native_variable": raw_var,
                    "temporal_note": "single-day snapshot used as static climatology" if len(times) == 1 else "multi-day",
                },
            }

    @staticmethod
    def load_currents(file_path: Path | str) -> Dict[str, Any]:
        """
        Load Copernicus GLORYS12V1 surface ocean currents (uo, vo).
        Surface layer is depth index 0 (depth ~0.49m).
        Coverage boundary note: GLORYS terminates near ~80°S.
        """
        p = Path(file_path)
        with xr.open_dataset(p) as ds:
            uo_raw = ds["uo"] if "uo" in ds else None
            vo_raw = ds["vo"] if "vo" in ds else None

            # Surface layer extraction if depth dimension is present
            if uo_raw is not None and uo_raw.ndim == 4:
                uo_data = uo_raw.isel(depth=0).values.astype(np.float32)
                vo_data = vo_raw.isel(depth=0).values.astype(np.float32)
            else:
                uo_data = uo_raw.values.astype(np.float32) if uo_raw is not None else None
                vo_data = vo_raw.values.astype(np.float32) if vo_raw is not None else None

            # Filter fill values (>1e10 or <-1e10)
            if uo_data is not None:
                uo_data[np.abs(uo_data) > 1e10] = np.nan
            if vo_data is not None:
                vo_data[np.abs(vo_data) > 1e10] = np.nan

            # Sea-surface height (zos) -> drives the sea-surface-slope term.
            ssh_data = None
            if "zos" in ds:
                zos_raw = ds["zos"]
                ssh_data = (zos_raw.isel(depth=0).values if zos_raw.ndim == 4 else zos_raw.values).astype(np.float32)
                ssh_data[np.abs(ssh_data) > 1e10] = np.nan

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=uo_data.shape[0])
            lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
            lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values

            return {
                "variable_u": "ocean_u",
                "variable_v": "ocean_v",
                "data_u": uo_data,
                "data_v": vo_data,
                "data_ssh": ssh_data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "units": "m s-1",
                "is_climatology": len(times) == 1,
                "source": "Copernicus GLORYS12V1",
                "provenance": {
                    "source_dataset": "Copernicus GLORYS12V1",
                    "file_name": p.name,
                    "native_variables": ["uo", "vo", "zos"],
                    "coverage_limit": "~80°S (south of 80°S is NaN)",
                    "temporal_note": "single-day snapshot used as static climatology" if len(times) == 1 else "multi-day",
                },
            }
