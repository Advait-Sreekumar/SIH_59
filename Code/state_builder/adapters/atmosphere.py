"""
Atmosphere Dataset Adapter.
Ingests from ERA5 Single Levels:
1. Wind U (u10, m/s)
2. Wind V (v10, m/s)
3. 2m Air Temperature (t2m, Kelvin)
4. Surface Pressure (sp, hPa)
"""
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import xarray as xr


class AtmosphereAdapter:
    """Adapter for Atmospheric variables from ERA5 Reanalysis."""

    @staticmethod
    def load(file_path: Path | str) -> Dict[str, Any]:
        p = Path(file_path)
        with xr.open_dataset(p) as ds:
            # Detect the degenerate ERA5 "timeseries" product: a single point with
            # lat=lon=0 and only a `valid_time` dim (no lat/lon grid). This CANNOT
            # be regridded into a field. Return usable_as_grid=False so the builder
            # leaves wind/pressure NaN (decision: ML-absorb wind). See data_inventory §9.
            has_grid = (
                ("latitude" in ds.dims or "lat" in ds.dims)
                and ("longitude" in ds.dims or "lon" in ds.dims)
            )
            lat_vals = ds["latitude"].values if "latitude" in ds else (ds["lat"].values if "lat" in ds else np.array([0.0]))
            lon_vals = ds["longitude"].values if "longitude" in ds else (ds["lon"].values if "lon" in ds else np.array([0.0]))
            degenerate_point = (np.size(lat_vals) <= 1 and np.size(lon_vals) <= 1)

            if (not has_grid) or degenerate_point:
                return {
                    "usable_as_grid": False,
                    "wind_u": None, "wind_v": None,
                    "temperature": None, "pressure": None,
                    "times": pd.to_datetime(ds["valid_time"].values) if "valid_time" in ds else None,
                    "lats": None, "lons": None,
                    "units": {"wind_u": "m s-1", "wind_v": "m s-1", "temperature": "K", "pressure": "hPa"},
                    "source": "ERA5 single-levels timeseries (single point)",
                    "provenance": {
                        "source_dataset": "ERA5 single-levels timeseries",
                        "file_name": p.name,
                        "reason_unusable": "single-point series (lat=lon=0), not a lat/lon grid",
                        "decision": "ML-absorb wind; schema wind/pressure slots left NaN",
                    },
                }

            # ---- Gridded ERA5 path (kept for a future gridded subset / mock) ----
            u_var = "u10" if "u10" in ds else ("u" if "u" in ds else None)
            v_var = "v10" if "v10" in ds else ("v" if "v" in ds else None)
            u_data = ds[u_var].values.astype(np.float32) if u_var else None
            v_data = ds[v_var].values.astype(np.float32) if v_var else None

            # 2. Temperature (2m air temperature, Kelvin)
            t_var = "t2m" if "t2m" in ds else ("temperature" if "temperature" in ds else ("t" if "t" in ds else None))
            t_data = ds[t_var].values.astype(np.float32) if t_var else None

            # 3. Surface Pressure (Pa converted to hPa if values > 2000)
            p_var = "sp" if "sp" in ds else ("pressure" if "pressure" in ds else ("msl" if "msl" in ds else None))
            p_data = None
            if p_var:
                raw_p = ds[p_var].values.astype(np.float32)
                # Convert Pa to hPa if values are ~100,000 Pa
                if np.nanmedian(raw_p) > 2000.0:
                    p_data = raw_p / 100.0
                else:
                    p_data = raw_p

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=(u_data.shape[0] if u_data is not None else 1))
            lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
            lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values

            return {
                "usable_as_grid": True,
                "wind_u": u_data,
                "wind_v": v_data,
                "temperature": t_data,
                "pressure": p_data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "units": {
                    "wind_u": "m s-1",
                    "wind_v": "m s-1",
                    "temperature": "K",
                    "pressure": "hPa",
                },
                "source": "ERA5 Single Levels",
                "provenance": {
                    "source_dataset": "ERA5 Single Levels",
                    "file_name": p.name,
                    "native_variables": [v for v in [u_var, v_var, t_var, p_var] if v],
                },
            }
