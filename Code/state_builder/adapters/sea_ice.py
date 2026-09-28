"""
Sea Ice Dataset Adapter.
Ingests:
1. Sea-Ice Concentration (SIC): NSIDC G02202 v06r00 CDR (REAL: projected x/y, EPSG:3412).
2. Sea-Ice Thickness (SIT): AMSR / ESA-CCI / SMOS+CS2 (2-D lat/lon).

Real-data notes (verified against data/, see docs/data_inventory.md):
- Real SIC var is ``cdr_seaice_conc`` (NOT ``cdr_sea_ice_conc``) and the file
  carries projected ``x``/``y`` coordinates in EPSG:3412 with NO lat/lon. We
  reproject x/y -> 2-D lat/lon with pyproj so the polar-stereo regridder works.
"""
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import xarray as xr

# NSIDC North/South polar-stereo used by G02202 SH CDR.
NSIDC_SOUTH_CRS = "EPSG:3412"


def _latlon_from_projected(ds: xr.Dataset, crs: str) -> Optional[tuple]:
    """Return (lat2d, lon2d) reprojected from projected x/y coords, or None."""
    if "x" not in ds.coords and "x" not in ds.variables:
        return None
    if "y" not in ds.coords and "y" not in ds.variables:
        return None
    import pyproj

    x = ds["x"].values.astype(np.float64)
    y = ds["y"].values.astype(np.float64)
    xx, yy = np.meshgrid(x, y)  # (ny, nx) matching (y, x) dim order
    transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon2d, lat2d = transformer.transform(xx, yy)
    return lat2d.astype(np.float32), lon2d.astype(np.float32)


def _pick_conc_var(ds: xr.Dataset) -> str:
    for cand in ("cdr_seaice_conc", "cdr_sea_ice_conc", "sic", "seaice_conc"):
        if cand in ds.data_vars:
            return cand
    # Fall back to the first float field that is not a CRS/flag scalar.
    for v in ds.data_vars:
        if ds[v].ndim >= 2 and "flag" not in v and v != "crs":
            return v
    return list(ds.data_vars)[0]


class SeaIceAdapter:
    """Adapter for Sea Ice raw datasets (SIC and SIT)."""

    @staticmethod
    def load_sic(file_path: Path | str, crs: str = NSIDC_SOUTH_CRS) -> Dict[str, Any]:
        """
        Load NSIDC G02202 v06r00 Sea Ice Concentration.
        Fractions outside [0,1] (flag codes: pole hole/coast/land/missing) -> NaN.
        Handles both real projected-xy files (reprojected to 2-D lat/lon) and
        lat/lon mock files.
        """
        p = Path(file_path)
        with xr.open_dataset(p) as ds:
            raw_var = _pick_conc_var(ds)
            data = ds[raw_var].values.astype(np.float32)

            # Filter flag values: valid fraction must be [0.0, 1.0]
            valid_mask = (data >= 0.0) & (data <= 1.0)
            data[~valid_mask] = np.nan

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=data.shape[0])

            if "latitude" in ds or "lat" in ds:
                lats = ds["latitude"].values if "latitude" in ds else ds["lat"].values
                lons = ds["longitude"].values if "longitude" in ds else ds["lon"].values
            else:
                reproj = _latlon_from_projected(ds, crs)
                if reproj is None:
                    raise ValueError(f"SIC file {p.name} has neither lat/lon nor projected x/y coords.")
                lats, lons = reproj

            return {
                "variable": "sic",
                "data": data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "is_2d_coords": lats is not None and lats.ndim == 2,
                "units": "fraction",
                "source": "NSIDC G02202 v06r00",
                "provenance": {
                    "source_dataset": "NSIDC G02202 v06r00 CDR",
                    "file_name": p.name,
                    "native_variable": raw_var,
                    "native_crs": crs,
                },
            }

    @staticmethod
    def load_sit(file_path: Path | str) -> Dict[str, Any]:
        """
        Load CryoSat-2 / CS2SMOS Sea Ice Thickness.
        Range check: thickness >= 0.0m and <= 10.0m.
        """
        p = Path(file_path)
        with xr.open_dataset(p) as ds:
            raw_var = "sea_ice_thickness" if "sea_ice_thickness" in ds else ("sit" if "sit" in ds else list(ds.data_vars.keys())[0])
            da = ds[raw_var]
            data = da.values.astype(np.float32)

            # Filter negative or unphysical thickness values
            valid_mask = (data >= 0.0) & (data <= 10.0)
            data[~valid_mask] = np.nan

            times = pd.to_datetime(ds["time"].values) if "time" in ds else pd.date_range("2023-01-01", periods=data.shape[0])
            lats = ds["latitude"].values if "latitude" in ds else (ds["lat"].values if "lat" in ds else None)
            lons = ds["longitude"].values if "longitude" in ds else (ds["lon"].values if "lon" in ds else None)

            return {
                "variable": "sit",
                "data": data,
                "times": times,
                "lats": lats,
                "lons": lons,
                "is_2d_coords": lats is not None and lats.ndim == 2,
                "units": "m",
                "source": "CryoSat-2 / CS2SMOS",
                "provenance": {
                    "source_dataset": "CryoSat-2 / CS2SMOS",
                    "file_name": p.name,
                    "native_variable": raw_var,
                },
            }
