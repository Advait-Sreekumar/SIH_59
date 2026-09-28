"""
Spatial Grid Generation and Regridding Engine for PS59 State Builder.
Provides configurable grid creation, coordinate transformations, and variable-specific regridding.
"""
from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator
from state_builder.config import GridConfig


class SpatialGridManager:
    """Manages common spatial grid creation and coordinate validation."""

    def __init__(self, grid_config: GridConfig):
        self.config = grid_config
        self.lats = self.config.lats
        self.lons = self.config.lons

    @property
    def shape(self) -> Tuple[int, int]:
        return (len(self.lats), len(self.lons))

    def create_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return 2D meshgrid of (latitudes, longitudes)."""
        return np.meshgrid(self.lats, self.lons, indexing="ij")


def normalize_longitude(lons: np.ndarray, convention: str = "[-180, 180)") -> np.ndarray:
    """
    Normalize longitudes into standard conventions:
    '[-180, 180)' or '[0, 360)'.
    """
    lons = np.asarray(lons, dtype=np.float64)
    if convention == "[-180, 180)":
        return ((lons + 180.0) % 360.0) - 180.0
    elif convention == "[0, 360)":
        return lons % 360.0
    return lons


def regrid_regular_latlon(
    src_data: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    method: str = "bilinear",
    fill_value: float = np.nan,
    domain_cutoff_lat: Optional[float] = None,
) -> np.ndarray:
    """
    Regrid 2D field from source regular (lat, lon) grid to target (lat, lon) grid.
    Handles monotonic sort order (e.g., north-to-south vs south-to-north)
    and longitude wrapping (0..360 -> -180..180).
    """
    src_lats = np.asarray(src_lats, dtype=np.float64)
    src_lons = np.asarray(src_lons, dtype=np.float64)
    data = np.asarray(src_data, dtype=np.float64).copy()

    # 1. Normalize source longitudes to [-180, 180) if target is in [-180, 180)
    if (src_lons > 180.0).any():
        src_lons = normalize_longitude(src_lons, "[-180, 180)")
        lon_sort_idx = np.argsort(src_lons)
        src_lons = src_lons[lon_sort_idx]
        data = data[..., :, lon_sort_idx]

    # Ensure source latitudes are strictly increasing
    if len(src_lats) > 1 and src_lats[0] > src_lats[-1]:
        src_lats = src_lats[::-1]
        data = data[..., ::-1, :]

    # Ensure source longitudes are strictly increasing
    if len(src_lons) > 1 and not np.all(np.diff(src_lons) > 0):
        lon_sort_idx = np.argsort(src_lons)
        src_lons = src_lons[lon_sort_idx]
        data = data[..., :, lon_sort_idx]

    interp_method = "linear" if method in ["linear", "bilinear"] else "nearest"
    rgi = RegularGridInterpolator(
        (src_lats, src_lons),
        data,
        method=interp_method,
        bounds_error=False,
        fill_value=fill_value,
    )

    tgt_mesh_lat, tgt_mesh_lon = np.meshgrid(target_lats, target_lons, indexing="ij")
    points = np.stack([tgt_mesh_lat.ravel(), tgt_mesh_lon.ravel()], axis=-1)
    regridded = rgi(points).reshape(len(target_lats), len(target_lons))

    # Apply physical domain cutoff (e.g. GLORYS12V1 coverage cutoff at ~80°S)
    if domain_cutoff_lat is not None:
        cutoff_mask = tgt_mesh_lat < domain_cutoff_lat
        regridded[cutoff_mask] = fill_value

    return regridded


def regrid_categorical_mask(
    src_mask: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> np.ndarray:
    """
    Regrid discrete binary or categorical mask using nearest-neighbor interpolation
    to preserve exact integer values {0, 1} without fractional blurring.
    """
    res = regrid_regular_latlon(
        src_data=src_mask,
        src_lats=src_lats,
        src_lons=src_lons,
        target_lats=target_lats,
        target_lons=target_lons,
        method="nearest",
        fill_value=0,
    )
    return np.rint(np.nan_to_num(res, nan=0.0)).astype(np.int8)


def regrid_polar_stereo_to_latlon(
    src_data: np.ndarray,
    src_2d_lats: np.ndarray,
    src_2d_lons: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    method: str = "bilinear",
    fill_value: float = np.nan,
) -> np.ndarray:
    """
    Regrid curvilinear or 2D projected coordinate fields (e.g., NSIDC Polar Stereographic)
    onto regular target lat-lon grid.
    Uses nearest-neighbor or bilinear KD-tree interpolation.
    """
    src_2d_lats = np.asarray(src_2d_lats, dtype=np.float64).ravel()
    src_2d_lons = normalize_longitude(np.asarray(src_2d_lons, dtype=np.float64).ravel(), "[-180, 180)")
    src_values = np.asarray(src_data, dtype=np.float64).ravel()

    # Filter out invalid / NaN source points
    valid = ~np.isnan(src_values) & (src_2d_lats <= -40.0)
    pts = np.column_stack([src_2d_lats[valid], src_2d_lons[valid]])
    vals = src_values[valid]

    if len(vals) == 0:
        return np.full((len(target_lats), len(target_lons)), fill_value, dtype=np.float32)

    nn = NearestNDInterpolator(pts, vals)
    tgt_mesh_lat, tgt_mesh_lon = np.meshgrid(target_lats, target_lons, indexing="ij")
    regridded = nn(tgt_mesh_lat, tgt_mesh_lon)
    return regridded.astype(np.float32)
