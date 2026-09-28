"""
Spatial Alignment and Regridding Engine.
Enforces variable-specific interpolation:
- Bilinear interpolation for continuous physical fields (SIC, SST, Winds, Currents, Bathymetry)
- Nearest-neighbor interpolation for masks and categorical layers
- Polar stereographic to geographic projection handling
"""
from typing import Optional, Tuple
import numpy as np
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator


class SpatialAligner:
    """Manages coordinate transformations and regridding onto canonical grid."""

    def __init__(self, lat_min: float = -90.0, lat_max: float = -60.0, lat_step: float = 0.25,
                 lon_min: float = -180.0, lon_max: float = 179.75, lon_step: float = 0.25):
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.lat_step = lat_step
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.lon_step = lon_step

        n_lat = int(round((lat_max - lat_min) / lat_step)) + 1
        n_lon = int(round((lon_max - lon_min) / lon_step)) + 1
        self.lats = np.linspace(lat_min, lat_max, n_lat, dtype=np.float32)
        self.lons = np.linspace(lon_min, lon_max, n_lon, dtype=np.float32)

    @property
    def shape(self) -> Tuple[int, int]:
        return (len(self.lats), len(self.lons))

    @staticmethod
    def normalize_longitude(lons: np.ndarray, convention: str = "[-180, 180)") -> np.ndarray:
        lons = np.asarray(lons, dtype=np.float64)
        if convention == "[-180, 180)":
            return ((lons + 180.0) % 360.0) - 180.0
        return lons % 360.0

    def regrid_continuous(
        self,
        src_data: np.ndarray,
        src_lats: np.ndarray,
        src_lons: np.ndarray,
        method: str = "linear",
        fill_value: float = np.nan,
        domain_cutoff_lat: Optional[float] = None,
    ) -> np.ndarray:
        """Bilinear/Linear regridding for continuous physical variables."""
        src_lats = np.asarray(src_lats, dtype=np.float64)
        src_lons = np.asarray(src_lons, dtype=np.float64)
        data = np.asarray(src_data, dtype=np.float64).copy()

        # Normalize source longitudes to [-180, 180)
        if (src_lons > 180.0).any():
            src_lons = self.normalize_longitude(src_lons, "[-180, 180)")
            lon_idx = np.argsort(src_lons)
            src_lons = src_lons[lon_idx]
            data = data[..., :, lon_idx]

        # Ascending latitudes
        if len(src_lats) > 1 and src_lats[0] > src_lats[-1]:
            src_lats = src_lats[::-1]
            data = data[..., ::-1, :]

        # Ascending longitudes
        if len(src_lons) > 1 and not np.all(np.diff(src_lons) > 0):
            lon_idx = np.argsort(src_lons)
            src_lons = src_lons[lon_idx]
            data = data[..., :, lon_idx]

        interp_method = "linear" if method in ["linear", "bilinear"] else "nearest"
        rgi = RegularGridInterpolator(
            (src_lats, src_lons),
            data,
            method=interp_method,
            bounds_error=False,
            fill_value=fill_value,
        )

        tgt_mesh_lat, tgt_mesh_lon = np.meshgrid(self.lats, self.lons, indexing="ij")
        pts = np.stack([tgt_mesh_lat.ravel(), tgt_mesh_lon.ravel()], axis=-1)
        regridded = rgi(pts).reshape(len(self.lats), len(self.lons))

        if domain_cutoff_lat is not None:
            regridded[tgt_mesh_lat < domain_cutoff_lat] = fill_value

        return regridded.astype(np.float32)

    def regrid_mask(
        self,
        src_mask: np.ndarray,
        src_lats: np.ndarray,
        src_lons: np.ndarray,
    ) -> np.ndarray:
        """Nearest-neighbor regridding for masks to preserve discrete {0, 1}."""
        res = self.regrid_continuous(
            src_data=src_mask,
            src_lats=src_lats,
            src_lons=src_lons,
            method="nearest",
            fill_value=0.0,
        )
        return np.rint(np.nan_to_num(res, nan=0.0)).astype(np.int8)

    def regrid_polar_stereo(
        self,
        src_data: np.ndarray,
        src_2d_lats: np.ndarray,
        src_2d_lons: np.ndarray,
        fill_value: float = np.nan,
    ) -> np.ndarray:
        """Regrid from 2D polar stereographic coordinates onto canonical grid."""
        pts_lat = np.asarray(src_2d_lats, dtype=np.float64).ravel()
        pts_lon = self.normalize_longitude(np.asarray(src_2d_lons, dtype=np.float64).ravel())
        vals = np.asarray(src_data, dtype=np.float64).ravel()

        valid = ~np.isnan(vals) & (pts_lat <= -40.0)
        if not np.any(valid):
            return np.full((len(self.lats), len(self.lons)), fill_value, dtype=np.float32)

        nn = NearestNDInterpolator(np.column_stack([pts_lat[valid], pts_lon[valid]]), vals[valid])
        tgt_mesh_lat, tgt_mesh_lon = np.meshgrid(self.lats, self.lons, indexing="ij")
        res = nn(tgt_mesh_lat, tgt_mesh_lon)
        return res.astype(np.float32)
