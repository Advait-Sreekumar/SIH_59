"""
Deterministic Shared Feature Construction Engine.
Provides model-agnostic physical features:
1. Wind Magnitude and Direction
2. Ocean Current Speed and Direction
3. Day-of-Year cyclical encodings (sin, cos)
4. Normalized spatial coordinate channels
"""
from typing import Tuple
import numpy as np
import pandas as pd


class DerivedFeatureEngine:
    """Computes deterministic derived features available in both training and inference."""

    @staticmethod
    def compute_vector_magnitude(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Calculate speed/magnitude: sqrt(u^2 + v^2). Preserves NaNs."""
        mag = np.sqrt(u**2 + v**2)
        return mag.astype(np.float32)

    @staticmethod
    def compute_vector_direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        Calculate direction in degrees [0, 360).
        0° = East, 90° = North, 180° = West, 270° = South.
        """
        rad = np.arctan2(v, u)
        deg = (np.degrees(rad) + 360.0) % 360.0
        deg[np.isnan(u) | np.isnan(v)] = np.nan
        return deg.astype(np.float32)

    @staticmethod
    def compute_day_of_year_cyclical(times: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encodes calendar day of year into continuous cyclical components:
        sin_doy = sin(2 * pi * doy / 365.25)
        cos_doy = cos(2 * pi * doy / 365.25)
        """
        doy = times.dayofyear.values.astype(np.float32)
        angle = 2.0 * np.pi * doy / 365.25
        sin_doy = np.sin(angle).astype(np.float32)
        cos_doy = np.cos(angle).astype(np.float32)
        return sin_doy, cos_doy

    @staticmethod
    def compute_spatial_coordinate_channels(
        lats: np.ndarray,
        lons: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates normalized 2D spatial coordinate grids [-1.0, 1.0].
        Useful for CNN / ConvLSTM spatial awareness.
        """
        lat_mesh, lon_mesh = np.meshgrid(lats, lons, indexing="ij")
        # Normalize latitude [-90, -60] to [-1.0, 1.0]
        norm_lat = 2.0 * (lat_mesh - lats.min()) / (lats.max() - lats.min()) - 1.0
        # Normalize longitude [-180, 180] to [-1.0, 1.0]
        norm_lon = 2.0 * (lon_mesh - (-180.0)) / (360.0) - 1.0
        return norm_lat.astype(np.float32), norm_lon.astype(np.float32)
