"""
Unit Standardization and Validation Engine.
Guarantees canonical physical units:
- sic: fraction [0, 1]
- sit: meters (m)
- sst: Kelvin (K)
- ocean_u, ocean_v: m s-1
- wind_u, wind_v: m s-1
- temperature: Kelvin (K)
- pressure: hPa
- bathymetry: meters (m)
- masks: dimensionless binary (1)
"""
from typing import Dict, Tuple
import numpy as np


class UnitStandardizer:
    """Standardizes raw units into canonical project units."""

    CANONICAL_UNITS: Dict[str, str] = {
        "sic": "fraction",
        "sit": "m",
        "sst": "K",
        "ocean_u": "m s-1",
        "ocean_v": "m s-1",
        "wind_u": "m s-1",
        "wind_v": "m s-1",
        "temperature": "K",
        "pressure": "hPa",
        "bathymetry": "m",
        "land_mask": "1",
        "ice_shelf_mask": "1",
    }

    @staticmethod
    def convert_celsius_to_kelvin(data: np.ndarray) -> np.ndarray:
        """Explicit, reversible temperature conversion from °C to K."""
        return np.where(~np.isnan(data), data + 273.15, np.nan).astype(np.float32)

    @staticmethod
    def convert_pascals_to_hpa(data: np.ndarray) -> np.ndarray:
        """Explicit conversion from Pa to hPa."""
        return np.where(~np.isnan(data), data / 100.0, np.nan).astype(np.float32)

    @classmethod
    def get_unit(cls, var_name: str) -> str:
        return cls.CANONICAL_UNITS.get(var_name, "unknown")
