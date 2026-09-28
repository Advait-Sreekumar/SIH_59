"""
Masking and Missing-Value Protocol for PS59 State Builder.
Strictly enforces:
1. Physical zero vs NaN distinction.
2. Anti-zero-filling sanity checks.
3. Explicit coverage masking for GLORYS12V1 ocean currents south of 80°S.
4. Categorical land and ice shelf masks.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np


class MaskManager:
    """Manages static masks and missing value validations."""

    @staticmethod
    def create_ocean_current_domain_mask(
        lats: np.ndarray,
        lons: np.ndarray,
        land_mask: np.ndarray,
        cutoff_lat: float = -80.0,
    ) -> np.ndarray:
        """
        Creates ocean_current_valid_mask:
        1 = Valid oceanic domain where GLORYS12V1 observations/reanalyses exist (lat >= cutoff_lat AND ocean).
        0 = Out-of-coverage (lat < cutoff_lat, deep ice shelf cavities, or grounded land).
        """
        lat_mesh, _ = np.meshgrid(lats, lons, indexing="ij")
        valid_domain = (lat_mesh >= cutoff_lat) & (land_mask == 0)
        return valid_domain.astype(np.int8)

    @staticmethod
    def apply_land_mask_to_ocean_vars(
        data: np.ndarray,
        land_mask: np.ndarray,
        fill_value: float = np.nan,
    ) -> np.ndarray:
        """
        Ensure oceanic physical variables (SST, ocean_u, ocean_v) are explicitly NaN
        over grounded land cells. Never fill land with 0.0 m/s or 0.0 K.
        """
        data = data.copy()
        # If 3D (time, lat, lon), broadcast land_mask
        if data.ndim == 3:
            mask_3d = np.broadcast_to(land_mask == 1, data.shape)
            data[mask_3d] = fill_value
        elif data.ndim == 2:
            data[land_mask == 1] = fill_value
        return data

    @staticmethod
    def validate_no_accidental_zero_fill(
        array: np.ndarray,
        var_name: str,
        land_mask: Optional[np.ndarray] = None,
        expected_missing_mask: Optional[np.ndarray] = None,
    ) -> Tuple[bool, str]:
        """
        Sanity check to detect accidental zero-filling of missing regions.
        If an ocean-current or SST variable has exact zeros in known unobserved regions
        (e.g., south of 80°S or over land where observations cannot exist), this flags an error.
        """
        # Check SST: SST cannot physically be 0.0 Kelvin (-273.15 °C) anywhere on Earth!
        if var_name.lower() == "sst":
            if (array == 0.0).any():
                return False, f"CRITICAL: Accidental zero-fill detected in '{var_name}' (SST has 0.0 K, which is absolute zero)."

        # Check ocean currents south of 80°S
        if var_name.lower() in ["ocean_u", "ocean_v"] and expected_missing_mask is not None:
            # expected_missing_mask has 1 where GLORYS is OUT OF DOMAIN (e.g. lat < -80)
            if array.ndim == 3:
                missing_zone_vals = array[:, expected_missing_mask == 0]
            else:
                missing_zone_vals = array[expected_missing_mask == 0]
            # Check if there are non-NaN values in unobserved zone
            valid_count = np.sum(~np.isnan(missing_zone_vals))
            if valid_count > 0:
                zero_count = np.sum(missing_zone_vals == 0.0)
                if zero_count > 0:
                    return False, (
                        f"CRITICAL: Accidental zero-fill detected in '{var_name}' south of 80°S! "
                        f"Found {zero_count} zeros where observations do not exist. Missing data must be NaN."
                    )

        # Check land cells for ocean currents
        if var_name.lower() in ["ocean_u", "ocean_v", "sst"] and land_mask is not None:
            if array.ndim == 3:
                land_vals = array[:, land_mask == 1]
            else:
                land_vals = array[land_mask == 1]
            if np.any(land_vals == 0.0):
                return False, f"CRITICAL: Found 0.0 in '{var_name}' over grounded land cells. Land must be NaN, not physical zero."

        return True, "Passed anti-zero-filling validation."
