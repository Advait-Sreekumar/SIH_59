"""
Missing Data and Validity Masking Engine.
Enforces:
1. Per-variable validity masks: valid_<variable> (1 = valid physical observation, 0 = missing/unobserved/masked).
2. NaN is strictly preserved for missing data (Never convert NaN to zero!).
3. Land masking of oceanic fields.
4. Detection and rejection of accidental zero-filling.
"""
from typing import Dict, Optional, Tuple
import numpy as np


class MissingDataHandler:
    """Manages validity masks, land masking, and anti-zero-filling checks."""

    @staticmethod
    def create_validity_mask(data: np.ndarray, valid_range: Tuple[float, float]) -> np.ndarray:
        """
        Creates binary validity mask for variable:
        1 = Non-NaN and strictly within physical valid range.
        0 = NaN, missing, or flagged.
        """
        vmin, vmax = valid_range
        is_valid = ~np.isnan(data) & (data >= vmin) & (data <= vmax)
        return is_valid.astype(np.int8)

    @staticmethod
    def mask_land(data: np.ndarray, land_mask: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
        """Ensure ocean variables over grounded land cells are explicitly NaN."""
        res = data.copy()
        if res.ndim == 3:
            mask_3d = np.broadcast_to(land_mask == 1, res.shape)
            res[mask_3d] = fill_value
        elif res.ndim == 2:
            res[land_mask == 1] = fill_value
        return res

    @staticmethod
    def validate_no_accidental_zero_fill(
        data: np.ndarray,
        var_name: str,
        land_mask: Optional[np.ndarray] = None,
        unobserved_domain_mask: Optional[np.ndarray] = None,
    ) -> Tuple[bool, str]:
        """
        Detects accidental zero-filling in unobserved or impossible areas:
        - SST cannot be 0.0 K (-273.15 °C).
        - Temperature cannot be 0.0 K.
        - Ocean currents south of 80°S cannot have 0.0 m/s observations.
        - Ocean variables over grounded land cannot have 0.0.
        """
        if var_name.lower() in ["sst", "temperature"]:
            if (data == 0.0).any():
                return False, f"Accidental zero-fill detected: '{var_name}' contains 0.0 K (absolute zero)."

        if var_name.lower() in ["ocean_u", "ocean_v"] and unobserved_domain_mask is not None:
            # unobserved_domain_mask is 0 in unobserved zones (e.g. south of 80°S)
            if data.ndim == 3:
                unobserved_vals = data[:, unobserved_domain_mask == 0]
            else:
                unobserved_vals = data[unobserved_domain_mask == 0]

            valid_pts = ~np.isnan(unobserved_vals)
            if np.any(valid_pts):
                zero_count = int(np.sum(unobserved_vals[valid_pts] == 0.0))
                if zero_count > 0:
                    return False, f"Accidental zero-fill detected in '{var_name}' south of 80°S ({zero_count} zeros found)."

        if var_name.lower() in ["ocean_u", "ocean_v", "sst", "sic", "sit"] and land_mask is not None:
            if data.ndim == 3:
                land_vals = data[:, land_mask == 1]
            else:
                land_vals = data[land_mask == 1]
            if np.any(land_vals == 0.0):
                return False, f"Found 0.0 in oceanic variable '{var_name}' over land cells. Land must be NaN."

        return True, "Passed anti-zero-filling validation."
