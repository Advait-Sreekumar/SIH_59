"""
Canonical State Schema Specification and Contract Validator.
Directly implements Section 12 & 23 of PS59 State Builder Work Handoff.

State {
  schema_version: "1.0.0"
  time: [time]
  latitude: [latitude]
  longitude: [longitude]

  variables:
    sic: [time, y, x]
    sit: [time, y, x]
    sst: [time, y, x]
    ocean_u: [time, y, x]
    ocean_v: [time, y, x]
    wind_u: [time, y, x]
    wind_v: [time, y, x]
    temperature: [time, y, x]
    pressure: [time, y, x]

  masks:
    land_mask: [y, x]
    valid_<variable>: [time, y, x]

  metadata:
    units: {...}
    grid_definition: ...
    source_versions: {...}
    generated_at: ...
}
"""
from typing import Any, Dict, List, Tuple
import numpy as np
import xarray as xr


class StateSchema:
    """Validates that an xarray Dataset complies with the canonical PS59 State schema."""

    SCHEMA_VERSION = "1.0.0"

    CANONICAL_VARIABLES = [
        "sic",
        "sit",
        "sst",
        "ocean_u",
        "ocean_v",
        "wind_u",
        "wind_v",
        "temperature",
        "pressure",
    ]

    STATIC_MASKS = [
        "land_mask",
        "ice_shelf_mask",
    ]

    REQUIRED_GLOBAL_ATTRS = [
        "schema_version",
        "model_version",
        "generated_at",
        "input_time_range",
        "spatial_reference",
        "grid_description",
    ]

    @classmethod
    def validate_dataset(cls, ds: xr.Dataset) -> Tuple[bool, List[str]]:
        """
        Validate complete compliance against PS59 State schema.
        Returns: (is_valid: bool, issues: List[str])
        """
        issues = []

        # 1. Dimensions and Coordinates
        for dim in ["time", "latitude", "longitude"]:
            if dim not in ds.coords:
                issues.append(f"Missing required coordinate: '{dim}'")
            elif ds[dim].size == 0:
                issues.append(f"Coordinate '{dim}' is empty")

        # 2. Canonical Variables Presence & Dimensions
        for var in cls.CANONICAL_VARIABLES:
            if var not in ds.data_vars:
                issues.append(f"Canonical variable '{var}' is missing from State.")
            else:
                expected_dims = ("time", "latitude", "longitude")
                if ds[var].dims != expected_dims:
                    issues.append(f"Variable '{var}' dims {ds[var].dims} != {expected_dims}")
                if "units" not in ds[var].attrs:
                    issues.append(f"Variable '{var}' is missing 'units' attribute.")

        # 3. Static Masks Presence & Dimensions
        if "land_mask" not in ds.data_vars:
            issues.append("Static mask 'land_mask' is missing from State.")
        else:
            if ds["land_mask"].dims != ("latitude", "longitude"):
                issues.append(f"Static mask 'land_mask' dims {ds['land_mask'].dims} != ('latitude', 'longitude')")

        # 4. Per-variable validity masks: valid_<variable>
        for var in cls.CANONICAL_VARIABLES:
            val_mask_name = f"valid_{var}"
            if val_mask_name not in ds.data_vars:
                issues.append(f"Per-variable validity mask '{val_mask_name}' is missing.")
            else:
                if ds[val_mask_name].dims != ("time", "latitude", "longitude"):
                    issues.append(f"Validity mask '{val_mask_name}' dims {ds[val_mask_name].dims} != ('time', 'latitude', 'longitude')")
                # Must be binary {0, 1}
                unique_vals = np.unique(ds[val_mask_name].values)
                if not np.all(np.isin(unique_vals, [0, 1])):
                    issues.append(f"Validity mask '{val_mask_name}' contains non-binary values: {unique_vals}")

        # 5. Global Attributes
        for attr in cls.REQUIRED_GLOBAL_ATTRS:
            if attr not in ds.attrs:
                issues.append(f"Missing required global attribute: '{attr}'")

        return len(issues) == 0, issues
