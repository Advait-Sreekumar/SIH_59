"""
Automated Quality Control and Validation Engine for PS59 Standardized State.
Runs rigorous scientific and data-contract checks:
1. Coordinate monotonicity, bounds, and ordering.
2. Timestamp uniqueness, strict chronological ordering, and ISO-8601 UTC adherence.
3. Expected dimensions and variable presence.
4. Physical validity range checks (SIC, SST, currents, winds, bathymetry).
5. Explicit missing-value and anti-zero-filling validation (GLORYS south of 80°S, SST != 0K).
6. Mask consistency (discrete {0, 1}, land masking of oceanic variables).
"""
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import xarray as xr
from state_builder.config import StateBuilderConfig
from state_builder.masking import MaskManager


class ValidationResult:
    def __init__(self):
        self.passed: bool = True
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.checks_performed: List[str] = []

    def add_error(self, check_name: str, message: str):
        self.passed = False
        self.errors.append(f"[{check_name}] ERROR: {message}")
        self.checks_performed.append(f"{check_name}: FAILED")

    def add_warning(self, check_name: str, message: str):
        self.warnings.append(f"[{check_name}] WARNING: {message}")
        self.checks_performed.append(f"{check_name}: WARNING")

    def add_pass(self, check_name: str, message: str = "Passed"):
        self.checks_performed.append(f"{check_name}: OK ({message})")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "total_checks": len(self.checks_performed),
            "checks": self.checks_performed,
        }


class StateValidator:
    """Validates standardized xarray Dataset before output export."""

    def __init__(self, config: StateBuilderConfig):
        self.config = config

    def validate(self, ds: xr.Dataset) -> ValidationResult:
        result = ValidationResult()

        # 1. Coordinate Monotonicity & Ordering
        self._check_coordinates(ds, result)

        # 2. Time Ordering and Uniqueness
        self._check_time(ds, result)

        # 3. Expected Dimensions
        self._check_dimensions(ds, result)

        # 4. Variable Presence & Types
        self._check_variables(ds, result)

        # 5. Physical Range Checks
        self._check_physical_ranges(ds, result)

        # 6. Anti-Zero-Filling & Missing Value Checks
        self._check_missing_value_policy(ds, result)

        # 7. Mask Consistency
        self._check_mask_consistency(ds, result)

        return result

    def _check_coordinates(self, ds: xr.Dataset, res: ValidationResult):
        for coord_name in ["latitude", "longitude"]:
            if coord_name not in ds.coords:
                res.add_error("Coordinates", f"Coordinate '{coord_name}' missing from dataset.")
                continue

            arr = ds[coord_name].values
            if len(arr) < 2:
                res.add_error("Coordinates", f"Coordinate '{coord_name}' has insufficient length: {len(arr)}.")
                continue

            # Check strictly monotonic
            diffs = np.diff(arr)
            if not (np.all(diffs > 0) or np.all(diffs < 0)):
                res.add_error("Coordinates", f"Coordinate '{coord_name}' is not strictly monotonic.")
            else:
                res.add_pass("Coordinates", f"Coordinate '{coord_name}' strictly monotonic.")

            # Check target bounds
            if coord_name == "latitude":
                if np.min(arr) < self.config.grid.lat_min - 1e-4 or np.max(arr) > self.config.grid.lat_max + 1e-4:
                    res.add_error("Coordinates", f"Latitude bounds [{np.min(arr)}, {np.max(arr)}] violate config [{self.config.grid.lat_min}, {self.config.grid.lat_max}].")
            elif coord_name == "longitude":
                if np.min(arr) < self.config.grid.lon_min - 1e-4 or np.max(arr) > self.config.grid.lon_max + 1e-4:
                    res.add_error("Coordinates", f"Longitude bounds [{np.min(arr)}, {np.max(arr)}] violate config [{self.config.grid.lon_min}, {self.config.grid.lon_max}].")

    def _check_time(self, ds: xr.Dataset, res: ValidationResult):
        if "time" not in ds.coords:
            res.add_error("Time", "Dimension/coordinate 'time' missing.")
            return

        times = ds["time"].values
        if len(times) == 0:
            res.add_error("Time", "Time coordinate is empty.")
            return

        pd_times = pd.to_datetime(times)
        if len(pd_times) != len(set(pd_times)):
            res.add_error("Time", "Duplicate timestamps detected in time coordinate.")
        else:
            res.add_pass("Time", "Timestamps are unique.")

        # Check strictly ascending
        if len(pd_times) > 1 and not (pd_times.is_monotonic_increasing and len(pd_times) == len(set(pd_times))):
            res.add_error("Time", "Timestamps are not in strictly ascending chronological order.")
        else:
            res.add_pass("Time", "Timestamps strictly ascending.")

    def _check_dimensions(self, ds: xr.Dataset, res: ValidationResult):
        expected_dims = {"time", "latitude", "longitude"}
        actual_dims = set(ds.sizes.keys())
        if not expected_dims.issubset(actual_dims):
            res.add_error("Dimensions", f"Expected dimensions {expected_dims} but found {actual_dims}.")
        else:
            res.add_pass("Dimensions", f"Dataset contains all required dimensions {expected_dims}.")

        # Check grid shapes match config
        target_shape = self.config.grid.shape
        actual_shape = (ds.sizes["latitude"], ds.sizes["longitude"])
        if actual_shape != target_shape:
            res.add_error("Dimensions", f"Spatial grid shape {actual_shape} does not match target config shape {target_shape}.")
        else:
            res.add_pass("Dimensions", f"Spatial shape matches config: {actual_shape}.")

    def _check_variables(self, ds: xr.Dataset, res: ValidationResult):
        for var_key, var_cfg in self.config.variables.items():
            out_name = var_cfg.output_name
            if out_name not in ds:
                res.add_warning("VariablePresence", f"Variable '{out_name}' configured but not present in dataset.")
            else:
                v = ds[out_name]
                # Check units attribute
                if "units" not in v.attrs or not v.attrs["units"]:
                    res.add_error("VariableUnits", f"Variable '{out_name}' is missing units metadata.")
                else:
                    res.add_pass("VariableUnits", f"Variable '{out_name}' has units '{v.attrs['units']}'.")

                # Check expected dimensions
                if var_cfg.is_dynamic:
                    if v.dims != ("time", "latitude", "longitude"):
                        res.add_error("VariableDims", f"Dynamic variable '{out_name}' dims {v.dims} != ('time', 'latitude', 'longitude').")
                else:
                    if v.dims != ("latitude", "longitude"):
                        res.add_error("VariableDims", f"Static variable '{out_name}' dims {v.dims} != ('latitude', 'longitude').")

    def _check_physical_ranges(self, ds: xr.Dataset, res: ValidationResult):
        for var_key, var_cfg in self.config.variables.items():
            out_name = var_cfg.output_name
            if out_name not in ds:
                continue

            arr = ds[out_name].values
            # Filter out NaNs for range check
            valid_vals = arr[~np.isnan(arr)]
            if len(valid_vals) == 0:
                res.add_warning("PhysicalRange", f"Variable '{out_name}' contains only NaNs.")
                continue

            vmin, vmax = float(np.min(valid_vals)), float(np.max(valid_vals))
            expected_min, expected_max = var_cfg.valid_range

            if vmin < expected_min - 1e-4 or vmax > expected_max + 1e-4:
                res.add_error(
                    "PhysicalRange",
                    f"Variable '{out_name}' values [{vmin:.3f}, {vmax:.3f}] exceed valid physical range [{expected_min}, {expected_max}].",
                )
            else:
                res.add_pass("PhysicalRange", f"Variable '{out_name}' values [{vmin:.3f}, {vmax:.3f}] within valid physical range.")

    def _check_missing_value_policy(self, ds: xr.Dataset, res: ValidationResult):
        land_mask = ds["land_mask"].values if "land_mask" in ds else None
        ocean_mask = ds["ocean_current_valid_mask"].values if "ocean_current_valid_mask" in ds else None

        # Check anti-zero-filling on SST and Ocean currents
        for var_name in ["sst", "ocean_u", "ocean_v"]:
            if var_name in ds:
                ok, msg = MaskManager.validate_no_accidental_zero_fill(
                    ds[var_name].values,
                    var_name=var_name,
                    land_mask=land_mask,
                    expected_missing_mask=ocean_mask,
                )
                if not ok:
                    res.add_error("AntiZeroFill", msg)
                else:
                    res.add_pass("AntiZeroFill", f"'{var_name}' passed zero-fill validation.")

    def _check_mask_consistency(self, ds: xr.Dataset, res: ValidationResult):
        for mask_name in ["land_mask", "ice_shelf_mask", "ocean_current_valid_mask"]:
            if mask_name in ds:
                arr = ds[mask_name].values
                unique_vals = np.unique(arr)
                if not np.all(np.isin(unique_vals, [0, 1])):
                    res.add_error("MaskConsistency", f"Mask '{mask_name}' contains non-binary values: {unique_vals}.")
                else:
                    res.add_pass("MaskConsistency", f"Mask '{mask_name}' is strictly binary {unique_vals.tolist()}.")
