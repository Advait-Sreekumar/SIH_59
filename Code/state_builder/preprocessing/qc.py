"""
Quality Control and Validation Engine.
Computes coverage and missingness statistics per variable.
Enforces coordinate monotonicity, physical ranges, and mask integrity.
"""
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import xarray as xr


class QualityController:
    """Computes dataset quality metrics and enforces physical validity rules."""

    def __init__(self, valid_ranges: Dict[str, Tuple[float, float]]):
        self.valid_ranges = valid_ranges

    def compute_coverage_summary(self, ds: xr.Dataset) -> Dict[str, Any]:
        """
        Calculates coverage %, missingness %, min, max, mean for every variable in dataset.
        """
        summary = {}
        for var_name, da in ds.data_vars.items():
            arr = da.values
            total_elements = arr.size
            nan_count = int(np.isnan(arr).sum()) if arr.dtype.kind == "f" else 0
            valid_count = total_elements - nan_count
            coverage_pct = float((valid_count / total_elements) * 100.0) if total_elements > 0 else 0.0
            missing_pct = float(100.0 - coverage_pct)

            valid_vals = arr[~np.isnan(arr)] if arr.dtype.kind == "f" else arr
            stats = {
                "total_cells": int(total_elements),
                "valid_cells": int(valid_count),
                "coverage_pct": round(coverage_pct, 2),
                "missingness_pct": round(missing_pct, 2),
                "dtype": str(arr.dtype),
                "units": da.attrs.get("units", "unknown"),
            }
            if len(valid_vals) > 0:
                stats["min"] = float(np.min(valid_vals))
                stats["max"] = float(np.max(valid_vals))
                stats["mean"] = float(np.mean(valid_vals))

            summary[var_name] = stats
        return summary

    def run_qc_checks(self, ds: xr.Dataset) -> Tuple[bool, List[str], List[str]]:
        """
        Runs comprehensive QC checks.
        Returns: (passed: bool, errors: List[str], warnings: List[str])
        """
        errors = []
        warnings = []

        # 1. Coordinates check
        for c in ["latitude", "longitude"]:
            if c not in ds.coords:
                errors.append(f"Coordinate '{c}' is missing.")
            else:
                arr = ds[c].values
                if len(arr) < 2:
                    errors.append(f"Coordinate '{c}' length < 2.")
                elif not (np.all(np.diff(arr) > 0) or np.all(np.diff(arr) < 0)):
                    errors.append(f"Coordinate '{c}' is not strictly monotonic.")

        # 2. Time check
        if "time" not in ds.coords:
            errors.append("Coordinate 'time' is missing.")
        else:
            t = pd.to_datetime(ds["time"].values)
            if len(t) != len(set(t)):
                errors.append("Duplicate timestamps detected in time coordinate.")
            if len(t) > 1 and not t.is_monotonic_increasing:
                errors.append("Timestamps are not strictly chronologically ascending.")

        # 3. Physical ranges check
        for var_name, da in ds.data_vars.items():
            if var_name in self.valid_ranges:
                expected_min, expected_max = self.valid_ranges[var_name]
                arr = da.values
                valid_vals = arr[~np.isnan(arr)] if arr.dtype.kind == "f" else arr
                if len(valid_vals) == 0:
                    warnings.append(f"Variable '{var_name}' contains no valid data (all NaNs).")
                    continue
                vmin, vmax = float(np.min(valid_vals)), float(np.max(valid_vals))
                if vmin < expected_min - 1e-4 or vmax > expected_max + 1e-4:
                    errors.append(
                        f"Variable '{var_name}' values [{vmin:.3f}, {vmax:.3f}] violate valid range [{expected_min}, {expected_max}]."
                    )

        # 4. Binary masks check
        for m in ["land_mask", "ice_shelf_mask"] + [k for k in ds.data_vars if k.startswith("valid_")]:
            if m in ds:
                vals = np.unique(ds[m].values)
                if not np.all(np.isin(vals, [0, 1])):
                    errors.append(f"Mask '{m}' contains non-binary values: {vals}.")

        passed = len(errors) == 0
        return passed, errors, warnings
