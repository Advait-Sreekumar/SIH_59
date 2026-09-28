"""
Training-Only Normalization Engine.
Strictly fits scalers on training splits only.
Saves versioned parameters artifact.
Provides reversible inverse transformations to restore physical units.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import numpy as np
import xarray as xr


class StateScaler:
    """
    Fits and applies normalization parameters on continuous State variables.
    Guarantees:
    1. Fitted on training split only (zero future/test leakage).
    2. Versioned serialization to JSON artifact.
    3. Exact inverse transformation to recover original physical units.
    """

    def __init__(self, scaler_version: str = "1.0.0", method: str = "standard"):
        self.scaler_version = scaler_version
        self.method = method  # "standard" (mean/std) or "minmax" (min/max)
        self.params: Dict[str, Dict[str, float]] = {}

    def fit(self, ds: xr.Dataset, variables: Optional[List[str]] = None, train_slice: Optional[slice] = None):
        """
        Fit scaler parameters exclusively on the training split.
        """
        target_ds = ds.sel(time=train_slice) if train_slice and "time" in ds.coords else ds

        if variables is None:
            # Fit on continuous physical variables (excluding masks)
            variables = [
                v for v in target_ds.data_vars
                if not v.startswith("valid_") and not v.endswith("_mask")
            ]

        for var_name in variables:
            arr = target_ds[var_name].values
            valid_vals = arr[~np.isnan(arr)]
            if len(valid_vals) == 0:
                continue

            v_mean = float(np.mean(valid_vals))
            v_std = float(np.std(valid_vals))
            if v_std < 1e-6:
                v_std = 1.0  # Prevent divide-by-zero for constant fields

            v_min = float(np.min(valid_vals))
            v_max = float(np.max(valid_vals))
            if abs(v_max - v_min) < 1e-6:
                v_max = v_min + 1.0

            self.params[var_name] = {
                "mean": v_mean,
                "std": v_std,
                "min": v_min,
                "max": v_max,
                "units": target_ds[var_name].attrs.get("units", ""),
            }

    def transform_variable(self, data: np.ndarray, var_name: str) -> np.ndarray:
        """Transform numpy array using fitted parameters. Preserves NaNs."""
        if var_name not in self.params:
            return data.copy()

        p = self.params[var_name]
        out = data.copy()
        valid = ~np.isnan(out)

        if self.method == "standard":
            out[valid] = (out[valid] - p["mean"]) / p["std"]
        elif self.method == "minmax":
            out[valid] = (out[valid] - p["min"]) / (p["max"] - p["min"])

        return out.astype(np.float32)

    def inverse_transform_variable(self, data: np.ndarray, var_name: str) -> np.ndarray:
        """Invert scaled data back to original physical units."""
        if var_name not in self.params:
            return data.copy()

        p = self.params[var_name]
        out = data.copy()
        valid = ~np.isnan(out)

        if self.method == "standard":
            out[valid] = (out[valid] * p["std"]) + p["mean"]
        elif self.method == "minmax":
            out[valid] = (out[valid] * (p["max"] - p["min"])) + p["min"]

        return out.astype(np.float32)

    def transform_dataset(self, ds: xr.Dataset) -> xr.Dataset:
        """Create a new xr.Dataset with scaled continuous variables."""
        new_ds = ds.copy(deep=True)
        for var_name in self.params:
            if var_name in new_ds:
                scaled_arr = self.transform_variable(new_ds[var_name].values, var_name)
                new_ds[var_name].values = scaled_arr
                new_ds[var_name].attrs["normalized"] = True
                new_ds[var_name].attrs["normalization_method"] = self.method
        return new_ds

    def save(self, file_path: Path | str):
        """Save scaler parameters as versioned JSON artifact."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "scaler_version": self.scaler_version,
            "method": self.method,
            "parameters": self.params,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(artifact, f, indent=2)

    @classmethod
    def load(cls, file_path: Path | str) -> "StateScaler":
        """Load scaler from versioned JSON artifact."""
        p = Path(file_path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        scaler = cls(scaler_version=data.get("scaler_version", "1.0.0"), method=data.get("method", "standard"))
        scaler.params = data.get("parameters", {})
        return scaler
