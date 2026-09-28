"""
Unit tests for StateScaler (normalization and parameter artifacts).
Tests:
- Fitting only on training split (no future leakage)
- Transformation and exact inverse transformation (preserving physical units)
- Saving and loading scaler artifact from JSON
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import pytest

from state_builder.normalization.scaler import StateScaler


def test_scaler_training_split_only(tmp_path):
    times = pd.date_range("2023-01-01", periods=6, freq="D")
    lats = np.array([-80.0, -70.0])
    lons = np.array([0.0, 10.0])

    # Dynamic values: Jan 1..3 has mean=10, Jan 4..6 has mean=100
    data = np.zeros((6, 2, 2), dtype=np.float32)
    data[:3] = 10.0
    data[3:] = 100.0

    ds = xr.Dataset(
        data_vars={"wind_speed": (["time", "latitude", "longitude"], data)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    scaler = StateScaler(method="standard")
    # Fit ONLY on first 3 days (training slice)
    train_slice = slice("2023-01-01", "2023-01-03")
    scaler.fit(ds, train_slice=train_slice)

    # Scaler mean must be 10.0 (NOT influenced by 100.0 from future days)
    assert scaler.params["wind_speed"]["mean"] == 10.0


def test_scaler_reversible_transform(tmp_path):
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, np.nan], dtype=np.float32)
    scaler = StateScaler(method="standard")
    scaler.params["var1"] = {
        "mean": 3.0,
        "std": 1.41421356,
        "min": 1.0,
        "max": 5.0,
        "units": "m s-1",
    }

    scaled = scaler.transform_variable(data, "var1")
    # Mean of scaled should be ~0
    assert abs(scaled[2]) < 1e-5
    # NaNs preserved
    assert np.isnan(scaled[5])

    # Invert back to physical values
    recovered = scaler.inverse_transform_variable(scaled, "var1")
    np.testing.assert_allclose(data, recovered, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_scaler_save_load_artifact(tmp_path):
    scaler = StateScaler(scaler_version="1.0.0", method="minmax")
    scaler.params["sic"] = {"min": 0.0, "max": 1.0, "mean": 0.5, "std": 0.25, "units": "fraction"}

    artifact_file = tmp_path / "scaler_params.json"
    scaler.save(artifact_file)
    assert artifact_file.exists()

    loaded_scaler = StateScaler.load(artifact_file)
    assert loaded_scaler.scaler_version == "1.0.0"
    assert loaded_scaler.method == "minmax"
    assert "sic" in loaded_scaler.params
    assert loaded_scaler.params["sic"]["max"] == 1.0
