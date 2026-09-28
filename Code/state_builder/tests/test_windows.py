"""
Unit tests for MLSequenceGenerator (historical lookback windows and future forecast horizons).
Tests:
- Correct tensor shapes: (samples, L, channels, Y, X)
- Configurable lookback L and horizon H
- Strict causality guarantee: X[t] never contains information from after t
"""
import numpy as np
import pandas as pd
import xarray as xr
import pytest

from state_builder.sequences.windows import MLSequenceGenerator


def test_window_generator_shapes_and_causality():
    # 7 daily timesteps
    times = pd.date_range("2023-01-01", periods=7, freq="D")
    lats = np.array([-80.0, -70.0])
    lons = np.array([0.0, 10.0])

    # Dynamic variables
    sic_data = np.arange(7 * 2 * 2, dtype=np.float32).reshape(7, 2, 2)
    sst_data = np.ones((7, 2, 2), dtype=np.float32) * 273.15
    land_mask = np.zeros((2, 2), dtype=np.int8)

    ds = xr.Dataset(
        data_vars={
            "sic": (["time", "latitude", "longitude"], sic_data),
            "sst": (["time", "latitude", "longitude"], sst_data),
            "land_mask": (["latitude", "longitude"], land_mask),
        },
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    # L=3 past timesteps, H=2 forecast horizon
    seq_gen = MLSequenceGenerator(
        lookback_window_L=3,
        forecast_horizon_H=2,
        input_channels=["sic", "sst"],
        target_channel="sic",
        static_channels=["land_mask"],
    )

    windows = seq_gen.generate_windows(ds)

    # 7 timesteps with L=3 and H=2 -> N = 7 - 3 - 2 + 1 = 3 samples
    assert windows["n_samples"] == 3
    # X shape: (samples=3, L=3, C=3 (sic+sst+land_mask), Y=2, X=2)
    assert windows["X"].shape == (3, 3, 3, 2, 2)
    # Y shape: (samples=3, H=2, Y=2, X=2)
    assert windows["Y"].shape == (3, 2, 2, 2)

    # Causality check:
    # First sample X[0] covers days 0, 1, 2 (Jan 1, Jan 2, Jan 3)
    # First sample Y[0] covers days 3, 4 (Jan 4, Jan 5)
    assert windows["times_X"][0][-1] == pd.Timestamp("2023-01-03")
    assert windows["times_Y"][0][0] == pd.Timestamp("2023-01-04")
    assert windows["times_Y"][0][-1] == pd.Timestamp("2023-01-05")
    # Verify no overlap between input window and forecast horizon
    assert set(windows["times_X"][0]).isdisjoint(set(windows["times_Y"][0]))
