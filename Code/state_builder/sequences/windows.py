"""
Reusable ML Sequence / Window Generator.
Transforms standardized State into spatio-temporal ML tensors:
X[t-L+1:t] = (samples, L, channels, Y, X)
Y[t+1:t+H] = (samples, H, Y, X)

Strictly guarantees that X[t] contains ZERO future information from after t.
"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import xarray as xr


class MLSequenceGenerator:
    """
    Constructs rolling historical input windows and future target horizons.
    Fully configurable for downstream forecasting teammates (Person 2 & 3).
    """

    def __init__(
        self,
        lookback_window_L: int = 3,
        forecast_horizon_H: int = 1,
        input_channels: Optional[List[str]] = None,
        target_channel: str = "sic",
        static_channels: Optional[List[str]] = None,
    ):
        self.L = lookback_window_L
        self.H = forecast_horizon_H
        self.input_channels = input_channels or ["sic", "sst", "ocean_u", "ocean_v", "wind_u", "wind_v"]
        self.target_channel = target_channel
        self.static_channels = static_channels or ["land_mask", "bathymetry"]

    def generate_windows(
        self,
        ds: xr.Dataset,
    ) -> Dict[str, Any]:
        """
        Extracts rolling windows from State dataset:
        Returns:
            X: np.ndarray of shape (N, L, C_total, Y, X)
            Y: np.ndarray of shape (N, H, Y, X) if target_channel is present
            times_X: list of DatetimeIndex slices for input windows
            times_Y: list of DatetimeIndex slices for forecast targets
            channel_names: list of channel names in C_total dimension
        """
        all_times = pd.to_datetime(ds["time"].values)
        T_total = len(all_times)
        min_required = self.L + self.H

        if T_total < min_required:
            raise ValueError(
                f"Insufficient timesteps in dataset: found {T_total}, but lookback L={self.L} "
                f"+ horizon H={self.H} requires at least {min_required}."
            )

        n_samples = T_total - self.L - self.H + 1
        lat_len = ds.sizes["latitude"]
        lon_len = ds.sizes["longitude"]

        # Collect dynamic channel data arrays: shape (T, C_dyn, Y, X)
        dyn_data_list = []
        dyn_names = []
        for ch in self.input_channels:
            if ch in ds:
                dyn_data_list.append(ds[ch].values.astype(np.float32))
                dyn_names.append(ch)

        if not dyn_data_list:
            raise ValueError(f"None of the configured input channels {self.input_channels} found in dataset.")

        # Stack dynamic channels: (T, C_dyn, Y, X)
        dyn_tensor = np.stack(dyn_data_list, axis=1)
        C_dyn = len(dyn_names)

        # Collect static channel arrays: shape (C_static, Y, X)
        static_data_list = []
        static_names = []
        for st in self.static_channels:
            if st in ds:
                static_data_list.append(ds[st].values.astype(np.float32))
                static_names.append(st)

        has_static = len(static_data_list) > 0
        if has_static:
            static_tensor = np.stack(static_data_list, axis=0)  # (C_stat, Y, X)
            C_stat = len(static_names)
        else:
            static_tensor = None
            C_stat = 0

        C_total = C_dyn + C_stat
        all_channel_names = dyn_names + static_names

        # Preallocate output tensors
        X = np.zeros((n_samples, self.L, C_total, lat_len, lon_len), dtype=np.float32)
        has_target = self.target_channel in ds
        Y = np.zeros((n_samples, self.H, lat_len, lon_len), dtype=np.float32) if has_target else None

        target_data = ds[self.target_channel].values.astype(np.float32) if has_target else None

        times_X = []
        times_Y = []

        for i in range(n_samples):
            # Input window strictly from index i to i + L
            # Time t of observation is at index i + L - 1
            input_slice = dyn_tensor[i : i + self.L]  # shape: (L, C_dyn, Y, X)

            if has_static:
                # Broadcast static tensor across L time steps: (L, C_stat, Y, X)
                static_broadcast = np.repeat(static_tensor[np.newaxis, ...], self.L, axis=0)
                # Combine dynamic and static channels: (L, C_total, Y, X)
                combined_window = np.concatenate([input_slice, static_broadcast], axis=1)
            else:
                combined_window = input_slice

            X[i] = combined_window
            times_X.append(all_times[i : i + self.L])

            # Future horizon strictly starts at index i + L up to i + L + H
            # Guaranteed NO OVERLAP with input window
            if has_target:
                Y[i] = target_data[i + self.L : i + self.L + self.H]
                times_Y.append(all_times[i + self.L : i + self.L + self.H])

        return {
            "X": X,
            "Y": Y,
            "times_X": times_X,
            "times_Y": times_Y,
            "channels": all_channel_names,
            "n_samples": n_samples,
            "shape_X": X.shape,
            "shape_Y": Y.shape if Y is not None else None,
        }
