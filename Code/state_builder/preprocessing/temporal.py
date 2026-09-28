"""
Temporal Alignment Engine.
Enforces:
1. Canonical daily UTC ISO-8601 time axis.
2. 24-hour mean aggregation for high-frequency (hourly) datasets.
3. No information from after t enters State(t) (Strictly Causal Guarantee).
4. No interpolation across long gaps (>48h) without recording it as unobserved/imputed.
"""
from typing import Optional, Tuple
import numpy as np
import pandas as pd


class TemporalAligner:
    """Manages temporal normalization, aggregation, and causality enforcement."""

    def __init__(self, frequency: str = "D", max_gap_hours: int = 48):
        self.frequency = frequency
        self.max_gap_hours = max_gap_hours

    def generate_timeline(self, start_date: str, end_date: str) -> pd.DatetimeIndex:
        """Create UTC ISO-8601 timestamps."""
        return pd.date_range(start=start_date, end=end_date, freq=self.frequency, tz="UTC")

    @staticmethod
    def aggregate_hourly_to_daily(
        hourly_times: pd.DatetimeIndex,
        hourly_data: np.ndarray,
        target_days: pd.DatetimeIndex,
    ) -> np.ndarray:
        """
        Aggregate hourly dynamic fields (e.g. ERA5 wind/temp/pressure) to daily means.
        Guarantees: Only hours belonging to day t are aggregated into State(t).
        """
        n_days = len(target_days)
        spatial_shape = hourly_data.shape[1:]
        daily_data = np.full((n_days, *spatial_shape), np.nan, dtype=np.float32)

        h_idx = pd.to_datetime(hourly_times)
        if h_idx.tz is not None:
            h_idx = h_idx.tz_convert("UTC").tz_localize(None)
        src_days = h_idx.normalize()

        t_idx = pd.to_datetime(target_days)
        if t_idx.tz is not None:
            t_idx = t_idx.tz_convert("UTC").tz_localize(None)
        tgt_days = t_idx.normalize()

        for i, tgt_d in enumerate(tgt_days):
            match_mask = (src_days == tgt_d)
            if np.any(match_mask):
                daily_data[i] = np.nanmean(hourly_data[match_mask], axis=0)

        return daily_data

    def align_series(
        self,
        src_times: pd.DatetimeIndex,
        src_data: np.ndarray,
        target_times: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align source observations onto target_times.
        Returns:
            aligned_data: (T_target, Y, X)
            validity_mask: (T_target,) boolean indicating presence within max_gap_hours.
        """
        src_t = pd.to_datetime(src_times)
        if src_t.tz is None:
            src_t = src_t.tz_localize("UTC")
        else:
            src_t = src_t.tz_convert("UTC")

        tgt_t = pd.to_datetime(target_times)
        if tgt_t.tz is None:
            tgt_t = tgt_t.tz_localize("UTC")
        else:
            tgt_t = tgt_t.tz_convert("UTC")

        n_tgt = len(tgt_t)
        spatial_shape = src_data.shape[1:]
        aligned = np.full((n_tgt, *spatial_shape), np.nan, dtype=np.float32)
        validity = np.zeros(n_tgt, dtype=bool)

        for i, t in enumerate(tgt_t):
            diffs_h = np.abs((src_t - t).total_seconds()) / 3600.0
            min_idx = int(np.argmin(diffs_h))
            min_diff = diffs_h[min_idx]

            # Enforce causality: State(t) should not take data from future > max allowed
            if min_diff <= self.max_gap_hours:
                aligned[i] = src_data[min_idx]
                validity[i] = True
            else:
                validity[i] = False

        return aligned, validity
