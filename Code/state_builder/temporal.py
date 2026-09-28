"""
Temporal Alignment Engine for PS59 State Builder.
Manages target timestamp generation, ISO-8601 UTC standardization,
temporal aggregation, and gap validation.
"""
from typing import Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from state_builder.config import TemporalConfig


class TemporalManager:
    """Manages time alignment to UTC ISO-8601 coordinates."""

    def __init__(self, temporal_config: TemporalConfig):
        self.config = temporal_config

    def generate_target_timestamps(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DatetimeIndex:
        """
        Generate standardized UTC datetime series between start_date and end_date.
        """
        start = start_date or self.config.start_date
        end = end_date or self.config.end_date
        freq = self.config.frequency  # e.g., 'D' for Daily

        dates = pd.date_range(start=start, end=end, freq=freq, tz="UTC")
        return dates

    @staticmethod
    def standardize_timestamp(ts: Any) -> pd.Timestamp:
        """Parse arbitrary timestamp to standardized UTC pd.Timestamp."""
        t = pd.to_datetime(ts)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        else:
            t = t.tz_convert("UTC")
        return t

    def align_time_series(
        self,
        source_times: pd.DatetimeIndex,
        source_data: np.ndarray,
        target_times: pd.DatetimeIndex,
        method: str = "nearest",
        max_gap_hours: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align source time-series data (T_src, Y, X) to target_times (T_tgt, Y, X).
        Returns:
            aligned_data: (T_tgt, Y, X)
            validity_mask: (T_tgt,) boolean mask indicating whether target timestep had source data within max_gap_hours.
        """
        if max_gap_hours is None:
            max_gap_hours = self.config.max_interpolation_gap_hours

        src_timestamps = pd.to_datetime(source_times).tz_localize("UTC") if source_times.tz is None else source_times
        tgt_timestamps = pd.to_datetime(target_times).tz_localize("UTC") if target_times.tz is None else target_times

        n_tgt = len(tgt_timestamps)
        spatial_shape = source_data.shape[1:]
        aligned_data = np.full((n_tgt, *spatial_shape), np.nan, dtype=np.float32)
        validity = np.zeros(n_tgt, dtype=bool)

        for i, tgt_t in enumerate(tgt_timestamps):
            # Calculate time difference in hours to all source timestamps
            diff_hours = np.abs((src_timestamps - tgt_t).total_seconds()) / 3600.0
            min_idx = np.argmin(diff_hours)
            min_diff = diff_hours[min_idx]

            if min_diff <= max_gap_hours:
                aligned_data[i] = source_data[min_idx]
                validity[i] = True
            else:
                # Exceeds max gap: retain NaN
                validity[i] = False

        return aligned_data, validity

    @staticmethod
    def aggregate_hourly_to_daily(
        hourly_times: pd.DatetimeIndex,
        hourly_data: np.ndarray,
        target_days: pd.DatetimeIndex,
    ) -> np.ndarray:
        """
        Aggregate hourly dynamic fields (e.g. ERA5 wind u/v) to daily means.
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
