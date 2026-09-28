"""
Unit tests for temporal manager, time alignment, and aggregation.
"""
import numpy as np
import pandas as pd
import pytest
from state_builder.config import TemporalConfig
from state_builder.temporal import TemporalManager


@pytest.fixture
def sample_temporal_config():
    return TemporalConfig(
        resolution="1D",
        frequency="D",
        time_zone="UTC",
        format="ISO-8601",
        timestamp_anchor="00:00:00Z",
        time_coordinate_name="time",
        units="days since 1970-01-01 00:00:00 UTC",
        calendar="standard",
        max_interpolation_gap_hours=48,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )


def test_target_timestamps_generation(sample_temporal_config):
    tm = TemporalManager(sample_temporal_config)
    ts = tm.generate_target_timestamps()
    assert len(ts) == 5
    assert ts[0] == pd.Timestamp("2023-01-01 00:00:00+0000", tz="UTC")
    assert ts[-1] == pd.Timestamp("2023-01-05 00:00:00+0000", tz="UTC")


def test_hourly_to_daily_aggregation(sample_temporal_config):
    tm = TemporalManager(sample_temporal_config)
    hourly_times = pd.date_range("2023-01-01 00:00:00", periods=48, freq="h", tz="UTC")
    # 2 days of hourly data: day 1 has mean 10, day 2 has mean 20
    hourly_data = np.zeros((48, 2, 2), dtype=np.float32)
    hourly_data[:24] = 10.0
    hourly_data[24:] = 20.0

    target_days = pd.date_range("2023-01-01", periods=2, freq="D", tz="UTC")
    daily_res = tm.aggregate_hourly_to_daily(hourly_times, hourly_data, target_days)

    assert daily_res.shape == (2, 2, 2)
    np.testing.assert_allclose(daily_res[0], 10.0)
    np.testing.assert_allclose(daily_res[1], 20.0)


def test_align_with_max_gap(sample_temporal_config):
    tm = TemporalManager(sample_temporal_config)
    # Source times has day 1 and day 4 (gap of 72 hours between Jan 1 and Jan 4)
    src_times = pd.to_datetime(["2023-01-01", "2023-01-04"]).tz_localize("UTC")
    src_data = np.ones((2, 2, 2), dtype=np.float32)

    # Target is daily Jan 1..Jan 5
    tgt_times = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")

    aligned, mask = tm.align_time_series(src_times, src_data, tgt_times, max_gap_hours=12)

    assert mask[0] == True   # Jan 1 exact match (diff 0h)
    assert mask[1] == False  # Jan 2 gap 24h > 12h
    assert mask[2] == False  # Jan 3 gap 24h > 12h
    assert mask[3] == True   # Jan 4 exact match (diff 0h)
    assert mask[4] == False  # Jan 5 gap 24h > 12h
    assert np.isnan(aligned[1]).all()
