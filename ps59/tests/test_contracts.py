"""Contract tests — the frozen inter-module interfaces."""
from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from ps59.contracts import (
    GridSpec, StateSlice, TrajectoryPoint, IcebergForecast,
    RiskMap, Waypoint, RouteRecommendation,
)


def test_gridspec_shape():
    assert GridSpec().shape == (121, 1440)


def test_state_slice_sample_and_shape_guard():
    ss = StateSlice(
        time=datetime(2020, 7, 1),
        variables={"sic": np.full((121, 1440), 0.5, np.float32)},
        validity={"valid_sic": np.ones((121, 1440), np.int8)},
        land_mask=np.zeros((121, 1440), np.int8),
        units={"sic": "fraction"},
    )
    assert ss.sample("sic", -70.0, -45.0) == pytest.approx(0.5)
    assert np.isnan(ss.sample("sic", 10.0, 0.0))  # outside Antarctic grid

    with pytest.raises(ValidationError):
        StateSlice(time=datetime(2020, 7, 1),
                   variables={"sic": np.zeros((121,))},  # not 2-D
                   validity={}, land_mask=np.zeros((121, 1440)))


def test_forecast_requires_monotonic_leads():
    t0 = datetime(2020, 7, 1, tzinfo=timezone.utc)
    good = [
        TrajectoryPoint(lead_time_h=0, time=t0, lat=-65, lon=-45,
                        sigma_along_km=0, sigma_cross_km=0, sigma_km=0),
        TrajectoryPoint(lead_time_h=24, time=t0, lat=-65.1, lon=-45.1,
                        sigma_along_km=5, sigma_cross_km=3, sigma_km=6),
    ]
    fc = IcebergForecast(iceberg_id="a23a", origin_time=t0, origin_lat=-65,
                         origin_lon=-45, model_name="physics", track=good)
    assert fc.max_lead_h == 24

    with pytest.raises(ValidationError):
        IcebergForecast(iceberg_id="a23a", origin_time=t0, origin_lat=-65,
                        origin_lon=-45, model_name="physics", track=good[::-1])


def test_riskmap_explain_sums_layers():
    layers = {"iceberg": np.full((121, 1440), 0.4, np.float32),
              "seaice": np.full((121, 1440), 0.2, np.float32)}
    weights = {"iceberg": 0.7, "seaice": 0.3}
    total = weights["iceberg"] * layers["iceberg"] + weights["seaice"] * layers["seaice"]
    rm = RiskMap(time=datetime(2020, 7, 1), total_risk=total.astype(np.float32),
                 layers=layers, weights=weights)
    ex = rm.explain(-70, -45)
    assert ex["iceberg"] == pytest.approx(0.28, abs=1e-4)
    assert ex["total"] == pytest.approx(0.34, abs=1e-4)


def test_route_recommendation_roundtrip():
    t0 = datetime(2020, 7, 1)
    wp = lambda la, lo, d, r: Waypoint(lat=la, lon=lo, cumulative_distance_km=d, cumulative_risk=r)
    rr = RouteRecommendation(
        scenario_id="demo1", origin_time=t0,
        start=wp(-65, -45, 0, 0), goal=wp(-67, -50, 400, 2),
        recommended=[wp(-65, -45, 0, 0), wp(-67, -50, 420, 1.2)],
        baseline_shortest=[wp(-65, -45, 0, 0), wp(-67, -50, 400, 2.0)],
        recommended_distance_km=420, baseline_distance_km=400,
        recommended_total_risk=1.2, baseline_total_risk=2.0,
        risk_reduction_pct=40.0, distance_overhead_pct=5.0,
    )
    assert rr.risk_reduction_pct == 40.0
