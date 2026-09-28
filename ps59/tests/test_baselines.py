"""Baseline tests: persistence, constant-velocity, climatological drift."""
import numpy as np
import pandas as pd

from ps59.physics import baselines, dataset
from ps59.geo import geodesic_km


def _straight_track(berg="b", start="2020-01-01", n=12, dlon=0.4):
    rows = []
    t0 = pd.Timestamp(start, tz="UTC")
    for d in range(n):
        rows.append({"iceberg_id": berg, "segment_id": f"{berg}#0",
                     "timestamp": t0 + pd.Timedelta(days=d),
                     "latitude": -65.0, "longitude": 0.0 + dlon * d, "size": 100.0})
    return pd.DataFrame(rows)


def test_persistence_returns_origin():
    samples, _ = dataset.build_samples(_straight_track())
    plat, plon = baselines.predict_persistence(samples)
    assert np.allclose(plat, samples["origin_lat"])
    assert np.allclose(plon, samples["origin_lon"])


def test_constant_velocity_extrapolates_straight_line():
    # A berg moving at a constant eastward rate: CV should nail the target.
    df = _straight_track()
    samples, segments = dataset.build_samples(df)
    plat, plon = baselines.predict_constant_velocity(samples, segments, n_days=3)
    err = geodesic_km(plat, plon, samples["target_lat"].to_numpy(float),
                      samples["target_lon"].to_numpy(float))
    # only rows with prior history (origin_pos>0) are extrapolated
    hist = samples["origin_pos"].to_numpy() > 0
    assert np.median(err[hist]) < 1.0


def test_climatological_drift_learns_and_predicts():
    df = _straight_track()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    clim = baselines.build_drift_climatology(df)
    assert len(clim) > 0
    samples, _ = dataset.build_samples(df)
    plat, plon = baselines.predict_climatological_drift(samples, clim)
    # eastward drift -> predicted longitude east of origin
    assert np.all(plon >= samples["origin_lon"].to_numpy() - 1e-6)
