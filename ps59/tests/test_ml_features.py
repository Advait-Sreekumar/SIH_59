"""ML feature-builder tests (M3 groundwork)."""
import numpy as np
import pandas as pd

from ps59.physics import dataset
from ps59.features.ml_features import build_features, FEATURE_NAMES, StateStatics


def _df(berg="b", start="2020-03-01", n=12):
    rows = []
    t0 = pd.Timestamp(start, tz="UTC")
    for d in range(n):
        rows.append({"iceberg_id": berg, "segment_id": f"{berg}#0",
                     "timestamp": t0 + pd.Timedelta(days=d),
                     "latitude": -65.0, "longitude": 0.0 + 0.4 * d, "size": 120.0})
    return pd.DataFrame(rows)


def test_feature_matrix_shape_and_columns():
    samples, segments = dataset.build_samples(_df())
    X, names = build_features(samples, segments)
    assert list(X.columns) == FEATURE_NAMES == names
    assert len(X) == len(samples)
    assert np.all(np.abs(X["sin_doy"]) <= 1.0) and np.all(np.abs(X["cos_doy"]) <= 1.0)


def test_recent_velocity_positive_eastward():
    samples, segments = dataset.build_samples(_df())
    X, _ = build_features(samples, segments)
    hist = samples["origin_pos"].to_numpy() > 0
    assert np.median(X.loc[hist, "recent_vE_kmday"]) > 0
    assert X["size_km2"].iloc[0] == 120.0


def test_statics_sampler_distance_and_bathymetry():
    lats = np.arange(-80.0, -39.9, 0.5)
    lons = np.arange(-180.0, 180.0, 1.0)
    dist = np.random.default_rng(59).uniform(0, 500, (lats.size, lons.size)).astype(np.float32)
    bath = np.full((lats.size, lons.size), -3000.0, np.float32)
    st = StateStatics(lats, lons, dist, bath)
    dc, bz = st.sample(np.array([-65.0]), np.array([0.0]))
    assert np.isfinite(dc[0]) and abs(bz[0] + 3000.0) < 1.0
