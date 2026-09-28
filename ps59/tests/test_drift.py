"""Physics drift-model tests using a synthetic uniform-current forcing field."""
import numpy as np
import pandas as pd

from ps59.physics.drift import ForcingField, DriftModel, DriftParams
from ps59.geo import geodesic_km, enu_step_km


def _uniform_forcing(u_ms=0.1, v_ms=0.0):
    clat = np.arange(-80.0, -39.9, 1.0)
    clon = np.arange(-180.0, 180.0, 2.0)
    u = np.full((clat.size, clon.size), u_ms, np.float32)
    v = np.full((clat.size, clon.size), v_ms, np.float32)
    sic = np.zeros((12, clat.size, clon.size), np.float32)
    return ForcingField(clat, clon, u, v, clat, clon, sic)


def _sample(lat=-65.0, lon=0.0, lead=1):
    return pd.DataFrame([{
        "iceberg_id": "b", "segment_id": "b#0", "origin_pos": 0,
        "origin_time": pd.Timestamp("2020-01-15", tz="UTC"),
        "origin_lat": lat, "origin_lon": lon, "lead_days": lead,
        "target_time": pd.Timestamp("2020-01-16", tz="UTC"),
        "target_lat": lat, "target_lon": lon, "origin_size": 100.0,
    }])


def test_full_transfer_moves_with_current():
    # a_w=1, no deflection, no ice: berg drifts at the current speed.
    ff = _uniform_forcing(u_ms=0.1)
    model = DriftModel(ff, DriftParams(a_w=1.0, theta_deg=0.0, a_ice=0.0))
    s = _sample(lead=1)
    plat, plon = model.predict(s)
    e, n = enu_step_km(s["origin_lat"][0], s["origin_lon"][0], plat[0], plon[0])
    assert abs(e - 8.64) < 0.6   # 0.1 m/s * 86.4 km/day * 1 day
    assert abs(n) < 0.6


def test_zero_transfer_is_persistence():
    ff = _uniform_forcing(u_ms=0.3)
    model = DriftModel(ff, DriftParams(a_w=0.0, theta_deg=0.0, a_ice=0.0))
    s = _sample(lead=3)
    plat, plon = model.predict(s)
    assert abs(plat[0] - s["origin_lat"][0]) < 1e-6
    assert abs(plon[0] - s["origin_lon"][0]) < 1e-6


def test_fit_recovers_transfer_fraction():
    # Generate targets from a known a_w, then check the fit lands close.
    ff = _uniform_forcing(u_ms=0.1)
    truth = DriftModel(ff, DriftParams(a_w=0.5, theta_deg=0.0, a_ice=0.0))
    rows = []
    for i, lon in enumerate(np.linspace(-40, 40, 25)):
        s = _sample(lat=-65.0, lon=float(lon), lead=int([1, 2, 3, 5, 7][i % 5]))
        plat, plon = truth.predict(s)
        r = s.iloc[0].to_dict()
        r["target_lat"], r["target_lon"] = plat[0], plon[0]
        rows.append(r)
    train = pd.DataFrame(rows)
    fitted = DriftModel(ff).fit(train)
    assert abs(fitted.a_w - 0.5) < 0.1
