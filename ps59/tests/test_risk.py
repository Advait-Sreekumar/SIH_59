"""M4 risk-map tests: layer functions, transparent combination, explain()
traceability, contract validity, and Monte-Carlo determinism.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from ps59.contracts.risk import RiskMap
from ps59.contracts.state import GridSpec
from ps59.risk import layers as L
from ps59.risk import combine as C
from ps59.risk import hindcast as H


# --------------------------- layer functions ------------------------------- #
def test_sea_ice_hazard_is_monotone_and_bounded():
    sic = np.array([0.0, 0.15, 0.3, 0.5, 0.8, 1.0])
    h = L.sea_ice_hazard(sic, 0.15, 0.80)
    assert np.all((h >= 0) & (h <= 1))
    assert np.all(np.diff(h) >= -1e-12)          # non-decreasing in SIC
    assert h[0] == 0.0 and h[1] == 0.0           # open water -> 0
    assert h[-1] == pytest.approx(1.0)           # heavy pack -> 1
    assert L.sea_ice_hazard(np.array([np.nan]), 0.15, 0.8)[0] == 0.0


def test_static_hazard_land_is_max_and_shallow_beats_deep():
    land = np.array([[1, 0, 0]], dtype=np.int8)
    bathy = np.array([[100.0, -50.0, -3000.0]])   # land elev, shallow water, deep water
    h = L.static_hazard(land, bathy, shallow_water_m=200.0, deep_water_m=1000.0)
    assert h[0, 0] == 1.0                          # land
    assert h[0, 1] == 1.0                          # 50 m depth <= 200 m -> full grounding
    assert h[0, 2] == 0.0                          # 3000 m depth -> no grounding hazard
    # a mid-depth cell ramps strictly between
    mid = L.static_hazard(np.array([[0]]), np.array([[-600.0]]), 200.0, 1000.0)[0, 0]
    assert 0.0 < mid < 1.0


def test_encounter_probability_bounded_and_peaks_near_forecast():
    grid = GridSpec()
    fc = [{"berg_id": "b1", "lat": -65.0, "lon": 0.0, "sigma_km": 8.0}]
    lr = L.iceberg_encounter_layer(grid, fc, lead=3, safety_radius_km=10.0,
                                   n_mc=300, base_seed=59, base_confidence=0.7)
    assert lr.hazard.shape == grid.shape
    assert np.all((lr.hazard >= 0) & (lr.hazard <= 1))
    j = int(round((-65.0 - grid.lat_min) / grid.step))
    i = int(round((0.0 - grid.lon_min) / grid.step))
    assert lr.hazard[j, i] > 0.2                   # risk concentrated at the forecast
    far = lr.hazard[j, (i + 200) % grid.n_lon]
    assert far == 0.0                              # nothing far away


def test_encounter_is_deterministic_under_seed():
    grid = GridSpec()
    fc = [{"berg_id": "b1", "lat": -70.0, "lon": 10.0, "sigma_km": 12.0},
          {"berg_id": "b2", "lat": -68.0, "lon": 12.0, "sigma_km": 12.0}]
    a = L.iceberg_encounter_layer(grid, fc, 5, 10.0, 200, 59, 0.7).hazard
    b = L.iceberg_encounter_layer(grid, list(reversed(fc)), 5, 10.0, 200, 59, 0.7).hazard
    assert np.array_equal(a, b)                    # order-independent + seeded


# ----------------------- combination + explain() --------------------------- #
def _toy_layers(grid):
    z = np.zeros(grid.shape)
    enc = L.LayerResult("iceberg_encounter", z + 0.4, z + 0.7, "enc")
    sea = L.LayerResult("sea_ice", z + 0.2, z + 0.9, "sea")
    sta = L.LayerResult("static", z + 0.1, z + 0.95, "static")
    return [enc, sea, sta]


def test_combine_is_weighted_sum_clipped():
    grid = GridSpec()
    layers = _toy_layers(grid)
    weights = {"iceberg_encounter": 0.6, "sea_ice": 0.25, "static": 0.15}
    total, dom, conf = C.combine_layers(layers, weights)
    expected = 0.6 * 0.4 + 0.25 * 0.2 + 0.15 * 0.1
    assert total[0, 0] == pytest.approx(expected)
    assert dom[0, 0] == 0                           # encounter dominates
    assert conf[0, 0] == pytest.approx(0.7)         # confidence of dominant layer


def test_explain_reconstructs_total():
    grid = GridSpec()
    layers = _toy_layers(grid)
    weights = {"iceberg_encounter": 0.6, "sea_ice": 0.25, "static": 0.15}
    rm = C.build_risk_map(datetime(2020, 7, 1), grid, layers, weights, lead_days=3)
    ex = rm.explain(-65.0, 0.0)
    assert ex["total"] == pytest.approx(0.6 * 0.4 + 0.25 * 0.2 + 0.15 * 0.1)
    assert ex["iceberg_encounter"] == pytest.approx(0.6 * 0.4)
    assert ex["sea_ice"] == pytest.approx(0.25 * 0.2)
    assert ex["static"] == pytest.approx(0.15 * 0.1)
    # per-layer contributions (excluding total) sum to the total here (no clipping)
    assert sum(v for k, v in ex.items() if k != "total") == pytest.approx(ex["total"])


def test_total_risk_clipped_to_unit_interval():
    grid = GridSpec()
    z = np.ones(grid.shape)
    layers = [L.LayerResult("iceberg_encounter", z, z, "e"),
              L.LayerResult("sea_ice", z, z, "s"),
              L.LayerResult("static", z, z, "t")]
    weights = {"iceberg_encounter": 0.6, "sea_ice": 0.25, "static": 0.15}
    total, _, _ = C.combine_layers(layers, weights)
    assert total.max() <= 1.0 and total.min() >= 0.0


# ----------------------------- contract ------------------------------------ #
def test_riskmap_contract_validates_and_shapes():
    grid = GridSpec()
    layers = _toy_layers(grid)
    weights = {"iceberg_encounter": 0.6, "sea_ice": 0.25, "static": 0.15}
    rm = C.build_risk_map(datetime(2020, 7, 1), grid, layers, weights, lead_days=2)
    assert isinstance(rm, RiskMap)
    assert rm.total_risk.shape == grid.shape
    assert set(rm.layers) == {"iceberg_encounter", "sea_ice", "static"}
    assert rm.lead_time_h == 48.0
    with pytest.raises(Exception):                  # total_risk must be 2-D
        RiskMap(time=datetime(2020, 7, 1), total_risk=np.zeros((3,)),
                layers={}, weights={})


# -------------- hardening metrics (multi-origin M4 driver) ----------------- #
def test_rank_percentile_chance_and_extremes():
    band = np.arange(0.0, 1.0, 0.1)                  # 10 distinct values
    # a value above all of them -> 1.0; below all -> 0.0
    assert H.rank_percentile(2.0, band) == pytest.approx(1.0)
    assert H.rank_percentile(-1.0, band) == pytest.approx(0.0)
    # the median-ish value ranks near chance; ties count as 0.5
    mid = H.rank_percentile(0.5, band)               # 5 below, 1 equal (0.5), 4 above
    assert 0.4 < mid < 0.6
    assert np.isnan(H.rank_percentile(0.5, np.array([])))


def test_topk_capture_flags_top_fraction_only():
    band = np.linspace(0.0, 1.0, 101)                # 0.00 .. 1.00
    assert H.topk_capture(0.999, band, 0.05) == 1.0  # in the top 5%
    assert H.topk_capture(0.90, band, 0.05) == 0.0   # 0.90 is below the 95th pct
    assert H.topk_capture(0.96, band, 0.10) == 1.0   # in the top 10%
    assert np.isnan(H.topk_capture(0.5, np.array([]), 0.1))


def test_band_ocean_values_respects_land_and_halfwidth():
    grid = GridSpec()
    risk = np.arange(grid.n_lat * grid.n_lon, dtype=float).reshape(grid.shape)
    land = np.zeros(grid.shape, dtype=np.int8)
    land[:, 0] = 1                                    # column 0 is land everywhere
    ocean_cols = H.ocean_cols_by_row(land)
    j0 = 60
    vals = H.band_ocean_values(risk, grid, ocean_cols, j0, 0.0)   # only row j0
    assert vals.shape[0] == grid.n_lon - 1           # land column excluded
    # widening the band pulls in neighbouring rows -> more values
    wider = H.band_ocean_values(risk, grid, ocean_cols, j0, 0.5)
    assert wider.shape[0] > vals.shape[0]


def test_berg_bootstrap_ci_is_seeded_and_drops_nans():
    vals = [1.0, 1.0, 0.0, 0.0, np.nan, 0.5, 0.5]
    bergs = ["a", "a", "b", "b", "c", "c", "c"]       # nan dropped, 3 distinct bergs
    m1, lo1, hi1, nb1 = H.berg_bootstrap_ci(vals, bergs, n_boot=500, seed=59)
    m2, lo2, hi2, nb2 = H.berg_bootstrap_ci(vals, bergs, n_boot=500, seed=59)
    assert (m1, lo1, hi1, nb1) == (m2, lo2, hi2, nb2)   # deterministic under seed
    assert nb1 == 3                                     # nan point's berg still present via other pts
    assert lo1 <= m1 <= hi1
    m_e, lo_e, hi_e, nb_e = H.berg_bootstrap_ci([], [], n_boot=10)
    assert nb_e == 0 and np.isnan(m_e)


def test_density_by_season_is_normalised_and_land_zero():
    from ps59.risk.harden import _density_by_season
    import pandas as pd
    grid = GridSpec()
    land = np.zeros(grid.shape, dtype=np.int8)
    land[:, 0] = 1                                       # land column
    # one train berg with a handful of summer (DJF) fixes near -65, 0
    train = pd.DataFrame({"iceberg_id": ["b1"]})
    times = pd.to_datetime(["2020-01-05", "2020-01-06", "2020-01-07"])
    segments = {"s0": {"iceberg_id": "b1",
                       "lat": np.array([-65.0, -65.1, -64.9]),
                       "lon": np.array([0.0, 0.1, -0.1]),
                       "time": times}}
    dens = _density_by_season(train, segments, grid, land)
    assert set(dens) == {"DJF", "MAM", "JJA", "SON"}
    for s, d in dens.items():
        assert d.shape == grid.shape
        assert d.min() >= 0.0 and d.max() <= 1.0
        assert np.all(d[:, 0] == 0.0)                   # land forced to 0
    assert dens["DJF"].max() > 0.0                      # summer fixes produced density
    assert dens["JJA"].max() == 0.0                     # no winter fixes -> empty field
