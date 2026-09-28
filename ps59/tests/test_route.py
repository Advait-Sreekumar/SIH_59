"""M5 route-planner tests: 16-connected geodesic graph, SIC speed model,
time-dependent risk field, A* optimality + three planners, Pareto rule,
Monte-Carlo evaluation determinism, data-generated explanation, and the
RouteRecommendation contract. All synthetic + deterministic (no artifacts).
"""
from __future__ import annotations

import heapq
from datetime import datetime

import numpy as np
import pytest

from ps59.contracts.route import RouteRecommendation, Waypoint
from ps59.contracts.state import GridSpec
from ps59.geo import geodesic_km
from ps59.route import evaluate, explain, pareto
from ps59.route.graph import GridGraph, _OFFSETS
from ps59.route.planner import plan
from ps59.route.risk_field import RiskField
from ps59.route.speed import VesselSpeed

LEADS = [0, 1, 2, 3, 5, 7]
NAMES = ["iceberg_encounter", "sea_ice", "static"]
WEIGHTS = {"iceberg_encounter": 0.6, "sea_ice": 0.25, "static": 0.15}


def _grid(ny=9, nx=9):
    return GridSpec(n_lat=ny, n_lon=nx, lat_min=-70.0, lat_max=-70.0 + 0.25 * (ny - 1),
                    lon_min=0.0, lon_max=0.25 * (nx - 1), step=0.25)


def _vessel():
    return VesselSpeed(v_open_kmh=25.9, v_min_kmh=3.7, sic_free=0.15, sic_slow=0.80,
                       hard_avoid_sic=0.90, nan_speed_kmh=3.7, vessel_class="test")


def _rf(g, risk=None, sic=None, static_h=None, risk_by_lead=None):
    ny, nx = g.shape
    if risk_by_lead is None:
        base = np.zeros((ny, nx)) if risk is None else risk
        risk_by_lead = {L: base.copy() for L in LEADS}
    sicf = np.zeros((ny, nx)) if sic is None else sic
    sh = np.zeros((ny, nx)) if static_h is None else static_h
    stacks = {L: np.zeros((3, ny, nx)) for L in LEADS}
    return RiskField(g, LEADS, risk_by_lead, {L: sicf.copy() for L in LEADS},
                     {L: np.ones((ny, nx)) for L in LEADS}, stacks, NAMES, dict(WEIGHTS),
                     sh, np.zeros((ny, nx), np.int8), datetime(2020, 7, 1), 0.80)


# ------------------------------- graph ------------------------------------- #
def test_graph_is_16_connected_king_plus_knight():
    assert len(_OFFSETS) == 16
    assert len(set(_OFFSETS)) == 16
    for dj, di in _OFFSETS:                       # king (max|.|=1) or knight (1,2)
        s = sorted((abs(dj), abs(di)))
        assert s in ([0, 1], [1, 1], [1, 2])


def test_graph_path_length_tracks_geodesic_within_a_few_percent():
    g = _grid(9, 9)
    gr = GridGraph.build(g, np.zeros(g.shape))
    rf = _rf(g)
    r = plan(gr, rf, _vessel(), (0, 0), (8, 8), "shortest", 0.0, 1.0)
    assert r.feasible
    lat0, lon0 = rf.latlon_of(0, 0)
    lat1, lon1 = rf.latlon_of(8, 8)
    straight = geodesic_km(lat0, lon0, lat1, lon1)
    # 16-connectivity keeps the discretised path within a few % of the geodesic
    assert r.distance_km == pytest.approx(straight, rel=0.05)


def test_nearest_navigable_snaps_off_land():
    g = _grid(7, 7)
    sh = np.zeros(g.shape); sh[3, 3] = 1.0
    gr = GridGraph.build(g, sh)
    assert gr.is_blocked(3, 3)
    snap = gr.nearest_navigable(3, 3)
    assert snap is not None and not gr.is_blocked(*snap)


# ------------------------------- speed ------------------------------------- #
def test_speed_monotone_hardavoid_and_nan():
    v = _vessel()
    sic = np.array([0.0, 0.15, 0.4, 0.8, 0.89])
    sp = v.speed_kmh(sic)
    assert np.all(np.diff(sp) <= 1e-9)            # non-increasing in SIC
    assert sp[0] == pytest.approx(25.9)           # open water = full speed
    assert v.speed_kmh(0.95) < v.v_min_kmh        # above hard-avoid: crawl
    assert v.speed_kmh(float("nan")) == pytest.approx(3.7)   # NaN -> cautious min
    assert v.navigable(0.5) and not v.navigable(0.95)
    assert v.navigable(float("nan"))              # unknown ice is not a hard wall


def test_vessel_from_class_selects_profile_and_falls_back():
    cfg = {
        "vessel": {"class": "PC5", "v_open_water_kmh": 25.9, "v_min_kmh": 3.7,
                   "sic_free": 0.15, "sic_slow": 0.80, "hard_avoid_sic": 0.90,
                   "nan_speed_kmh": 3.7},
        "vessel_classes": {
            "pc5": {"class": "PC5", "v_open_water_kmh": 25.9, "v_min_kmh": 3.7,
                    "sic_free": 0.15, "sic_slow": 0.80, "hard_avoid_sic": 0.90,
                    "nan_speed_kmh": 3.7},
            "icebreaker": {"class": "PC3", "v_open_water_kmh": 29.6, "v_min_kmh": 5.6,
                           "sic_free": 0.30, "sic_slow": 0.95, "hard_avoid_sic": 0.99,
                           "nan_speed_kmh": 5.6}},
    }
    ib = VesselSpeed.from_class(cfg, "icebreaker")
    pc5 = VesselSpeed.from_class(cfg, "pc5")
    # the icebreaker forces heavier pack: navigable where the PC5 is walled out
    assert ib.navigable(0.95) and not pc5.navigable(0.95)
    assert ib.hard_avoid_sic == pytest.approx(0.99)
    # unknown / None class name falls back to the default `vessel` profile
    assert VesselSpeed.from_class(cfg, None).vessel_class == "PC5"
    assert VesselSpeed.from_class(cfg, "nonesuch").vessel_class == "PC5"


# --------------------------- risk field (time) ----------------------------- #
def test_risk_at_interpolates_between_leads():
    g = _grid(5, 5)
    rbl = {L: np.full(g.shape, float(L) / 10.0) for L in LEADS}  # risk == lead/10
    rf = _rf(g, risk_by_lead=rbl)
    r1, _ = rf.risk_at(2, 2, 24.0)                 # exactly lead 1 -> 0.1
    assert r1 == pytest.approx(0.1)
    rmid, _ = rf.risk_at(2, 2, 36.0)               # 1.5 d between lead 1 and 2
    assert rmid == pytest.approx(0.15, abs=1e-9)


def test_risk_beyond_last_lead_holds_and_flags_extrapolated():
    g = _grid(5, 5)
    rbl = {L: np.full(g.shape, float(L) / 10.0) for L in LEADS}
    rf = _rf(g, risk_by_lead=rbl)
    r, extr = rf.risk_at(2, 2, 24.0 * 30)          # far beyond 7 d
    assert extr is True
    assert r == pytest.approx(0.7)                 # holds the last (lead-7) map


def test_nan_risk_is_elevated_not_safe():
    g = _grid(5, 5)
    rbl = {L: np.full(g.shape, np.nan) for L in LEADS}
    rf = _rf(g, risk_by_lead=rbl)
    r, unc = rf.risk_at(2, 2, 0.0)
    assert unc is True and r == pytest.approx(0.80)   # nan_risk, never 0


def test_recombine_changes_total_under_perturbed_weights():
    g = _grid(4, 4)
    stacks = {L: np.zeros((3, *g.shape)) for L in LEADS}
    for L in LEADS:
        stacks[L][0] = 0.5                          # iceberg layer = 0.5 everywhere
    rf = RiskField(g, LEADS, {L: np.full(g.shape, 0.3) for L in LEADS},
                   {L: np.zeros(g.shape) for L in LEADS}, {L: np.ones(g.shape) for L in LEADS},
                   stacks, NAMES, dict(WEIGHTS), np.zeros(g.shape),
                   np.zeros(g.shape, np.int8), datetime(2020, 7, 1), 0.80)
    rf2 = rf.recombine({"iceberg_encounter": WEIGHTS["iceberg_encounter"] * 1.2})
    assert rf2.risk_by_lead[0][0, 0] > rf.recombine({}).risk_by_lead[0][0, 0]


# ----------------------------- planner / A* -------------------------------- #
def _dijkstra_km(gr, start, goal):
    """Reference least-distance (no heuristic) for the shortest objective."""
    dist = {start: 0.0}
    pq = [(0.0, start)]
    seen = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in seen:
            continue
        seen.add(u)
        if u == goal:
            return d
        for nj, ni, e in gr.neighbors(*u):
            nd = d + e
            if nd < dist.get((nj, ni), float("inf")):
                dist[(nj, ni)] = nd
                heapq.heappush(pq, (nd, (nj, ni)))
    return float("inf")


def test_astar_shortest_matches_dijkstra_optimal():
    g = _grid(9, 9)
    sh = np.zeros(g.shape); sh[4, 2:7] = 1.0        # partial barrier to force detour
    gr = GridGraph.build(g, sh)
    rf = _rf(g, static_h=sh)
    r = plan(gr, rf, _vessel(), (0, 0), (8, 8), "shortest", 0.0, 1.0)
    assert r.feasible
    assert r.distance_km == pytest.approx(_dijkstra_km(gr, (0, 0), (8, 8)), rel=1e-9)


def test_risk_aware_detours_and_cuts_exposure():
    g = _grid(9, 9)
    risk = np.zeros(g.shape)
    risk[3:6, 4] = 0.5                              # high-risk column athwart the direct line
    rf = _rf(g, risk=risk)
    ves = _vessel()
    gr = GridGraph.build(g, np.zeros(g.shape))
    shortest = plan(gr, rf, ves, (0, 0), (8, 8), "shortest", 0.0, 1.0)
    risky = plan(gr, rf, ves, (0, 0), (8, 8), "risk_aware", 8.0, 1.0)
    assert shortest.feasible and risky.feasible
    assert risky.risk_exposure <= shortest.risk_exposure + 1e-9
    assert risky.distance_km >= shortest.distance_km - 1e-6   # safety costs distance


def test_start_on_land_is_infeasible():
    g = _grid(7, 7)
    sh = np.zeros(g.shape); sh[0, 0] = 1.0
    gr = GridGraph.build(g, sh)
    r = plan(gr, _rf(g, static_h=sh), _vessel(), (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    assert not r.feasible and "start" in r.note


def test_goal_in_hazard_is_infeasible():
    g = _grid(7, 7)
    sh = np.zeros(g.shape); sh[6, 6] = 1.0
    gr = GridGraph.build(g, sh)
    r = plan(gr, _rf(g, static_h=sh), _vessel(), (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    assert not r.feasible and "goal" in r.note


def test_no_feasible_route_when_walled_off():
    g = _grid(7, 7)
    sh = np.zeros(g.shape); sh[3:5, :] = 1.0        # 2-row wall defeats knight jumps
    gr = GridGraph.build(g, sh)
    r = plan(gr, _rf(g, static_h=sh), _vessel(), (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    assert not r.feasible and "unreachable" in r.note


def test_hard_avoid_sic_blocks_traversal():
    g = _grid(5, 5)
    sic = np.full(g.shape, 0.95)                    # whole grid above hard-avoid
    gr = GridGraph.build(g, np.zeros(g.shape))
    r = plan(gr, _rf(g, sic=sic), _vessel(), (0, 0), (4, 4), "risk_aware", 1.0, 0.85)
    assert not r.feasible


# ------------------------------ pareto sweep ------------------------------- #
def _cfg():
    return {"cost": {"lambda_grid": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0], "risk_cap": 0.95},
            "recommended_rule": {"target_risk_reduction_pct": 25.0,
                                 "max_distance_overhead_pct": 25.0}}


def test_pareto_sweep_and_recommended_rule_deterministic():
    g = _grid(9, 9)
    risk = np.zeros(g.shape); risk[3:6, 4] = 0.5
    rf = _rf(g, risk=risk)
    gr = GridGraph.build(g, np.zeros(g.shape))
    args = (gr, rf, _vessel(), (0, 0), (8, 8), _cfg())
    rows, shortest, fastest, routes = pareto.sweep(*args)
    lam, note = pareto.recommended_lambda(rows, _cfg())
    # determinism
    rows2, *_ = pareto.sweep(*args)
    lam2, _ = pareto.recommended_lambda(rows2, _cfg())
    assert lam == lam2 and [r["risk_exposure"] for r in rows] == [r["risk_exposure"] for r in rows2]
    # recommended is no riskier than shortest, and at least one Pareto point exists
    assert routes[lam].risk_exposure <= shortest.risk_exposure + 1e-9
    assert any(r["pareto"] for r in rows if r["feasible"])
    assert isinstance(note, str) and note


# --------------------------- MC world evaluation --------------------------- #
def _bergs():
    # two leads, one berg each; sigma 0 at lead 0 (deterministic), spread at lead 3
    return [{"berg_id": "b1", "lead_days": 0, "fc_lat": -62.0, "fc_lon": -55.0, "sigma_km": 0.0},
            {"berg_id": "b1", "lead_days": 3, "fc_lat": -62.0, "fc_lon": -55.0, "sigma_km": 15.0}]


def test_evaluate_is_seeded_deterministic_and_probabilities_valid():
    routes = {"shortest": [{"lat": -62.0, "lon": -55.0, "eta_h": 72.0}],
              "recommended": [{"lat": -50.0, "lon": -10.0, "eta_h": 72.0}]}
    a = evaluate.evaluate_routes(_bergs(), routes, n_worlds=200, seed=59, radius_km=10.0)
    b = evaluate.evaluate_routes(_bergs(), routes, n_worlds=200, seed=59, radius_km=10.0)
    assert a == b                                   # fully seeded
    for nm, d in a["per_route"].items():
        assert 0.0 <= d["p_at_least_one"] <= 1.0
        assert 0.0 <= d["route_confidence"] <= 1.0
    # the route sitting on the berg encounters far more often than the far-away one
    assert a["per_route"]["shortest"]["p_at_least_one"] > a["per_route"]["recommended"]["p_at_least_one"]
    assert "p_reduction_vs_shortest" in a["per_route"]["recommended"]


# ----------------------------- explanation --------------------------------- #
def test_explanation_is_data_generated_no_detour_case():
    g = _grid(9, 9)
    rf = _rf(g)
    gr = GridGraph.build(g, np.zeros(g.shape))
    shortest = plan(gr, rf, _vessel(), (0, 0), (8, 8), "shortest", 0.0, 1.0)
    # recommended == shortest here (no risk anywhere) -> honest zero-benefit text
    msg = explain.route_explanation(rf, shortest, shortest, 0.0, 0.0)
    assert "essentially the shortest" in msg


def test_explanation_names_dominant_hazard_on_detour():
    g = _grid(9, 9)
    stacks = {L: np.zeros((3, *g.shape)) for L in LEADS}
    risk = np.zeros(g.shape)
    for L in LEADS:
        stacks[L][0, 3:6, 4] = 0.8                  # iceberg layer drives a hot column
    risk[3:6, 4] = 0.8 * WEIGHTS["iceberg_encounter"]
    rf = RiskField(g, LEADS, {L: risk.copy() for L in LEADS}, {L: np.zeros(g.shape) for L in LEADS},
                   {L: np.ones(g.shape) for L in LEADS}, stacks, NAMES, dict(WEIGHTS),
                   np.zeros(g.shape), np.zeros(g.shape, np.int8), datetime(2020, 7, 1), 0.80)
    ves = _vessel()
    gr = GridGraph.build(g, np.zeros(g.shape))
    shortest = plan(gr, rf, ves, (0, 0), (8, 8), "shortest", 0.0, 1.0)
    risky = plan(gr, rf, ves, (0, 0), (8, 8), "risk_aware", 8.0, 1.0)
    msg = explain.route_explanation(rf, risky, shortest, 50.0, 5.0)
    assert "iceberg_encounter" in msg


# ------------------------------- contract ---------------------------------- #
def test_route_recommendation_contract_validates():
    wp = [Waypoint(lat=-61.0, lon=-50.0, cumulative_distance_km=0.0, cumulative_risk=0.0, eta_h=0.0),
          Waypoint(lat=-63.0, lon=-64.0, cumulative_distance_km=800.0, cumulative_risk=3.2, eta_h=39.0)]
    rr = RouteRecommendation(
        scenario_id="t", origin_time=datetime(2020, 7, 1), start=wp[0], goal=wp[-1],
        recommended=wp, baseline_shortest=wp, recommended_distance_km=911.0,
        baseline_distance_km=831.0, recommended_total_risk=3.2, baseline_total_risk=19.4,
        risk_reduction_pct=83.5, distance_overhead_pct=9.7, explanation="x",
        provenance={"lambda": 0.0})
    assert rr.scenario_id == "t" and len(rr.recommended) == 2
    assert RouteRecommendation.model_validate_json(rr.model_dump_json()).risk_reduction_pct == 83.5
