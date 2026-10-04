"""Dropdown-location feasibility validation (regression tests for the
"all dropdown points infeasible" bug, which was real July sea-ice physics for
the PC5 class, not a frontend bug).

Asserts, against the REAL modelled grid and planner:
1. every curated location carries computed access flags (in_grid / on_land /
   water_access) and NO location is outside the grid or flagged uncertain —
   the cleanup removed every entry that was north of 60°S, uncertain, or not
   coordinate-justified;
2. every in-grid location snaps to navigable water in the main ocean
   component — the dropdown never offers an unplannable in-grid point;
3. the reported regression pair (Drake Passage South -> McMurdo) is honestly
   ice-blocked for PC5 WITH an actionable icebreaker alternative, and the same
   pair routes for the icebreaker;
4. a per-location icebreaker feasibility listing from the Drake Passage hub,
   with every icebreaker-valid location participating in voyages with >= 2
   other valid anchor locations (counted in EITHER direction: at t0 some
   stations are ice/risk-locked for DEPARTURES but still reachable — e.g.
   Troll in July can only be arrived at), and PC5-feasibility implying
   icebreaker-feasibility on spot checks.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ps59.api import live_route
from ps59.api.app import create_app
from ps59.api.bundle import load_bundle
from ps59.api.locations import load_locations
from ps59.demo.build_bundle import BUNDLE, build
from ps59.route.graph import GridGraph
from ps59.route.planner import plan
from ps59.route.speed import VesselSpeed

PC5 = "PC5 ice-strengthened research/supply vessel (ASSUMPTION)"
IB = "Polar-icebreaker class ~PC3 (ASSUMPTION)"
OUT_OF_GRID: set[str] = set()   # cleanup removed every out-of-grid entry
ANCHORS = ("drake_passage_south", "palmer", "sanmartin")
MONO_SPOT_CHECKS = ("palmer", "rothera", "mcmurdo", "mawson", "syowa")


@pytest.fixture(scope="module")
def client():
    if not (BUNDLE / "manifest.json").exists():
        build()
    load_bundle.cache_clear()
    return TestClient(create_app())


@pytest.fixture(scope="module")
def env():
    b = load_bundle()
    rf = live_route.build_risk_field(b)
    grid = live_route.build_grid(b)
    graph = GridGraph.build(grid, rf.static_hazard, None)
    classes = b.scenarios_doc["vessel_classes"]
    vessels = {key: VesselSpeed.from_class(
        {"vessel": b.scenarios_doc["vessel"], "vessel_classes": classes}, key)
        for key in classes}
    return b, rf, grid, graph, vessels, float(b.scenarios_doc["cost"]["risk_cap"])


@pytest.fixture(scope="module")
def matrix(env):
    """Computed once per module: icebreaker feasibility listing. For each
    water-access in-grid location: Drake-hub -> L validity, and for Drake-valid
    locations >= 2 valid anchor partners, counting a partner when a route
    exists in EITHER direction (at t0 some stations are ice/risk-locked for
    departures but still reachable — e.g. Troll in July)."""
    b, rf, grid, graph, vessels, risk_cap = env
    ib = vessels["icebreaker"]
    by_id = {loc.id: loc for loc in load_locations()}
    cells = {a: graph.nearest_navigable(*rf.cell_of(by_id[a].lat, by_id[a].lon))
             for a in ANCHORS}

    def linked(a_cell, b_cell):
        return plan(graph, rf, ib, a_cell, b_cell, "shortest", 0.0, risk_cap).feasible

    rows = {}
    for loc in load_locations():
        if not live_route.location_access(b).get(loc.id, {}).get("water_access"):
            continue
        goal = cells.get(loc.id) or graph.nearest_navigable(*rf.cell_of(loc.lat, loc.lon))
        row = {"ib_from_drake": linked(cells["drake_passage_south"], goal)}
        partners = ["drake_passage_south"] if row["ib_from_drake"] else []
        if row["ib_from_drake"]:
            for a in ANCHORS[1:]:
                if a == loc.id:
                    continue
                if linked(goal, cells[a]) or linked(cells[a], goal):
                    partners.append(a)
                if len(partners) == 2:
                    break
        row["partners"] = partners
        rows[loc.id] = row
    print("\nlocation                  icebreaker Drake->L   valid-partners")
    for loc_id in sorted(rows):
        print(f"{loc_id:26s}{rows[loc_id]['ib_from_drake']!s:10s}  {rows[loc_id]['partners']}")
    return rows


def test_locations_carry_access_flags_and_known_out_of_grid(client):
    locs = client.get("/locations?limit=500").json()["locations"]
    assert len(locs) == len(load_locations())
    flagged_out = {loc["id"] for loc in locs if loc.get("in_grid") is False}
    assert flagged_out == OUT_OF_GRID
    for loc in locs:
        if loc["id"] in OUT_OF_GRID:
            continue
        assert loc.get("in_grid") is True, loc["id"]
        assert loc.get("water_access") is True, loc["id"]


def test_in_grid_locations_have_modelled_water(client):
    """Rule: the dropdown must not offer an in-grid point that can never reach
    navigable water (land-locked or disconnected-pocket artifacts)."""
    access = live_route.location_access(load_bundle())
    in_grid = {k: v for k, v in access.items() if v.get("in_grid")}
    assert in_grid, "no in-grid locations found"
    for loc_id, flags in in_grid.items():
        assert flags["water_access"], f"{loc_id}: in grid but no reachable modelled water"


def test_mcmurdo_pc5_blocked_with_icebreaker_alternative(client):
    """The reported regression: PC5 -> McMurdo is genuinely July-ice blocked and
    the error must say so with real sampled evidence + the icebreaker class."""
    r = client.post("/plan", json={"start": {"lat": -62.0, "lon": -60.0},
                                   "goal": {"lat": -77.85, "lon": 166.67},
                                   "vessel_class": PC5})
    assert r.status_code == 200
    j = r.json()
    assert j["feasible"] is False
    err = j["error"]
    assert err["code"] == "unroutable"
    assert err["alternative_vessel_class"] == IB
    assert "refuses SIC" in err["message"]      # real sampled SIC evidence


def test_mcmurdo_icebreaker_routes(client):
    r = client.post("/plan", json={"start": {"lat": -62.0, "lon": -60.0},
                                   "goal": {"lat": -77.85, "lon": 166.67},
                                   "vessel_class": IB})
    assert r.status_code == 200
    j = r.json()
    assert j["feasible"] is True
    assert len(j["routes_geo"]["recommended"]["coordinates"]) > 2


def test_icebreaker_valid_locations_route_to_two_others(matrix):
    """Every icebreaker-valid location participates in voyages with >= 2 other
    valid anchor locations (either direction — a July ice-locked station you
    can only ARRIVE at, like Troll, still participates in real voyages)."""
    valid = [loc_id for loc_id, r in matrix.items() if r["ib_from_drake"]]
    assert len(valid) >= 10, f"too few icebreaker-valid locations: {valid}"
    assert matrix["palmer"]["ib_from_drake"], "Palmer must itself be valid"
    for loc_id in valid:
        assert len(matrix[loc_id]["partners"]) >= 2, \
            f"{loc_id}: only {len(matrix[loc_id]['partners'])} valid partners: {matrix[loc_id]['partners']}"


def test_pc5_feasible_implies_icebreaker_feasible_spot_checks(env, matrix):
    """PC5 refuses SIC >= 0.90, the icebreaker >= 0.99: a PC5-feasible pair must
    never be icebreaker-infeasible (same risk cap, weaker ice wall)."""
    b, rf, grid, graph, vessels, risk_cap = env
    pc5 = vessels["pc5"]
    by_id = {loc.id: loc for loc in load_locations()}
    drake = graph.nearest_navigable(*rf.cell_of(by_id["drake_passage_south"].lat,
                                                by_id["drake_passage_south"].lon))
    for loc_id in MONO_SPOT_CHECKS:
        goal = graph.nearest_navigable(*rf.cell_of(by_id[loc_id].lat, by_id[loc_id].lon))
        pc5_ok = plan(graph, rf, pc5, drake, goal, "shortest", 0.0, risk_cap).feasible
        if pc5_ok:
            assert matrix[loc_id]["ib_from_drake"], \
                f"{loc_id}: PC5 feasible but icebreaker blocked (monotonicity violated)"
