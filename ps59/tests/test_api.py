"""M6 API tests — every endpoint, its contract shape, and its error path, over a
freshly-built demo bundle. Offline (TestClient, no sockets); asserts the server
never needs `data/`.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ps59.api.app import create_app
from ps59.api.bundle import load_bundle
from ps59.demo.build_bundle import BUNDLE, build


@pytest.fixture(scope="module")
def client():
    if not (BUNDLE / "manifest.json").exists():
        build()
    load_bundle.cache_clear()
    return TestClient(create_app())


def _first_scenario(client):
    return client.get("/scenarios").json()["scenarios"][0]["id"]


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["leads_days"] and j["bundle_mb"] is not None


def test_provenance_has_seed_and_footer(client):
    j = client.get("/provenance").json()
    assert j["seed"] == 59
    assert "not certified navigation" in j["footer"]
    assert "grid" in j and j["grid"]["step"] == 0.25


def test_scenarios_list_and_config(client):
    j = client.get("/scenarios").json()
    assert len(j["scenarios"]) >= 3
    assert set(j["weights"]) == {"iceberg_encounter", "sea_ice", "static"}
    assert "vessel_classes" in j and "recommended_rule" in j
    # at least one infeasible scenario is surfaced honestly, not hidden
    assert any(s["feasible"] is False for s in j["scenarios"])


def test_scenario_detail_and_404(client):
    sid = _first_scenario(client)
    assert client.get(f"/scenarios/{sid}").json()["id"] == sid
    assert client.get("/scenarios/nope").status_code == 404


def test_state_layers(client):
    j = client.get("/state/layers").json()
    assert "risk" in j["display_layers"] and "bergs" in j["display_layers"]
    assert j["grid"]["n_lat"] > 0


def test_coastline_has_masks(client):
    j = client.get("/coastline").json()
    assert j["land_u8"] and j["shelf_u8"] and j["n_lat_ds"] > 0


def test_risk_all_leads_and_bad_lead(client):
    leads = client.get("/state/layers").json()["leads_days"]
    for L in leads:
        j = client.get(f"/risk/{L}").json()
        assert j["lead"] == L and j["total_u8"] and len(j["shape"]) == 2
    # lead 7 is the clamped-SIC lead
    assert client.get("/risk/7").json()["sic_clamped"] in (True, False)
    assert client.get("/risk/4").status_code == 404      # 4 is not in the lead set


def test_forecasts_and_lead_filter(client):
    j = client.get("/forecasts").json()
    assert j["n"] == len(j["bergs"]) and j["safety_radius_km"] > 0
    one = client.get("/forecasts?lead=1").json()
    assert all(b["lead_days"] == 1 for b in one["bergs"])


def test_routes_and_404(client):
    sid = _first_scenario(client)
    j = client.get(f"/routes/{sid}").json()
    assert j["scenario_id"] == sid and isinstance(j["routes"], dict)
    assert client.get("/routes/nope").status_code == 404


def test_recommended_waypoint_export(client):
    sid = _first_scenario(client)
    j = client.get(f"/routes/{sid}/waypoints").json()
    assert j["schema"] == "ps59-vessel-waypoint-export/1" and j["feasible"]
    first, last = j["waypoints"][0], j["waypoints"][-1]
    assert {"sequence", "latitude_wgs84_deg", "longitude_wgs84_deg", "planned_heading_true_deg", "planned_speed_kmh", "eta_utc", "local_risk", "local_confidence"} <= set(first)
    assert first["sequence"] == 1 and first["planned_heading_true_deg"] is not None
    assert last["planned_heading_true_deg"] is None and last["planned_speed_kmh"] is None
    assert client.get(f"/routes/{sid}/waypoints?variant=invalid").status_code == 404


def test_metrics_headline_is_time_independent(client):
    j = client.get("/scenarios").json()["scenarios"]
    feas = next(s["id"] for s in j if s["feasible"])
    m = client.get(f"/metrics/{feas}").json()
    assert m["feasible"] and "headline" in m and "secondary" in m
    h = m["headline"]
    # headline carries the time-independent safety metric AND its cost, side by side
    for k in ("p_encounter_shortest", "mean_risk_recommended", "added_time_h", "added_distance_km"):
        assert k in h
    assert "risk_hours_shortest" in m["secondary"]      # risk-hours demoted to secondary
    assert "confounds" in m["caveat"]


def test_metrics_infeasible_scenario(client):
    infeas = next((s["id"] for s in client.get("/scenarios").json()["scenarios"]
                   if s["feasible"] is False), None)
    if infeas:
        m = client.get(f"/metrics/{infeas}").json()
        assert m["feasible"] is False and m["failure"]


def test_explain_data_generated(client):
    sid = _first_scenario(client)
    j = client.get(f"/explain/{sid}").json()
    assert "explanation" in j and "footer" in j


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "PS59" in r.text


def test_ports_endpoint(client):
    j = client.get("/ports").json()
    assert len(j["ports"]) >= 5 and j["disclaimer"]
    assert all({"id", "name", "lat", "lon"} <= set(p) for p in j["ports"])


def test_plan_live_route_feasible(client):
    body = {"start": {"lat": -61.0, "lon": -50.0}, "goal": {"lat": -63.0, "lon": -64.0},
            "vessel_class": "PC5 ice-strengthened research/supply vessel (ASSUMPTION)"}
    j = client.post("/plan", json=body).json()
    assert j["feasible"] is True
    assert j["shortest"]["distance_km"] > 0 and j["recommended"]["distance_km"] > 0
    assert j["routes_geo"]["shortest"]["coordinates"] and j["routes_geo"]["recommended"]["coordinates"]
    assert len(j["export_recommended"]) == j["recommended"]["n_wp"]
    wp = j["export_recommended"][0]
    assert {"sequence", "latitude_wgs84_deg", "longitude_wgs84_deg", "eta_utc", "local_risk"} <= set(wp)
    assert j["metrics"]["feasible"] is True
    assert j["nearest_port_start"]["distance_km"] >= 0


_PC5 = "PC5 ice-strengthened research/supply vessel (ASSUMPTION)"


def test_plan_mask_hole_points_offer_no_unroutable_suggestion(client):
    # Coastline-raster holes (e.g. near -84,45) register as water but are
    # isolated: "Accept suggested point" must never offer one, and the error
    # must say plainly that no routable suggestion exists.
    cases = [((-81.0, 30.0), (-80.0, 40.0), "points_not_navigable"),
             ((-84.0, 45.0), (-66.0, -62.5), "start_not_navigable")]
    for (s_lat, s_lon), (g_lat, g_lon), code in cases:
        j = client.post("/plan", json={"start": {"lat": s_lat, "lon": s_lon},
                                       "goal": {"lat": g_lat, "lon": g_lon},
                                       "vessel_class": _PC5}).json()
        assert j["feasible"] is False
        assert j["error"]["code"] == code
        assert "no routable suggestion" in j["error"]["message"]
        assert "suggested_cell" not in j["error"] and "suggested_cells" not in j["error"]
        assert "start_suggested" not in j and "goal_suggested" not in j


def test_plan_any_returned_suggestion_is_routable(client):
    # Whatever the error path offers, accepting it must produce a feasible
    # plan (suggestions are validated by running the real planner on the
    # post-accept pair before they are returned).
    bodies = [((-81.0, 30.0), (-80.0, 40.0)),      # Dome A mask-hole pair
              ((-64.5, -62.5), (-66.0, -62.5)),    # land start, ice-locked pocket
              ((-77.5, 166.0), (-72.0, 170.0)),    # McMurdo-area ice
              ((-73.0, -75.0), (-70.0, -80.0))]    # interior "water" artifacts
    for (s_lat, s_lon), (g_lat, g_lon) in bodies:
        j = client.post("/plan", json={"start": {"lat": s_lat, "lon": s_lon},
                                       "goal": {"lat": g_lat, "lon": g_lon},
                                       "vessel_class": _PC5}).json()
        if j["feasible"]:
            continue
        err = j.get("error", {})
        offered = []
        if "suggested_cell" in err:
            offered = [err["suggested_cell"]] + err.get("suggested_cells", [])[1:]
        for sug in offered:
            assert sug["point"] in ("start", "goal")
            start = {"lat": sug["lat"], "lon": sug["lon"]} if sug["point"] == "start" \
                else {"lat": s_lat, "lon": s_lon}
            goal = {"lat": sug["lat"], "lon": sug["lon"]} if sug["point"] == "goal" \
                else {"lat": g_lat, "lon": g_lon}
            j2 = client.post("/plan", json={"start": start, "goal": goal,
                                            "vessel_class": _PC5}).json()
            assert j2["feasible"] is True, f"suggestion {sug} did not replan feasible"


def test_pair_routable_validator(client):
    # The suggestion validator itself: a known-feasible pair passes, a
    # mask-hole start can never pass.
    from ps59.api import live_route as lr
    bundle = load_bundle()
    rf = lr.build_risk_field(bundle)
    doc = {"vessel": bundle.scenarios_doc["vessel"],
           "vessel_classes": bundle.scenarios_doc["vessel_classes"]}
    vessel = lr.VesselSpeed.from_class(doc, "pc5")
    cfg = {"cost": bundle.scenarios_doc["cost"]}
    assert lr._pair_routable(rf, vessel, cfg, (-61.0, -50.0), (-63.0, -64.0)) is True
    assert lr._pair_routable(rf, vessel, cfg, (-84.0, 45.0), (-63.0, -64.0)) is False


def test_plan_rejects_out_of_grid_latitude(client):
    body = {"start": {"lat": 20.0, "lon": 77.0}, "goal": {"lat": -63.0, "lon": -64.0},
            "vessel_class": "PC5 ice-strengthened research/supply vessel (ASSUMPTION)"}
    assert client.post("/plan", json=body).status_code == 422


def test_plan_rejects_unknown_vessel_class(client):
    body = {"start": {"lat": -61.0, "lon": -50.0}, "goal": {"lat": -63.0, "lon": -64.0},
            "vessel_class": "not-a-real-vessel"}
    assert client.post("/plan", json=body).status_code == 422


def test_missing_bundle_returns_503(tmp_path):
    load_bundle.cache_clear()
    app = create_app(bundle_root=str(tmp_path / "absent"))
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "no_bundle"
    assert c.get("/scenarios").status_code == 503
    load_bundle.cache_clear()
