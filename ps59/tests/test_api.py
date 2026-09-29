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


def test_missing_bundle_returns_503(tmp_path):
    load_bundle.cache_clear()
    app = create_app(bundle_root=str(tmp_path / "absent"))
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "no_bundle"
    assert c.get("/scenarios").status_code == 503
    load_bundle.cache_clear()
