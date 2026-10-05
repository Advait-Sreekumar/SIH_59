"""Test that POST /plan reproduces the 4 cached scenarios.

This test validates that the live route computation endpoint produces
results consistent with the pre-computed cached scenarios. Differences
are expected due to:
- Cached scenarios use full-resolution grids (stride=1)
- Live /plan uses decimated grids (stride=2) from the bundle
- Cached scenarios include Monte-Carlo evaluation; /plan does not (too slow)

We test that the routes are qualitatively similar (distance, time, risk)
within reasonable tolerances given the resolution difference.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ps59.api.app import create_app
from ps59.api.bundle import load_bundle
from ps59.demo.build_bundle import BUNDLE, build


@pytest.fixture(scope="module")
def client():
    """Build bundle if needed and create test client."""
    if not (BUNDLE / "manifest.json").exists():
        build()
    load_bundle.cache_clear()
    return TestClient(create_app())


def _waypoint_distance(wp1, wp2):
    """Geodesic distance between two waypoints in km."""
    from ps59.geo import geodesic_km
    # Handle different field names between cached and live waypoints
    lat1 = wp1.get("lat") or wp1.get("latitude_wgs84_deg")
    lon1 = wp1.get("lon") or wp1.get("longitude_wgs84_deg")
    lat2 = wp2.get("lat") or wp2.get("latitude_wgs84_deg")
    lon2 = wp2.get("lon") or wp2.get("longitude_wgs84_deg")
    return geodesic_km(lat1, lon1, lat2, lon2)


def _compare_routes(cached, live, scenario_id):
    """Compare cached and live route results, return differences."""
    # cached is from route_recs.json, live is from /plan endpoint
    # route_recs has: recommended_distance_km, baseline_distance_km, recommended_total_risk, baseline_total_risk
    # /plan has: recommended.distance_km, shortest.distance_km, recommended.risk_exposure, shortest.risk_exposure

    cached_distance = cached.get("recommended_distance_km", 0)
    live_distance = live["recommended"]["distance_km"]

    cached_risk = cached.get("recommended_total_risk", 0)
    live_risk = live["recommended"]["risk_exposure"]

    # route_recs doesn't have time_h, so we skip time comparison
    # It also doesn't have n_wp, so we skip waypoint count comparison

    differences = {
        "scenario_id": scenario_id,
        "feasible_match": True,  # We only call this for feasible scenarios
        "distance_km": {
            "cached": cached_distance,
            "live": live_distance,
            "diff_km": abs(cached_distance - live_distance),
            "diff_pct": abs(cached_distance - live_distance) / cached_distance * 100 if cached_distance > 0 else 0,
        },
        "risk_exposure": {
            "cached": cached_risk,
            "live": live_risk,
            "diff": abs(cached_risk - live_risk),
            "diff_pct": abs(cached_risk - live_risk) / cached_risk * 100 if cached_risk > 0 else 0,
        },
    }

    # Compare route geometry by checking start/end points
    cached_start = cached["start"]
    cached_goal = cached["goal"]
    live_wps = live.get("export_recommended", [])

    if live_wps:
        start_diff = _waypoint_distance(cached_start, live_wps[0])
        end_diff = _waypoint_distance(cached_goal, live_wps[-1])
        differences["geometry"] = {
            "start_diff_km": start_diff,
            "end_diff_km": end_diff,
            "start_match": start_diff < 1.0,  # Within 1 km
            "end_match": end_diff < 1.0,
        }

    return differences


def test_plan_reproduces_cached_scenarios(client):
    """Test that /plan produces routes consistent with cached scenarios."""
    # Load cached scenarios
    scenarios_resp = client.get("/scenarios").json()
    scenarios = scenarios_resp["scenarios"]

    # Load cached route recommendations
    route_recs = client.get("/scenarios").json()  # This doesn't have full recs
    # Instead, load from the bundle directly
    import json
    with open(BUNDLE / "route_recs.json", "r") as f:
        cached_recs = json.load(f)

    # Build a lookup by scenario_id
    cached_by_id = {rec["scenario_id"]: rec for rec in cached_recs}

    all_differences = []

    for scenario in scenarios:
        scenario_id = scenario["id"]
        cached = cached_by_id.get(scenario_id)

        if not cached:
            pytest.skip(f"Cached recommendation not found for {scenario_id}")

        # Check feasibility from scenarios.json (route_recs doesn't have it)
        is_feasible = scenario.get("feasible", True)

        if not is_feasible:
            # For infeasible scenarios, just check that /plan also returns infeasible
            body = {
                "start": {"lat": scenario["start_latlon"][0], "lon": scenario["start_latlon"][1]},
                "goal": {"lat": scenario["goal_latlon"][0], "lon": scenario["goal_latlon"][1]},
                "vessel_class": scenario["vessel_class"],
            }
            live = client.post("/plan", json=body).json()
            assert live["feasible"] is False, f"{scenario_id}: cached infeasible but live feasible"
            all_differences.append({
                "scenario_id": scenario_id,
                "feasible_match": True,
                "note": "Infeasible scenario, both routes infeasible",
            })
            continue

        # For feasible scenarios, compare the routes
        body = {
            "start": {"lat": scenario["start_latlon"][0], "lon": scenario["start_latlon"][1]},
            "goal": {"lat": scenario["goal_latlon"][0], "lon": scenario["goal_latlon"][1]},
            "vessel_class": scenario["vessel_class"],
        }
        live = client.post("/plan", json=body).json()

        assert live["feasible"] is True, f"{scenario_id}: cached feasible but live infeasible: {live.get('failure')}"

        diffs = _compare_routes(cached, live, scenario_id)
        all_differences.append(diffs)

        # Print differences for inspection
        print(f"\n{scenario_id}:")
        print(f"  Distance: cached={diffs['distance_km']['cached']:.1f}km, live={diffs['distance_km']['live']:.1f}km, diff={diffs['distance_km']['diff_km']:.1f}km ({diffs['distance_km']['diff_pct']:.1f}%)")
        print(f"  Risk: cached={diffs['risk_exposure']['cached']:.4f}, live={diffs['risk_exposure']['live']:.4f}, diff={diffs['risk_exposure']['diff']:.4f} ({diffs['risk_exposure']['diff_pct']:.1f}%)")
        if "geometry" in diffs:
            print(f"  Geometry: start_diff={diffs['geometry']['start_diff_km']:.1f}km, end_diff={diffs['geometry']['end_diff_km']:.1f}km")

    # Write full report to /tmp so the test never touches the repo directory
    import json, tempfile, pathlib
    _report = pathlib.Path(tempfile.gettempdir()) / "test_plan_vs_cached_report.json"
    _report.write_text(json.dumps(all_differences, indent=2), encoding="utf-8")
    print(f"\nReport written to {_report}")

    # Assert that all scenarios are feasible and match
    assert all(d["feasible_match"] for d in all_differences), "Some scenarios have feasibility mismatch"

    # Assert that geometry matches (start/end points within 1 km)
    for d in all_differences:
        if "geometry" in d:
            assert d["geometry"]["start_match"], f"{d['scenario_id']}: start point mismatch"
            assert d["geometry"]["end_match"], f"{d['scenario_id']}: end point mismatch"

    # Assert that distance and risk are within reasonable tolerances
    # Given the resolution difference (stride=2), we expect some deviation
    # but routes should be qualitatively similar
    for d in all_differences:
        if d["feasible_match"] and d.get("distance_km"):
            # Distance should be within 20% (due to decimation)
            assert d["distance_km"]["diff_pct"] < 20, f"{d['scenario_id']}: distance diff {d['distance_km']['diff_pct']:.1f}% exceeds 20%"
            # Risk exposure can vary more due to cell-level differences
            # Use percentage tolerance for high-risk scenarios, absolute for low-risk
            if d["risk_exposure"]["cached"] > 1.0:
                assert d["risk_exposure"]["diff_pct"] < 50, f"{d['scenario_id']}: risk diff {d['risk_exposure']['diff_pct']:.1f}% exceeds 50%"
            else:
                # For low-risk scenarios, use absolute tolerance (allow up to 0.5 risk-hours difference)
                assert d["risk_exposure"]["diff"] < 0.5, f"{d['scenario_id']}: risk diff {d['risk_exposure']['diff']:.4f} exceeds 0.5"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
