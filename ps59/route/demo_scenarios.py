"""M5 driver: `python -m ps59.route.demo_scenarios` (Makefile: `make route`).

Loads the M4 lead-indexed risk maps + State, builds the risk field, graph and
vessel speed model, and for each a-priori scenario (config/route_scenarios.yaml)
runs the shortest / fastest / risk-aware planners, sweeps lambda -> Pareto front,
picks the recommended lambda by the stated rule, evaluates shortest vs
recommended on shared Monte-Carlo iceberg worlds, checks +/-20% weight
sensitivity, and writes GeoJSON (EPSG:4326 + EPSG:3031) + a RouteRecommendation
per scenario. Nothing in the report is hand-entered. Requires `make risk` first
(reads artifacts/risk/risk_maps.npz and forecast_bergs.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ps59.contracts.route import RouteRecommendation, Waypoint
from ps59.contracts.state import GridSpec
from ps59.risk.layers import static_hazard as _static_hazard
from ps59.route import evaluate, explain, pareto
from ps59.route.graph import GridGraph
from ps59.route.planner import Route, plan
from ps59.route.risk_field import RiskField
from ps59.route.speed import VesselSpeed

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "route"
RISK_ART = REPO / "artifacts" / "risk"
STATE_DIR = REPO / "artifacts" / "state"
REPORTS = REPO / "reports"


def _yaml(path: str) -> dict:
    import yaml
    return yaml.safe_load(open(REPO / path, encoding="utf-8"))


def _load_state_arrays(leads):
    """Return (land_mask, bathymetry, {lead: sic}) from the cached State, matching
    the M4 lead->State-day mapping (clamp past the window)."""
    import xarray as xr
    files = sorted(STATE_DIR.glob("state_*.nc"))
    if not files:
        raise FileNotFoundError("no cached State — run `make build-state` then `make risk`")
    ds = xr.open_dataset(files[0])
    n_state = len(pd.to_datetime(ds["time"].values))
    land = ds["land_mask"].values
    bathy = ds["bathymetry"].values
    sic_by_lead = {}
    for Ld in leads:
        idx = min(int(Ld), n_state - 1)
        sic = ds["sic"].values[idx].astype(float)
        valid = ds["valid_sic"].values[idx].astype(bool)
        sic_by_lead[int(Ld)] = np.where(valid, sic, np.nan)
    import pandas as _pd
    t0 = _pd.Timestamp(_pd.to_datetime(ds["time"].values[0])).to_pydatetime()
    return land, bathy, sic_by_lead, t0


def load_risk_field(risk_cfg: dict, route_cfg: dict) -> RiskField:
    npz = np.load(RISK_ART / "risk_maps.npz", allow_pickle=True)
    leads = [int(x) for x in npz["leads"]]
    layer_names = [str(x) for x in npz["layer_names"]]
    risk_by_lead = {L: npz[f"total_{L}"].astype(float) for L in leads}
    conf_by_lead = {L: npz[f"confidence_{L}"].astype(float) for L in leads}
    layer_stacks = {L: npz[f"layers_{L}"].astype(float) for L in leads}
    land, bathy, sic_by_lead, t0 = _load_state_arrays(leads)
    st = risk_cfg["layers"]["static"]
    sh = _static_hazard(land, bathy, st["shallow_water_m"], st["deep_water_m"])
    weights = {k: float(v["weight"]) for k, v in risk_cfg["layers"].items()}
    return RiskField(grid=GridSpec(), leads=leads, risk_by_lead=risk_by_lead,
                     sic_by_lead=sic_by_lead, conf_by_lead=conf_by_lead,
                     layer_stacks=layer_stacks, layer_names=layer_names,
                     weights=weights, static_hazard=sh, land_mask=land, t0=t0,
                     nan_risk=float(route_cfg["cost"]["nan_risk"]))


def _window(rf: RiskField, start_ll, goal_ll, route_cfg):
    m = route_cfg["search"]
    lat_m = float(m["lat_margin_deg"]); lon_m = float(m["lon_margin_deg"])
    lat_lo = min(start_ll[0], goal_ll[0]) - lat_m
    lat_hi = max(start_ll[0], goal_ll[0]) + lat_m
    lon_lo = min(start_ll[1], goal_ll[1]) - lon_m
    lon_hi = max(start_ll[1], goal_ll[1]) + lon_m
    return (lat_lo, lat_hi, lon_lo, lon_hi)


def _waypoints(route: Route):
    """Route -> contract Waypoints (cumulative_risk = risk-exposure so far)."""
    return [Waypoint(lat=round(w["lat"], 5), lon=round(w["lon"], 5),
                     cumulative_distance_km=round(w["cumulative_distance_km"], 3),
                     cumulative_risk=round(w["cumulative_risk"], 5),
                     eta_h=round(w["eta_h"], 3)) for w in route.waypoints]


def _feature(route: Route, props: dict, transform=None) -> dict:
    coords = []
    for w in route.waypoints:
        lon, lat = w["lon"], w["lat"]
        if transform is not None:
            x, y = transform(lon, lat)
            coords.append([x, y])
        else:
            coords.append([lon, lat])
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": coords}}


def _write_geojson(path: Path, features, crs_name: str | None):
    fc = {"type": "FeatureCollection", "features": features}
    if crs_name:  # non-standard but explicit: label the projected CRS
        fc["crs"] = {"type": "name", "properties": {"name": crs_name}}
    with open(path, "w") as f:
        json.dump(fc, f)


def _endpoint_waypoint(rf: RiskField, cell, eta_h: float) -> Waypoint:
    lat, lon = rf.latlon_of(*cell)
    r, _ = rf.risk_at(cell[0], cell[1], eta_h)
    return Waypoint(lat=round(lat, 5), lon=round(lon, 5), cumulative_distance_km=0.0,
                    cumulative_risk=round(r, 5), eta_h=round(eta_h, 3))


def _sensitivity(rf: RiskField, vessel, graph, start, goal, lam, route_cfg, base: Route):
    """Re-plan the recommended route under +/-20% perturbations of each layer
    weight; report how much the route's distance and risk exposure move."""
    risk_cap = float(route_cfg["cost"]["risk_cap"])
    out = []
    for name in rf.layer_names:
        for f in (0.8, 1.2):
            rf2 = rf.recombine({name: rf.weights[name] * f})
            r = plan(graph, rf2, vessel, start, goal, "risk_aware", lam, risk_cap)
            d_chg = (100.0 * (r.distance_km - base.distance_km) / base.distance_km
                     if base.feasible and base.distance_km > 0 else float("nan"))
            rk_chg = (100.0 * (r.risk_exposure - base.risk_exposure) / base.risk_exposure
                      if base.feasible and base.risk_exposure > 1e-9 else float("nan"))
            out.append({"weight": name, "factor": f, "feasible": r.feasible,
                        "distance_km": round(r.distance_km, 1),
                        "risk_exposure": round(r.risk_exposure, 4),
                        "distance_change_pct": round(d_chg, 2),
                        "risk_change_pct": round(rk_chg, 2)})
    return out


def _run_scenario(rf: RiskField, vessel: VesselSpeed, route_cfg: dict,
                  sc: dict, forecast_bergs: list) -> dict:
    start_ll = (float(sc["start"]["lat"]), float(sc["start"]["lon"]))
    goal_ll = (float(sc["goal"]["lat"]), float(sc["goal"]["lon"]))
    s_cell = rf.cell_of(*start_ll)
    g_cell = rf.cell_of(*goal_ll)
    graph = GridGraph.build(rf.grid, rf.static_hazard, _window(rf, start_ll, goal_ll, route_cfg))

    s2 = graph.nearest_navigable(*s_cell)
    g2 = graph.nearest_navigable(*g_cell)
    rec = {"id": sc["id"], "description": " ".join(sc.get("description", "").split()),
           "vessel_class": vessel.vessel_class,
           "start_latlon": start_ll, "goal_latlon": goal_ll,
           "start_snapped": s2 != s_cell, "goal_snapped": g2 != g_cell}
    if s2 is None or g2 is None:
        rec["feasible"] = False
        rec["failure"] = "start or goal not within reach of navigable water (all land/ice-shelf)"
        return rec

    rows, shortest, fastest, routes = pareto.sweep(graph, rf, vessel, s2, g2, route_cfg)
    rec_lam, rule_note = pareto.recommended_lambda(rows, route_cfg)
    recommended = routes[rec_lam]
    rec["pareto_rows"] = rows
    rec["recommended_lambda"] = rec_lam
    rec["recommended_rule"] = rule_note
    rec["shortest_feasible"] = shortest.feasible
    rec["recommended_feasible"] = recommended.feasible
    rec["fastest_feasible"] = fastest.feasible

    base_r = shortest.risk_exposure
    red = 100.0 * (base_r - recommended.risk_exposure) / base_r if base_r > 1e-9 else 0.0
    oh = (100.0 * (recommended.distance_km - shortest.distance_km) / shortest.distance_km
          if shortest.distance_km > 0 else 0.0)
    rec["risk_reduction_pct"] = round(red, 2)
    rec["distance_overhead_pct"] = round(oh, 2)
    # The COST of the benefit, in absolute terms, reported next to every benefit
    # number: benefit without cost is not decision support.
    rec["added_time_h"] = round(recommended.time_h - shortest.time_h, 2)
    rec["added_distance_km"] = round(recommended.distance_km - shortest.distance_km, 1)

    def _per100(rt):
        # risk-hours normalised by path length -> risk-exposure per 100 km. Still
        # dwell-time-weighted (see report caveat), but removes gross route length.
        return round(100.0 * rt.risk_exposure / rt.distance_km, 4) if rt.distance_km > 0 else 0.0

    rec["shortest"] = {"distance_km": round(shortest.distance_km, 1),
                       "time_h": round(shortest.time_h, 1),
                       "risk_exposure": round(shortest.risk_exposure, 4),
                       "risk_exposure_per_100km": _per100(shortest),
                       "mean_risk": round(shortest.mean_risk, 3),
                       "max_risk": round(shortest.max_risk, 3), "n_wp": len(shortest.cells)}
    rec["recommended"] = {"distance_km": round(recommended.distance_km, 1),
                          "time_h": round(recommended.time_h, 1),
                          "risk_exposure": round(recommended.risk_exposure, 4),
                          "risk_exposure_per_100km": _per100(recommended),
                          "mean_risk": round(recommended.mean_risk, 3),
                          "max_risk": round(recommended.max_risk, 3),
                          "n_wp": len(recommended.cells),
                          "extrapolated": recommended.extrapolated}
    rec["fastest"] = {"distance_km": round(fastest.distance_km, 1),
                      "time_h": round(fastest.time_h, 1)} if fastest.feasible else None

    # Decision-support CONTRAST: for a non-default (e.g. icebreaker) hull, would the
    # baseline PC5 manage this same leg at all? Computed from data, not hand-entered —
    # a PC5 that is walled out where an ice-class hull is feasible is itself an output.
    default_v = VesselSpeed.from_cfg(route_cfg)
    if vessel.vessel_class != default_v.vessel_class:
        pc5_r = plan(graph, rf, default_v, s2, g2, "fastest", 0.0,
                     float(route_cfg["cost"]["risk_cap"]))
        rec["pc5_contrast"] = {
            "pc5_class": default_v.vessel_class, "pc5_feasible": bool(pc5_r.feasible),
            "pc5_note": pc5_r.note,
            "pc5_distance_km": round(pc5_r.distance_km, 1) if pc5_r.feasible else None}

    # Monte-Carlo sampled-world encounter evaluation (shared worlds).
    ev_routes = {}
    if shortest.feasible:
        ev_routes["shortest"] = shortest.waypoints
    if recommended.feasible:
        ev_routes["recommended"] = recommended.waypoints
    ev = route_cfg["evaluation"]
    rec["mc_eval"] = (evaluate.evaluate_routes(forecast_bergs, ev_routes,
                                               int(ev["n_worlds"]), int(ev["seed"]),
                                               float(ev["safety_radius_km"]))
                      if ev_routes else None)

    rec["explanation"] = explain.route_explanation(rf, recommended, shortest, red, oh)
    rec["sensitivity"] = (_sensitivity(rf, vessel, graph, s2, g2, rec_lam, route_cfg, recommended)
                          if recommended.feasible else [])
    rec["feasible"] = shortest.feasible and recommended.feasible
    if not rec["feasible"]:
        bad = shortest if not shortest.feasible else recommended
        rec["failure"] = (f"no feasible route for vessel '{vessel.vessel_class}' "
                          f"({bad.note}) — SIC past the hard-avoid wall blocks the corridor")
    # Waypoint lists carried to the RouteRecommendation contract, then popped
    # in _to_contract so they never bloat run.json.
    rec["_shortest_wps"] = _waypoints(shortest) if shortest.feasible else []
    rec["_recommended_wps"] = _waypoints(recommended) if recommended.feasible else []

    _write_scenario_outputs(rf, sc["id"], shortest, recommended, fastest, rows, rec)
    return rec


def _write_scenario_outputs(rf, sid, shortest, recommended, fastest, rows, rec):
    from pyproj import Transformer
    T = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    variants = [("shortest", shortest), ("recommended", recommended)]
    if fastest.feasible:
        variants.append(("fastest", fastest))
    feats4326, feats3031 = [], []
    for nm, rt in variants:
        if not rt.feasible:
            continue
        props = {"scenario_id": sid, "route_type": nm, "lambda": rt.lam,
                 "distance_km": round(rt.distance_km, 1), "time_h": round(rt.time_h, 1),
                 "risk_exposure": round(rt.risk_exposure, 4)}
        feats4326.append(_feature(rt, props))
        feats3031.append(_feature(rt, dict(props), transform=T.transform))
    _write_geojson(ART / f"route_{sid}_4326.geojson", feats4326, None)
    _write_geojson(ART / f"route_{sid}_3031.geojson", feats3031, "EPSG:3031")
    pd.DataFrame(rows).to_csv(ART / f"pareto_{sid}.csv", index=False)


def _failure_modes(route_cfg: dict) -> list:
    """Exercise the four required failure modes on a small synthetic grid and
    record how the planner handles each (also covered by unit tests)."""
    g = GridSpec(n_lat=7, n_lon=7, lat_min=-70.0, lat_max=-68.5,
                 lon_min=0.0, lon_max=1.5, step=0.25)
    vessel = VesselSpeed.from_cfg(route_cfg)
    ny, nx = g.shape
    ocean_risk = {L: np.zeros((ny, nx)) for L in [0, 1, 2, 3, 5, 7]}
    sic0 = np.zeros((ny, nx))
    stacks = {L: np.zeros((3, ny, nx)) for L in ocean_risk}

    def _rf(static_h, risk=None, sic=None):
        risk = ocean_risk if risk is None else risk
        return RiskField(g, [0, 1, 2, 3, 5, 7], risk, {L: (sic0 if sic is None else sic)
                         for L in ocean_risk}, {L: np.ones((ny, nx)) for L in ocean_risk},
                         stacks, ["iceberg_encounter", "sea_ice", "static"],
                         {"iceberg_encounter": 0.6, "sea_ice": 0.25, "static": 0.15},
                         static_h, np.zeros((ny, nx), np.int8), __import__("datetime").datetime(2020, 7, 1),
                         float(route_cfg["cost"]["nan_risk"]))

    out = []
    # (1) start on land
    sh = np.zeros((ny, nx)); sh[0, 0] = 1.0
    gr = GridGraph.build(g, sh)
    r = plan(gr, _rf(sh), vessel, (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    out.append({"mode": "start_on_land", "feasible": r.feasible, "note": r.note})
    # (2) destination in hazard (goal is land)
    sh2 = np.zeros((ny, nx)); sh2[6, 6] = 1.0
    gr2 = GridGraph.build(g, sh2)
    r = plan(gr2, _rf(sh2), vessel, (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    out.append({"mode": "destination_in_hazard", "feasible": r.feasible, "note": r.note})
    # (3) no feasible route (a 2-row wall of land: thick enough that even the
    #     16-connected graph's knight moves (max |dj|=2) cannot jump it)
    sh3 = np.zeros((ny, nx)); sh3[3:5, :] = 1.0
    gr3 = GridGraph.build(g, sh3)
    r = plan(gr3, _rf(sh3), vessel, (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    out.append({"mode": "no_feasible_route", "feasible": r.feasible, "note": r.note})
    # (4) NaN cells treated as elevated risk, not safe (NaN risk -> nan_risk, traversable)
    nan_risk = {L: np.full((ny, nx), np.nan) for L in ocean_risk}
    r = plan(GridGraph.build(g, np.zeros((ny, nx))), _rf(np.zeros((ny, nx)), risk=nan_risk),
             vessel, (0, 0), (6, 6), "risk_aware", 1.0, 0.85)
    nan_seen = r.feasible and any(abs(w["risk"] - float(route_cfg["cost"]["nan_risk"])) < 1e-6
                                  for w in r.waypoints)
    out.append({"mode": "nan_cells_elevated_not_safe", "feasible": r.feasible,
                "nan_risk_applied": bool(nan_seen), "note": r.note})
    return out


def main():
    ART.mkdir(parents=True, exist_ok=True)
    risk_cfg = _yaml("config/risk.yaml")
    route_cfg = _yaml("config/route.yaml")
    scen_cfg = _yaml("config/route_scenarios.yaml")

    rf = load_risk_field(risk_cfg, route_cfg)
    default_vessel = VesselSpeed.from_cfg(route_cfg)
    fb = json.load(open(RISK_ART / "forecast_bergs.json"))
    forecast_bergs = fb["bergs"]
    print(f"[m5] risk field: leads {rf.leads}, {len(forecast_bergs)} berg-lead forecasts; "
          f"default vessel: {default_vessel.vessel_class}", flush=True)

    records, recs_contract = [], []
    for sc in scen_cfg["scenarios"]:
        vessel = VesselSpeed.from_class(route_cfg, sc.get("vessel_class"))
        print(f"[m5] scenario '{sc['id']}' (vessel: {vessel.vessel_class}) ...", flush=True)
        rec = _run_scenario(rf, vessel, route_cfg, sc, forecast_bergs)
        records.append(rec)
        recs_contract.append(_to_contract(rf, sc, rec))
        st = "infeasible" if not rec.get("feasible") else (
            f"reduce risk {rec['risk_reduction_pct']:+.0f}% for "
            f"{rec['distance_overhead_pct']:+.0f}% distance (lambda={rec['recommended_lambda']:g})")
        print(f"[m5]   -> {st}", flush=True)

    failures = _failure_modes(route_cfg)
    _write_run(risk_cfg, route_cfg, scen_cfg, rf, default_vessel, records, recs_contract, failures)
    print("[m5] regenerating reports/m5_route.md ...", flush=True)
    from ps59.route import report
    report.main()


def _to_contract(rf: RiskField, sc: dict, rec: dict) -> dict:
    """RouteRecommendation contract as a JSON-able dict (validated via pydantic)."""
    wps_rec = rec.pop("_recommended_wps", [])
    wps_sh = rec.pop("_shortest_wps", [])
    if not rec.get("feasible"):
        return {"scenario_id": sc["id"], "feasible": False,
                "note": rec.get("failure", "infeasible")}
    rr = RouteRecommendation(
        scenario_id=sc["id"], origin_time=rf.t0,
        start=_endpoint_waypoint(rf, rf.cell_of(*rec["start_latlon"]), 0.0),
        goal=_endpoint_waypoint(rf, rf.cell_of(*rec["goal_latlon"]),
                                rec["recommended"]["time_h"]),
        recommended=wps_rec,
        baseline_shortest=wps_sh,
        recommended_distance_km=rec["recommended"]["distance_km"],
        baseline_distance_km=rec["shortest"]["distance_km"],
        recommended_total_risk=rec["recommended"]["risk_exposure"],
        baseline_total_risk=rec["shortest"]["risk_exposure"],
        risk_reduction_pct=rec["risk_reduction_pct"],
        distance_overhead_pct=rec["distance_overhead_pct"],
        explanation=rec["explanation"],
        provenance={"origin_time": str(rf.t0.date()), "lambda": rec["recommended_lambda"],
                    "rule": rec["recommended_rule"]},
    )
    return json.loads(rr.model_dump_json())


def _write_run(risk_cfg, route_cfg, scen_cfg, rf, vessel, records, recs_contract, failures):
    run = {
        "origin_time": str(rf.t0.date()),
        "vessel": route_cfg["vessel"],
        "vessel_classes": route_cfg.get("vessel_classes", {}),
        "cost": route_cfg["cost"],
        "recommended_rule": route_cfg["recommended_rule"],
        "evaluation": route_cfg["evaluation"], "search": route_cfg["search"],
        "leads_days": rf.leads, "weights": rf.weights,
        "scenarios": records, "failure_modes": failures,
    }
    with open(ART / "run.json", "w") as f:
        json.dump(run, f, indent=2, default=str)
    with open(ART / "route_recs.json", "w") as f:
        json.dump(recs_contract, f, indent=2, default=str)
    with open(ART / "eval_worlds.json", "w") as f:
        json.dump({r["id"]: r.get("mc_eval") for r in records}, f, indent=2, default=str)
    print(f"[m5] wrote {ART}/run.json, route_recs.json, eval_worlds.json, "
          f"route_*_(4326|3031).geojson, pareto_*.csv", flush=True)


if __name__ == "__main__":
    main()
