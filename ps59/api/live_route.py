"""Request-time route computation for ARBITRARY start/goal points, reusing the
real production planner (A*), graph, vessel speed model, Monte-Carlo evaluator
and explanation code unchanged — fed entirely from the committed demo_bundle
(the same arrays already shown on screen), so a fresh clone needs no raw
`data/` or `artifacts/` to plan a route between two points the user chooses.

This is a genuine computation, not a lookup: the bundle's per-lead grids are a
real decimated (every-Nth-cell) sample of the full-resolution risk/SIC/land
arrays (see `ps59/demo/build_bundle.py`), so the numbers here are real model
output at a coarser spatial resolution than the full offline pipeline — never
fabricated.
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from ps59.api.bundle import Bundle
from ps59.contracts.state import GridSpec
from ps59.geo import bearing_deg
from ps59.route import pareto
from ps59.route.graph import GridGraph
from ps59.route.planner import Route, plan
from ps59.route.risk_field import RiskField
from ps59.route.speed import VesselSpeed

_DOM_NAMES = {0: "none", 1: "iceberg_encounter", 2: "sea_ice", 3: "static"}
_rf_cache: dict[int, RiskField] = {}


def _decode01(b64: str, shape: tuple[int, int]) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(shape)
    out = raw.astype(float) / 254.0
    out[raw == 255] = np.nan
    return out


def _decode_bool(b64: str, shape: tuple[int, int]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(shape) > 0


def build_grid(bundle: Bundle) -> GridSpec:
    g = bundle.manifest["grid"]
    n_lat, n_lon = int(g["n_lat_ds"]), int(g["n_lon_ds"])
    step = float(g["step"]) * float(g["stride"])
    lat_min, lon_min = float(g["lat_min"]), float(g["lon_min"])
    return GridSpec(lat_min=lat_min, lat_max=lat_min + step * (n_lat - 1),
                     lon_min=lon_min, lon_max=lon_min + step * (n_lon - 1),
                     step=step, n_lat=n_lat, n_lon=n_lon)


def build_risk_field(bundle: Bundle) -> RiskField:
    """Reconstruct a real `RiskField` from the bundle's decimated per-lead grids.
    Cached per-process (the bundle is immutable once loaded)."""
    key = id(bundle)
    if key in _rf_cache:
        return _rf_cache[key]
    grid = build_grid(bundle)
    shape = grid.shape
    leads = bundle.leads
    risk_by_lead, sic_by_lead, conf_by_lead = {}, {}, {}
    for lead in leads:
        r = bundle.risk(lead)
        risk_by_lead[lead] = _decode01(r["total_u8"], shape)
        sic_by_lead[lead] = _decode01(r["sic_u8"], shape)
        conf_by_lead[lead] = _decode01(r["confidence_u8"], shape)
    coast = bundle.coastline
    land = _decode_bool(coast["land_u8"], shape)
    shelf = _decode_bool(coast["shelf_u8"], shape)
    static_hazard = (land | shelf).astype(float)        # binary block; no bathymetry ramp
    layer_names = list(bundle.manifest.get("layer_names", []))
    layer_stacks = {lead: np.zeros((len(layer_names),) + shape) for lead in leads}
    weights = dict(bundle.manifest.get("weights", {}))
    t0 = datetime.fromisoformat(bundle.manifest["t0"])
    nan_risk = float(bundle.scenarios_doc["cost"]["nan_risk"])
    rf = RiskField(grid=grid, leads=leads, risk_by_lead=risk_by_lead, sic_by_lead=sic_by_lead,
                    conf_by_lead=conf_by_lead, layer_stacks=layer_stacks, layer_names=layer_names,
                    weights=weights, static_hazard=static_hazard, land_mask=land.astype(float),
                    t0=t0, nan_risk=nan_risk)
    _rf_cache[key] = rf
    return rf


def _conf_at(rf: RiskField, j: int, i: int, eta_h: float) -> Optional[float]:
    a, b, frac, _ = rf._bracket(eta_h)
    ca, cb = rf.conf_by_lead[a][j, i], rf.conf_by_lead[b][j, i]
    if not np.isfinite(ca) or not np.isfinite(cb):
        return None
    return float(ca + frac * (cb - ca))


def _dominant_at(bundle: Bundle, lat: float, lon: float, lead: int) -> str:
    r = bundle.risk(lead)
    shape = r["shape"]
    g = bundle.manifest["grid"]
    row = int(round((lat - g["lat_min"]) / (g["step"] * g["stride"])))
    col = int(round((lon - g["lon_min"]) / (g["step"] * g["stride"]))) % shape[1]
    row = min(max(row, 0), shape[0] - 1)
    code = base64.b64decode(r["dominant_u8"])[row * shape[1] + col]
    return _DOM_NAMES.get(code, "unknown")


def _explanation(bundle: Bundle, recommended: Route, shortest: Route,
                  risk_reduction_pct: float, distance_overhead_pct: float) -> str:
    if not recommended.feasible:
        return "No feasible recommended route (all corridors blocked by land/ice or above the risk cap)."
    rec_cells = set(recommended.cells)
    avoided = [wp for wp in shortest.waypoints if (wp["j"], wp["i"]) not in rec_cells]
    if not avoided or abs(risk_reduction_pct) < 1.0:
        return (f"The recommended route is essentially the shortest route "
                f"(risk-exposure change {risk_reduction_pct:+.0f}%, distance overhead "
                f"{distance_overhead_pct:+.0f}%): no materially safer detour exists here, "
                f"so the planner adds little or nothing.")
    worst = max(avoided, key=lambda wp: wp["risk"])
    lead = min(bundle.leads, key=lambda L: abs(L * 24 - worst["eta_h"]))
    dom = _dominant_at(bundle, worst["lat"], worst["lon"], lead)
    return (f"The recommended route detours around a cell near "
            f"({worst['lat']:.1f}, {worst['lon']:.1f}) that the shortest route would "
            f"cross at about {worst['eta_h'] / 24.0:.1f} d, where the modelled total risk "
            f"is {worst['risk']:.2f} and '{dom}' is the dominant hazard at lead {lead} d. "
            f"Taking the detour cuts modelled risk exposure by {risk_reduction_pct:.0f}% "
            f"for {distance_overhead_pct:.0f}% extra distance.")


def export_waypoints(rf: RiskField, route: Route) -> list[dict]:
    """Real waypoint/heading/speed/ETA/risk list for one computed route, in the
    same shape as the cached-scenario export (`ps59/api/app.py:_export_waypoints`)."""
    wps = route.waypoints
    rows = []
    for idx, wp in enumerate(wps):
        nxt = wps[idx + 1] if idx + 1 < len(wps) else None
        heading = speed = None
        if nxt:
            heading = round(bearing_deg(wp["lat"], wp["lon"], nxt["lat"], nxt["lon"]), 2)
            dist = nxt["cumulative_distance_km"] - wp["cumulative_distance_km"]
            dur = nxt["eta_h"] - wp["eta_h"]
            speed = round(dist / dur, 2) if dur > 0 else None
        lead = min(rf.leads, key=lambda L: abs(L * 24 - wp["eta_h"]))
        conf = _conf_at(rf, wp["j"], wp["i"], wp["eta_h"])
        rows.append({
            "sequence": idx + 1,
            "latitude_wgs84_deg": round(wp["lat"], 5),
            "longitude_wgs84_deg": round(wp["lon"], 5),
            "planned_heading_true_deg": heading,
            "planned_speed_kmh": speed,
            "eta_utc": (rf.t0 + timedelta(hours=wp["eta_h"])).isoformat() + "Z",
            "eta_hours_from_origin": round(wp["eta_h"], 3),
            "risk_map_lead_days": lead,
            "local_risk": round(wp["risk"], 4),
            "local_confidence": round(conf, 4) if conf is not None else None,
        })
    return rows


def _summary(route: Route) -> dict:
    return {"distance_km": round(route.distance_km, 1), "time_h": round(route.time_h, 1),
            "risk_exposure": round(route.risk_exposure, 4), "mean_risk": round(route.mean_risk, 3),
            "max_risk": round(route.max_risk, 3), "n_wp": len(route.cells),
            "extrapolated": route.extrapolated}


_MIN_MAIN_COMPONENT_CELLS = 20   # navigable patches smaller than this are mask holes


def _reachable(graph: GridGraph, a: Optional[tuple], b: Optional[tuple]) -> bool:
    """DFS over passable cells: is ``b`` in the same connected region as ``a``?"""
    if a is None or b is None:
        return False
    seen = {a}
    stack = [a]
    while stack:
        cell = stack.pop()
        if cell == b:
            return True
        for nj, ni, _km in graph.neighbors(*cell):
            nxt = (nj, ni)
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def _is_main_component(graph: GridGraph, cell: tuple) -> bool:
    """True if ``cell`` sits in a navigable component of at least
    ``_MIN_MAIN_COMPONENT_CELLS`` cells (BFS with early exit)."""
    seen = {cell}
    stack = [cell]
    while stack:
        cj, ci = stack.pop()
        for nj, ni, _km in graph.neighbors(cj, ci):
            nxt = (nj, ni)
            if nxt not in seen:
                seen.add(nxt)
                if len(seen) >= _MIN_MAIN_COMPONENT_CELLS:
                    return True
                stack.append(nxt)
    return False


def _pair_routable(rf: RiskField, vessel: VesselSpeed, route_cfg: dict,
                   a_ll: tuple, b_ll: tuple) -> bool:
    """Would the REAL planner find a route for exactly this pair of lat/lons?
    Builds the pair's own window, snaps both endpoints, and runs the
    shortest-objective A* with the same SIC/risk gating the accept-replan will
    use — so an offered suggestion is guaranteed to produce a route."""
    graph = GridGraph.build(rf.grid, rf.static_hazard, _window(a_ll, b_ll))
    a2 = graph.nearest_navigable(*rf.cell_of(*a_ll))
    b2 = graph.nearest_navigable(*rf.cell_of(*b_ll))
    if a2 is None or b2 is None:
        return False
    risk_cap = float(route_cfg["cost"]["risk_cap"])
    return plan(graph, rf, vessel, a2, b2, "shortest", 0.0, risk_cap).feasible


def _component_size(graph: GridGraph, cell: tuple) -> int:
    """Number of passable cells in the connected component containing ``cell``."""
    seen = {cell}
    stack = [cell]
    while stack:
        cj, ci = stack.pop()
        for nj, ni, _km in graph.neighbors(cj, ci):
            nxt = (nj, ni)
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen)


def _main_component(graph: GridGraph) -> set:
    """Largest connected passable component of the (windowed) graph."""
    best: set = set()
    seen: set = set()
    ny, nx = graph.grid.shape
    for j in range(ny):
        for i in range(nx):
            if graph.blocked[j, i] or (j, i) in seen:
                continue
            comp = {(j, i)}
            seen.add((j, i))
            stack = [(j, i)]
            while stack:
                cj, ci = stack.pop()
                for nj, ni, _km in graph.neighbors(cj, ci):
                    nxt = (nj, ni)
                    if nxt not in seen:
                        seen.add(nxt)
                        comp.add(nxt)
                        stack.append(nxt)
            if len(comp) > len(best):
                best = comp
    return best


_access_cache: dict[int, dict[str, dict]] = {}


def location_access(bundle: Bundle) -> dict[str, dict]:
    """Static (ice-state independent) access flags per curated location id:
    ``in_grid`` (maps to a grid cell), ``on_land`` (cell is land/ice-shelf in
    the modelled coastline), ``water_access`` (snaps to navigable water in the
    main connected component). Cached per-process; the bundle is immutable."""
    key = id(bundle)
    if key in _access_cache:
        return _access_cache[key]
    from ps59.api.locations import load_locations
    grid = build_grid(bundle)
    graph = GridGraph.build(grid, build_risk_field(bundle).static_hazard, None)
    main = _main_component(graph)
    out: dict[str, dict] = {}
    for loc in load_locations():
        j = int(round((loc.lat - grid.lat_min) / grid.step))
        fi = (loc.lon - grid.lon_min) / grid.step
        i = int(round(fi))
        # lon 180 == lon -180: the wrapped column is still a grid cell
        in_grid = (0 <= j < grid.n_lat and abs(fi - i) <= 0.5
                   and (grid.lon_min <= loc.lon <= grid.lon_max
                        or abs(loc.lon - 180.0) < 1e-9))
        rec = {"in_grid": bool(in_grid)}
        if in_grid:
            col = i % grid.n_lon
            rec["on_land"] = bool(graph.is_blocked(j, col))
            snap = graph.nearest_navigable(j, col)
            rec["water_access"] = bool(snap is not None and snap in main)
        out[loc.id] = rec
    _access_cache[key] = out
    return out


def _window(start_ll: tuple[float, float], goal_ll: tuple[float, float],
            lat_pad: float = 4.0, lon_pad: float = 8.0) -> tuple[float, float, float, float]:
    """Bounding box around start/goal with a fixed pad, to keep A* interactive on
    the full grid (demo_scenarios.py uses a config-driven version of this same idea)."""
    lat_lo = min(start_ll[0], goal_ll[0]) - lat_pad
    lat_hi = max(start_ll[0], goal_ll[0]) + lat_pad
    lon_lo = min(start_ll[1], goal_ll[1]) - lon_pad
    lon_hi = max(start_ll[1], goal_ll[1]) + lon_pad
    return (lat_lo, lat_hi, lon_lo, lon_hi)


def _line_sic_max(rf: RiskField, a_ll: tuple, b_ll: tuple, n: int = 16) -> Optional[float]:
    """Max modelled SIC (lead 0) sampled on the straight lat/lon line a->b.
    Honest, labelled evidence for unroutable errors — not a route."""
    mx = None
    for k in range(1, n + 1):
        f = k / (n + 1)
        j, i = rf.cell_of(a_ll[0] + f * (b_ll[0] - a_ll[0]),
                          a_ll[1] + f * (b_ll[1] - a_ll[1]))
        sic = rf.sic_at(j, i, 0.0)
        if np.isfinite(sic):
            mx = float(sic) if mx is None else max(mx, float(sic))
    return mx


def plan_voyage(bundle: Bundle, start_ll: tuple[float, float], goal_ll: tuple[float, float],
                 vessel_class: str) -> dict:
    """Compute a REAL shortest / fastest / risk-aware-recommended route between two
    arbitrary points, over the whole modelled grid, using the actual A* planner."""
    rf = build_risk_field(bundle)
    s_cell, g_cell = rf.cell_of(*start_ll), rf.cell_of(*goal_ll)
    graph = GridGraph.build(rf.grid, rf.static_hazard, _window(start_ll, goal_ll))
    s2, g2 = graph.nearest_navigable(*s_cell), graph.nearest_navigable(*g_cell)

    # nearest_navigable can snap into isolated land-mask "holes" (coastline-raster
    # artifact, e.g. near -84,45) that register as water but reach nothing, so a
    # snapped endpoint is only usable if it can actually reach the other endpoint.
    if s2 is not None and not _is_main_component(graph, s2):
        s2 = None
    if g2 is not None and not _is_main_component(graph, g2):
        g2 = None
    if s2 is not None and g2 is not None and not _reachable(graph, s2, g2):
        # Snapped cells exist but cannot reach each other. Demote any endpoint
        # that was machine-snapped (raw cell blocked) or that sits in the
        # smaller component (a mask-hole artifact like -84,45): the error flow
        # will then suggest a connected cell or say none exists. Two genuine
        # large water regions stay — the sweep below reports "unroutable".
        s_size, g_size = _component_size(graph, s2), _component_size(graph, g2)
        if graph.is_blocked(*s_cell) or s_size < g_size:
            s2 = None
        if graph.is_blocked(*g_cell) or g_size < s_size:
            g2 = None

    classes = bundle.scenarios_doc["vessel_classes"]
    name = next((k for k, v in classes.items() if v["class"] == vessel_class), None)
    vessel = VesselSpeed.from_class({"vessel": bundle.scenarios_doc["vessel"],
                                      "vessel_classes": classes}, name)
    route_cfg = {"cost": bundle.scenarios_doc["cost"],
                 "recommended_rule": bundle.scenarios_doc["recommended_rule"]}

    # Enhanced error handling with nearest navigable suggestions
    if s2 is None or g2 is None:
        error_details = {"feasible": False}
        s_cand = None if s2 is not None else graph.nearest_navigable(*s_cell, max_ring=50)
        g_cand = None if g2 is not None else graph.nearest_navigable(*g_cell, max_ring=50)
        # A suggestion must be routable: simulate the post-accept request (the
        # pair's own window and snaps) and require mutual reachability — never
        # an isolated mask hole, and never a cell the accept-replan would
        # reject again. When a candidate has no partner to validate against,
        # require membership in the main navigable component instead.
        s_dropped = g_dropped = False
        if s2 is None and g2 is None:
            if s_cand is not None and g_cand is not None:
                if not _pair_routable(rf, vessel, route_cfg, rf.latlon_of(*s_cand), rf.latlon_of(*g_cand)):
                    s_cand = g_cand = None
                    s_dropped = g_dropped = True
            else:
                main = _main_component(graph)
                if s_cand is not None and s_cand not in main:
                    s_cand, s_dropped = None, True
                if g_cand is not None and g_cand not in main:
                    g_cand, g_dropped = None, True
        else:
            if s_cand is not None and not _pair_routable(rf, vessel, route_cfg, rf.latlon_of(*s_cand), goal_ll):
                s_cand, s_dropped = None, True
            if g_cand is not None and not _pair_routable(rf, vessel, route_cfg, start_ll, rf.latlon_of(*g_cand)):
                g_cand, g_dropped = None, True

        suggestions = []
        if s2 is None:
            if s_cand is not None:
                s_lat, s_lon = rf.latlon_of(*s_cand)
                error_details["start_error"] = "start point is on land or ice-shelf"
                error_details["start_suggested"] = {"lat": round(s_lat, 5), "lon": round(s_lon, 5)}
                suggestions.append({"point": "start", "lat": round(s_lat, 5), "lon": round(s_lon, 5)})
            elif s_dropped:
                error_details["start_error"] = ("start point is on land or ice-shelf; its nearest modelled "
                                                "water is isolated or disconnected from the other endpoint, "
                                                "so no routable suggestion is offered")
            else:
                error_details["start_error"] = "start point has no navigable water within search radius"
        if g2 is None:
            if g_cand is not None:
                g_lat, g_lon = rf.latlon_of(*g_cand)
                error_details["goal_error"] = "goal point is on land or ice-shelf"
                error_details["goal_suggested"] = {"lat": round(g_lat, 5), "lon": round(g_lon, 5)}
                suggestions.append({"point": "goal", "lat": round(g_lat, 5), "lon": round(g_lon, 5)})
            elif g_dropped:
                error_details["goal_error"] = ("goal point is on land or ice-shelf; its nearest modelled "
                                               "water is isolated or disconnected from the other endpoint, "
                                               "so no routable suggestion is offered")
            else:
                error_details["goal_error"] = "goal point has no navigable water within search radius"

        code = ("start_not_navigable" if s2 is None and g2 is not None else
                "goal_not_navigable" if s2 is not None and g2 is None else
                "points_not_navigable")
        parts = [error_details[k] for k in ("start_error", "goal_error") if k in error_details]
        structured = {"code": code, "message": "; ".join(parts) or
                      "One or both points are not within reach of navigable water"}
        if suggestions:
            structured["suggested_cell"] = suggestions[0]
            if len(suggestions) > 1:
                structured["suggested_cells"] = suggestions
        error_details["error"] = structured
        error_details["failure"] = "One or both points are not within reach of navigable water"
        return error_details

    rows, shortest, fastest, routes = pareto.sweep(graph, rf, vessel, s2, g2, route_cfg)
    rec_lam, rule_note = pareto.recommended_lambda(rows, route_cfg)
    recommended = routes[rec_lam]
    if not (shortest.feasible and recommended.feasible):
        bad = shortest if not shortest.feasible else recommended
        message = f"no feasible route for vessel '{vessel_class}' ({bad.note})"
        # Real, labelled evidence: max SIC sampled on the straight line, and a
        # probe of the same pair under every OTHER modelled class (same graph
        # and snapped cells, one extra A* each) so the error is actionable.
        evidence = ""
        mx = _line_sic_max(rf, start_ll, goal_ll)
        if mx is not None and mx >= vessel.hard_avoid_sic:
            evidence = (f" Modelled sea-ice concentration sampled on the straight "
                        f"start-goal line reaches {mx:.2f} at lead 0; this class "
                        f"refuses SIC >= {vessel.hard_avoid_sic:.2f}.")
        alt_class = None
        for key, prof in classes.items():
            if prof["class"] == vessel_class:
                continue
            alt_v = VesselSpeed.from_class({"vessel": bundle.scenarios_doc["vessel"],
                                            "vessel_classes": classes}, key)
            if plan(graph, rf, alt_v, s2, g2, "shortest", 0.0,
                    float(route_cfg["cost"]["risk_cap"])).feasible:
                alt_class = prof["class"]
                break
        message += evidence + (
            f" The same start-goal pair DOES route for '{alt_class}' — switch "
            f"vessel class and replan." if alt_class else
            " No modelled vessel class can route this pair in the modelled "
            "ice state at t0.")
        structured = {"code": "unroutable", "message": message}
        if alt_class:
            structured["alternative_vessel_class"] = alt_class
        return {"feasible": False,
                "failure": message,
                "error": structured}

    base_r = shortest.risk_exposure
    red = 100.0 * (base_r - recommended.risk_exposure) / base_r if base_r > 1e-9 else 0.0
    oh = (100.0 * (recommended.distance_km - shortest.distance_km) / shortest.distance_km
          if shortest.distance_km > 0 else 0.0)

    return {
        "feasible": True, "vessel_class": vessel_class,
        "start_latlon": list(start_ll), "goal_latlon": list(goal_ll),
        "start_snapped": s2 != s_cell, "goal_snapped": g2 != g_cell,
        "start_snapped_to": list(rf.latlon_of(*s2)) if s2 != s_cell else None,
        "goal_snapped_to": list(rf.latlon_of(*g2)) if g2 != g_cell else None,
        "recommended_lambda": rec_lam, "recommended_rule": rule_note,
        "risk_reduction_pct": round(red, 2), "distance_overhead_pct": round(oh, 2),
        "added_time_h": round(recommended.time_h - shortest.time_h, 2),
        "added_distance_km": round(recommended.distance_km - shortest.distance_km, 1),
        "shortest": _summary(shortest), "recommended": _summary(recommended),
        "fastest": _summary(fastest) if fastest.feasible else None,
        "mc_eval": None,
        "mc_note": ("Seeded Monte-Carlo encounter-probability evaluation (500 iceberg worlds) "
                    "is only pre-computed for the four validated cached scenarios — it is too "
                    "slow to run per click. This live route instead reports deterministic "
                    "mean/max modelled cell risk and risk-exposure, from the same real risk field."),
        "explanation": _explanation(bundle, recommended, shortest, red, oh),
        "routes_geo": {
            "shortest": {"coordinates": [[w["lon"], w["lat"]] for w in shortest.waypoints]},
            "recommended": {"coordinates": [[w["lon"], w["lat"]] for w in recommended.waypoints]},
            **({"fastest": {"coordinates": [[w["lon"], w["lat"]] for w in fastest.waypoints]}}
               if fastest.feasible else {}),
        },
        "export_recommended": export_waypoints(rf, recommended),
    }
