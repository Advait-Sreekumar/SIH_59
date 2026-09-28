"""Time-dependent route planning: shortest-distance, fastest, and risk-aware.

A* with an admissible, consistent heuristic (justified below). Each node's label
is its least *objective cost*; alongside it we carry the physical arrival time
(accumulated travel hours), so the risk and vessel speed on an edge are read at
the ship's ETA there — the risk field is time-dependent (lead-indexed maps).

Edge cost, from cell u (reached at ETA t_u) to neighbour v across d km:
  speed_v   = vessel.speed(SIC(v, t_u))                # km/h, SIC-dependent
  travel_h  = d / speed_v
  risk_v    = risk(v, t_u + travel_h)                  # time-dependent total risk
  exposure  = risk_v * travel_h                        # risk-hours
  cost      = { d            (shortest)
              { travel_h     (fastest)
              { travel_h + lambda * exposure           (risk_aware)
v is hard-avoided (edge skipped) if risk_v > risk_cap or SIC(v) >= hard_avoid_sic;
land/ice-shelf is already absent from the graph.

Heuristic h(v)= geodesic(v, goal) for `shortest`, geodesic(v,goal)/v_max for the
time objectives. Both are admissible: a straight geodesic lower-bounds any path
distance, and no leg can be faster than v_max, so h never overestimates the true
remaining cost (the risk term is >= 0, so adding it only raises the true cost).

Time-dependence caveat (stated in the report/LIMITATIONS): treating the first
settled label as optimal assumes the cost-to-arrive does not *decrease* by
dawdling (a FIFO-like assumption). Over multi-day regional voyages on ~28 km
cells the lead-indexed risk varies slowly along a route, so this is a documented
approximation, not an exact time-dependent shortest path.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from ps59.geo import geodesic_km
from ps59.route.graph import GridGraph
from ps59.route.risk_field import RiskField
from ps59.route.speed import VesselSpeed

Cell = Tuple[int, int]


@dataclass
class Route:
    feasible: bool
    objective: str
    lam: float
    cells: List[Cell] = field(default_factory=list)
    waypoints: List[dict] = field(default_factory=list)
    distance_km: float = 0.0
    time_h: float = 0.0
    risk_exposure: float = 0.0            # sum risk * travel_h (risk-hours)
    mean_risk: float = 0.0
    max_risk: float = 0.0
    extrapolated: bool = False
    note: str = ""


def _heuristic(rf: RiskField, node: Cell, goal_ll: Tuple[float, float],
               objective: str, v_max: float) -> float:
    lat, lon = rf.latlon_of(*node)
    d = geodesic_km(lat, lon, goal_ll[0], goal_ll[1])
    return d if objective == "shortest" else d / v_max


def plan(graph: GridGraph, rf: RiskField, vessel: VesselSpeed,
         start: Cell, goal: Cell, objective: str, lam: float,
         risk_cap: float) -> Route:
    """Plan one route. ``objective`` in {shortest, fastest, risk_aware}."""
    if graph.is_blocked(*start):
        return Route(False, objective, lam, note="start cell is impassable (land/ice-shelf)")
    if graph.is_blocked(*goal):
        return Route(False, objective, lam, note="goal cell is impassable (land/ice-shelf)")
    v_max = vessel.v_max_kmh
    goal_ll = rf.latlon_of(*goal)

    g_cost: Dict[Cell, float] = {start: 0.0}
    arr_time: Dict[Cell, float] = {start: 0.0}
    dist_km: Dict[Cell, float] = {start: 0.0}
    risk_exp: Dict[Cell, float] = {start: 0.0}
    came: Dict[Cell, Cell] = {}
    extrap_hit = False
    counter = 0
    h0 = _heuristic(rf, start, goal_ll, objective, v_max)
    pq: List[Tuple[float, int, Cell]] = [(h0, 0, start)]
    closed = set()

    while pq:
        _, _, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        if u == goal:
            break
        t_u = arr_time[u]
        for nj, ni, d_km in graph.neighbors(*u):
            v = (nj, ni)
            if v in closed:
                continue
            sic_v = rf.sic_at(nj, ni, t_u)
            if not vessel.navigable(sic_v):
                continue                                  # heavy pack: hard ice wall
            speed_v = float(vessel.speed_kmh(sic_v))
            travel_h = d_km / speed_v
            risk_v, extr = rf.risk_at(nj, ni, t_u + travel_h)
            if risk_v > risk_cap:
                continue                                  # hard-avoid high-risk cell
            exposure = risk_v * travel_h
            if objective == "shortest":
                step = d_km
            elif objective == "fastest":
                step = travel_h
            else:
                step = travel_h + lam * exposure
            cand = g_cost[u] + step
            if cand < g_cost.get(v, float("inf")):
                g_cost[v] = cand
                arr_time[v] = t_u + travel_h
                dist_km[v] = dist_km[u] + d_km
                risk_exp[v] = risk_exp[u] + exposure
                came[v] = u
                extrap_hit = extrap_hit or extr
                counter += 1
                pri = cand + _heuristic(rf, v, goal_ll, objective, v_max)
                heapq.heappush(pq, (pri, counter, v))

    if goal not in came and goal != start:
        return Route(False, objective, lam, note="no feasible route (goal unreachable)")

    # reconstruct
    cells: List[Cell] = [goal]
    while cells[-1] != start:
        cells.append(came[cells[-1]])
    cells.reverse()

    wps, risks = [], []
    for c in cells:
        lat, lon = rf.latlon_of(*c)
        r, _ = rf.risk_at(c[0], c[1], arr_time[c])
        risks.append(r)
        wps.append({"lat": lat, "lon": lon, "j": c[0], "i": c[1],
                    "cumulative_distance_km": dist_km[c], "eta_h": arr_time[c],
                    "cumulative_risk": risk_exp[c], "risk": r})
    return Route(
        feasible=True, objective=objective, lam=lam, cells=cells, waypoints=wps,
        distance_km=dist_km[goal], time_h=arr_time[goal], risk_exposure=risk_exp[goal],
        mean_risk=float(np.mean(risks)) if risks else 0.0,
        max_risk=float(np.max(risks)) if risks else 0.0,
        extrapolated=extrap_hit,
        note="ok",
    )
