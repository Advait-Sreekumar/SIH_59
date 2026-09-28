"""Lambda sweep -> Pareto front, and the stated recommended-lambda rule.

For a scenario we plan the shortest-distance and fastest baselines once, then the
risk-aware planner across the configured lambda grid. Each risk-aware route is
scored for distance overhead (vs the shortest-distance route) and risk-exposure
reduction (vs the same shortest route). The recommended lambda is then chosen by
a RULE fixed in config/route.yaml *before* any Monte-Carlo evaluation — never by
picking whatever looked best afterwards.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ps59.route.graph import GridGraph
from ps59.route.planner import Route, plan
from ps59.route.risk_field import RiskField
from ps59.route.speed import VesselSpeed


def _pct(base: float, val: float) -> float:
    return 100.0 * (base - val) / base if base > 1e-12 else 0.0


def sweep(graph: GridGraph, rf: RiskField, vessel: VesselSpeed,
          start, goal, cfg: dict) -> Tuple[List[dict], Route, Route, Dict[float, Route]]:
    """Return (rows, shortest_route, fastest_route, {lambda: risk_aware_route})."""
    risk_cap = float(cfg["cost"]["risk_cap"])
    shortest = plan(graph, rf, vessel, start, goal, "shortest", 0.0, risk_cap)
    fastest = plan(graph, rf, vessel, start, goal, "fastest", 0.0, risk_cap)
    routes: Dict[float, Route] = {}
    rows: List[dict] = []
    base_d = shortest.distance_km if shortest.feasible else 0.0
    base_r = shortest.risk_exposure if shortest.feasible else 0.0
    for lam in cfg["cost"]["lambda_grid"]:
        r = plan(graph, rf, vessel, start, goal, "risk_aware", float(lam), risk_cap)
        routes[float(lam)] = r
        rows.append({
            "lambda": float(lam),
            "feasible": r.feasible,
            "distance_km": r.distance_km,
            "time_h": r.time_h,
            "risk_exposure": r.risk_exposure,
            "mean_risk": r.mean_risk,
            "max_risk": r.max_risk,
            "distance_overhead_pct": -_pct(base_d, r.distance_km) if r.feasible else float("nan"),
            "risk_reduction_pct": _pct(base_r, r.risk_exposure) if r.feasible else float("nan"),
        })
    _mark_pareto(rows)
    return rows, shortest, fastest, routes


def _mark_pareto(rows: List[dict]) -> None:
    """Flag rows on the (distance_overhead, risk_exposure) Pareto front (both min)."""
    feas = [r for r in rows if r["feasible"]]
    for r in rows:
        r["pareto"] = False
    for r in feas:
        dominated = any(
            (o["distance_overhead_pct"] <= r["distance_overhead_pct"] and
             o["risk_exposure"] <= r["risk_exposure"]) and
            (o["distance_overhead_pct"] < r["distance_overhead_pct"] or
             o["risk_exposure"] < r["risk_exposure"])
            for o in feas if o is not r)
        r["pareto"] = not dominated


def recommended_lambda(rows: List[dict], cfg: dict) -> Tuple[float, str]:
    """Apply the stated rule. Returns (lambda, human-readable rule note)."""
    rule = cfg["recommended_rule"]
    tgt = float(rule["target_risk_reduction_pct"])
    max_oh = float(rule["max_distance_overhead_pct"])
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return 0.0, "no feasible risk-aware route; recommended = shortest (lambda 0)"
    qualifying = [r for r in feas
                  if r["risk_reduction_pct"] >= tgt and r["distance_overhead_pct"] <= max_oh]
    if qualifying:
        lam = min(qualifying, key=lambda r: r["lambda"])["lambda"]
        return lam, (f"smallest lambda with risk reduction >= {tgt:g}% and distance "
                     f"overhead <= {max_oh:g}% (rule met): lambda={lam:g}")
    # knee fallback: best reduction per unit overhead
    knee = max(feas, key=lambda r: r["risk_reduction_pct"] / max(r["distance_overhead_pct"], 1.0))
    return knee["lambda"], (f"no lambda met reduction>={tgt:g}% within overhead<={max_oh:g}%; "
                            f"fell back to Pareto knee (max reduction/overhead): "
                            f"lambda={knee['lambda']:g}")
