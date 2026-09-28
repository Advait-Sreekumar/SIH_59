"""Data-generated route explanation (the "why").

The recommended route's justification is built entirely from the risk field via
``RiskField.explain_at`` — no hard-coded narrative. We locate the highest-risk
cell the shortest route crosses that the recommended route avoids, ask the risk
field which hazard dominates there and by how much, and state the resulting
risk-exposure reduction and distance overhead. If the recommended route equals
the shortest one (no useful detour) that fact is reported plainly.
"""
from __future__ import annotations

from typing import Optional

from ps59.route.planner import Route
from ps59.route.risk_field import RiskField


def route_explanation(rf: RiskField, recommended: Route, baseline: Route,
                      risk_reduction_pct: float, distance_overhead_pct: float) -> str:
    if not recommended.feasible:
        return "No feasible recommended route (all corridors blocked by land/ice or above the risk cap)."
    rec_cells = set(recommended.cells)
    avoided = [wp for wp in baseline.waypoints if (wp["j"], wp["i"]) not in rec_cells]

    if not avoided or abs(risk_reduction_pct) < 1.0:
        return (f"The recommended route is essentially the shortest route "
                f"(risk-exposure change {risk_reduction_pct:+.0f}%, distance overhead "
                f"{distance_overhead_pct:+.0f}%): no materially safer detour exists here, "
                f"so the planner adds little or nothing.")

    worst = max(avoided, key=lambda wp: wp["risk"])
    ex = rf.explain_at(worst["lat"], worst["lon"], worst["eta_h"])
    contribs = ex["contributions"]
    dom = ex["dominant"]
    total = contribs.get("total", 0.0)
    dom_val = contribs.get(dom, 0.0)
    return (f"The recommended route detours around a cell near "
            f"({worst['lat']:.1f}, {worst['lon']:.1f}) that the shortest route would "
            f"cross at about {worst['eta_h']/24.0:.1f} d, where the modelled total risk "
            f"is {total:.2f} and '{dom}' is the dominant hazard "
            f"(contributing {dom_val:.2f} at lead {ex['lead_days']} d). "
            f"Taking the detour cuts modelled risk exposure by {risk_reduction_pct:.0f}% "
            f"for {distance_overhead_pct:.0f}% extra distance.")
