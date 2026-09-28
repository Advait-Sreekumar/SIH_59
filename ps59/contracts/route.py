"""Route recommendation contract — router -> dashboard.

Carries the recommended (risk-aware) route, the shortest-path baseline, and the
quantified BENEFIT of choosing the recommended route (the judge-facing metric).
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, ConfigDict


class Waypoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    lat: float = Field(ge=-90, le=-40)
    lon: float = Field(ge=-180, le=180)
    cumulative_distance_km: float = Field(ge=0)
    cumulative_risk: float = Field(ge=0)
    eta_h: Optional[float] = None


class RouteRecommendation(BaseModel):
    """Recommended route vs shortest-path baseline, with the benefit metric."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    origin_time: datetime
    start: Waypoint
    goal: Waypoint

    recommended: List[Waypoint]
    baseline_shortest: List[Waypoint]

    # Benefit metric: how much risk the recommended route avoids, and at what
    # extra distance cost. Positive risk_reduction_pct = safer than shortest.
    recommended_distance_km: float
    baseline_distance_km: float
    recommended_total_risk: float
    baseline_total_risk: float
    risk_reduction_pct: float
    distance_overhead_pct: float

    explanation: str = Field(
        default="",
        description="Human-readable why (which hazards the detour avoids).",
    )
    provenance: dict = Field(default_factory=dict)
