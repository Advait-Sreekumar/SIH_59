"""Typed inter-module contracts (pydantic v2).

These are the ONLY structures modules exchange:

- ``StateSlice``      : State Builder -> everyone (one time step of the canonical grid)
- ``IcebergForecast`` : Trajectory engine -> Risk (predicted track + uncertainty)
- ``RiskMap``         : Risk engine -> Route planner (gridded hazard cost)
- ``RouteRecommendation`` : Route planner -> Dashboard (waypoints + benefit metric)

Every prediction carries uncertainty. Contracts are frozen for parallel dev.
"""
from ps59.contracts.state import GridSpec, StateSlice
from ps59.contracts.forecast import TrajectoryPoint, IcebergForecast
from ps59.contracts.risk import RiskMap
from ps59.contracts.route import Waypoint, RouteRecommendation

__all__ = [
    "GridSpec",
    "StateSlice",
    "TrajectoryPoint",
    "IcebergForecast",
    "RiskMap",
    "Waypoint",
    "RouteRecommendation",
]

SCHEMA_VERSION = "1.0.0"
