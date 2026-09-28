"""Iceberg trajectory forecast contract — the headline deliverable.

Encodes a predicted track with per-lead-time UNCERTAINTY so the system can say
e.g. "predicted iceberg encounter within 18-24 h, confidence 82%".
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, ConfigDict, model_validator


class TrajectoryPoint(BaseModel):
    """One forecast step: mean position + uncertainty ellipse (km)."""

    model_config = ConfigDict(frozen=True)

    lead_time_h: float = Field(ge=0, description="Hours ahead of the forecast origin")
    time: datetime
    lat: float = Field(ge=-90, le=-40)
    lon: float = Field(ge=-180, le=180)

    # Uncertainty: 1-sigma position error, decomposed + summarised.
    sigma_along_km: float = Field(ge=0, description="1-sigma along-track error (km)")
    sigma_cross_km: float = Field(ge=0, description="1-sigma cross-track error (km)")
    sigma_km: float = Field(ge=0, description="1-sigma isotropic-equivalent radius (km)")

    # Optional ensemble spread endpoints for plotting (lat/lon members).
    ensemble_lats: Optional[List[float]] = None
    ensemble_lons: Optional[List[float]] = None


class IcebergForecast(BaseModel):
    """Full probabilistic forecast for one iceberg from a given origin time."""

    model_config = ConfigDict(frozen=True)

    iceberg_id: str
    origin_time: datetime
    origin_lat: float
    origin_lon: float
    size_km2: Optional[float] = None

    model_name: str = Field(description="e.g. 'persistence', 'physics', 'physics+ml'")
    track: List[TrajectoryPoint]

    # How the uncertainty was produced (for explainability + calibration audit).
    uncertainty_method: str = Field(
        default="ensemble",
        description="'ensemble' | 'quantile' | 'analytic'",
    )
    seed: int = 59

    @model_validator(mode="after")
    def _monotonic_leads(self) -> "IcebergForecast":
        leads = [p.lead_time_h for p in self.track]
        if leads != sorted(leads):
            raise ValueError("track lead_time_h must be non-decreasing")
        return self

    @property
    def max_lead_h(self) -> float:
        return self.track[-1].lead_time_h if self.track else 0.0
