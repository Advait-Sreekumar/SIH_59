"""Risk map contract — gridded, explainable hazard field consumed by the router."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List

import numpy as np
from pydantic import BaseModel, Field, ConfigDict, field_validator

from ps59.contracts.state import GridSpec


class RiskMap(BaseModel):
    """Total navigation risk on the canonical grid, plus its contributing layers.

    ``layers`` keeps each component (iceberg encounter probability, sea-ice
    resistance, shallow-water/grounding hazard, ...) so a risk value at any cell
    is fully traceable — no black box.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    time: datetime
    grid: GridSpec = Field(default_factory=GridSpec)

    total_risk: np.ndarray                      # (n_lat, n_lon), normalised [0, 1]
    layers: Dict[str, np.ndarray]               # component -> (n_lat, n_lon) [0, 1]
    weights: Dict[str, float]                   # component -> weight used in the sum
    lead_time_h: float = 0.0
    provenance: Dict[str, str] = Field(default_factory=dict)

    @field_validator("total_risk")
    @classmethod
    def _2d(cls, v: np.ndarray) -> np.ndarray:
        if v.ndim != 2:
            raise ValueError(f"total_risk must be 2-D; got {v.ndim}-D")
        return v

    def explain(self, lat: float, lon: float) -> Dict[str, float]:
        """Per-layer weighted contributions at a cell (sums to total_risk there)."""
        g = self.grid
        j = min(max(int(round((lat - g.lat_min) / g.step)), 0), g.n_lat - 1)
        i = int(round(((lon - g.lon_min) % 360.0) / g.step)) % g.n_lon
        out = {name: float(self.weights.get(name, 0.0) * layer[j, i])
               for name, layer in self.layers.items()}
        out["total"] = float(self.total_risk[j, i])
        return out
