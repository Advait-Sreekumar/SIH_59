"""State contract — one time step (or a stack) of the canonical PS59 grid.

Aligns with ``state_builder.schemas.state_schema.StateSchema`` (schema v1.0.0):
EPSG:4326, 0.25 deg, lat[-90,-60], lon[-180,180) -> 121 x 1440.

The State Builder writes a NetCDF; downstream modules load it and validate a
slice through ``StateSlice.from_dataset`` rather than importing builder code.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, ConfigDict, field_validator

CANONICAL_VARIABLES: List[str] = [
    "sic", "sit", "sst",
    "ocean_u", "ocean_v",
    "wind_u", "wind_v",
    "temperature", "pressure",
]


class GridSpec(BaseModel):
    """Immutable canonical grid definition (the frozen spatial contract)."""

    model_config = ConfigDict(frozen=True)

    spatial_reference: str = "EPSG:4326"
    lat_min: float = -90.0
    lat_max: float = -60.0
    lon_min: float = -180.0
    lon_max: float = 179.75
    step: float = 0.25
    n_lat: int = 121
    n_lon: int = 1440

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_lat, self.n_lon)


class StateSlice(BaseModel):
    """A single time step of the canonical State.

    Holds arrays as numpy; ``arbitrary_types_allowed`` lets pydantic carry them
    while still validating shape/units metadata around them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    time: datetime
    grid: GridSpec = Field(default_factory=GridSpec)
    variables: Dict[str, np.ndarray]           # var -> (n_lat, n_lon)
    validity: Dict[str, np.ndarray]            # valid_<var> -> (n_lat, n_lon) in {0,1}
    land_mask: np.ndarray                       # (n_lat, n_lon)
    units: Dict[str, str] = Field(default_factory=dict)
    provenance: Dict[str, str] = Field(default_factory=dict)
    schema_version: str = "1.0.0"

    @field_validator("variables", "validity")
    @classmethod
    def _finite_shape(cls, v: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        for name, arr in v.items():
            if arr.ndim != 2:
                raise ValueError(f"'{name}' must be 2-D (lat, lon); got {arr.ndim}-D")
        return v

    def sample(self, var: str, lat: float, lon: float) -> float:
        """Nearest-cell value of ``var`` at (lat, lon); NaN if outside grid/invalid."""
        g = self.grid
        if not (g.lat_min <= lat <= g.lat_max and g.lon_min <= lon <= g.lon_max):
            return float("nan")
        j = int(round((lat - g.lat_min) / g.step))
        i = int(round(((lon - g.lon_min) % 360.0) / g.step)) % g.n_lon
        j = min(max(j, 0), g.n_lat - 1)
        return float(self.variables[var][j, i])
