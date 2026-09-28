"""Vessel speed as a documented function of sea-ice concentration (SIC).

ASSUMPTION (labelled everywhere it surfaces): PS59 has no measured
speed-in-ice curve, so we adopt one stated, piecewise-linear model for a single
stated vessel class (see config/route.yaml `vessel`). Full speed in open water,
ramping linearly down to a minimum speed at heavy pack, and impassable above a
hard-avoid SIC. NaN SIC (unknown ice) is treated cautiously as the minimum
speed and flagged as elevated uncertainty by the caller — never as open water.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VesselSpeed:
    """Piecewise-linear speed(SIC) for one stated vessel class (km/h)."""
    v_open_kmh: float
    v_min_kmh: float
    sic_free: float
    sic_slow: float
    hard_avoid_sic: float
    nan_speed_kmh: float
    vessel_class: str = "unspecified"

    @classmethod
    def _from_profile(cls, v: dict) -> "VesselSpeed":
        return cls(
            v_open_kmh=float(v["v_open_water_kmh"]),
            v_min_kmh=float(v["v_min_kmh"]),
            sic_free=float(v["sic_free"]),
            sic_slow=float(v["sic_slow"]),
            hard_avoid_sic=float(v["hard_avoid_sic"]),
            nan_speed_kmh=float(v["nan_speed_kmh"]),
            vessel_class=str(v.get("class", "unspecified")),
        )

    @classmethod
    def from_cfg(cls, cfg: dict) -> "VesselSpeed":
        """Default vessel (the `vessel` block) — the PC5 baseline."""
        return cls._from_profile(cfg["vessel"])

    @classmethod
    def from_class(cls, cfg: dict, name: str | None) -> "VesselSpeed":
        """Vessel by name from `vessel_classes`; falls back to the `vessel`
        default when ``name`` is None/empty or absent from the map (the caller
        is responsible for validating names it exposes to users)."""
        classes = cfg.get("vessel_classes", {}) or {}
        if name and name in classes:
            return cls._from_profile(classes[name])
        return cls._from_profile(cfg["vessel"])

    @property
    def v_max_kmh(self) -> float:
        """Fastest attainable speed — used by the admissible A* time heuristic."""
        return float(max(self.v_open_kmh, self.v_min_kmh, self.nan_speed_kmh))

    def speed_kmh(self, sic) -> np.ndarray | float:
        """Speed (km/h) at a given SIC. Scalar or array. NaN SIC -> nan_speed_kmh.

        Above hard_avoid_sic the vessel cannot proceed; we return a tiny positive
        speed (impassability is enforced separately by ``navigable``) so callers
        never divide by zero.
        """
        x = np.asarray(sic, float)
        span = max(self.sic_slow - self.sic_free, 1e-6)
        frac = np.clip((x - self.sic_free) / span, 0.0, 1.0)     # 0 open, 1 at sic_slow
        v = self.v_open_kmh + frac * (self.v_min_kmh - self.v_open_kmh)
        v = np.where(x >= self.hard_avoid_sic, self.v_min_kmh * 0.1, v)
        v = np.where(np.isfinite(x), v, self.nan_speed_kmh)
        out = np.clip(v, 1e-3, None)
        return float(out) if np.ndim(sic) == 0 else out

    def navigable(self, sic) -> np.ndarray | bool:
        """True where the vessel can proceed. NaN SIC is navigable-but-cautious
        (True) — unknown ice must not be assumed safe *elsewhere* (risk handles
        that); it is simply not a hard ice wall here."""
        x = np.asarray(sic, float)
        ok = ~(x >= self.hard_avoid_sic)          # NaN >= c is False -> NaN stays navigable
        return bool(ok) if np.ndim(sic) == 0 else ok
