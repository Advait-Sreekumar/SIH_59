"""Time-dependent, explainable risk (and SIC) lookup over the M4 lead-indexed maps.

The M4 driver writes one risk map per forecast lead (0,1,2,3,5,7 d). A moving
ship reaches a cell at some ETA; ``RiskField`` selects/interpolates the
lead-indexed maps by that ETA so the risk a route sees is time-dependent. Beyond
the longest lead the last map is held and the lookup is flagged ``extrapolated``.
NaN cells are returned as an elevated ``nan_risk`` (never as safe). Every value
stays traceable: ``explain_at`` rebuilds the RiskMap at the governing lead and
returns the same per-layer weighted contributions RiskMap.explain() gives.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

from ps59.contracts.risk import RiskMap
from ps59.contracts.state import GridSpec


@dataclass
class RiskField:
    grid: GridSpec
    leads: List[int]                       # sorted, e.g. [0,1,2,3,5,7]
    risk_by_lead: Dict[int, np.ndarray]    # total risk [0,1] per lead
    sic_by_lead: Dict[int, np.ndarray]     # SIC (may hold NaN) per lead
    conf_by_lead: Dict[int, np.ndarray]    # provenance-aware confidence per lead
    layer_stacks: Dict[int, np.ndarray]    # (n_layers, ny, nx) per lead
    layer_names: List[str]
    weights: Dict[str, float]
    static_hazard: np.ndarray              # land/ice-shelf=1, grounding ramp
    land_mask: np.ndarray                  # {0,1}
    t0: datetime
    nan_risk: float = 0.80

    # --------------------------------------------------------------------- #
    def cell_of(self, lat: float, lon: float) -> Tuple[int, int]:
        g = self.grid
        j = min(max(int(round((lat - g.lat_min) / g.step)), 0), g.n_lat - 1)
        i = int(round(((lon - g.lon_min) % 360.0) / g.step)) % g.n_lon
        return j, i

    def latlon_of(self, j: int, i: int) -> Tuple[float, float]:
        g = self.grid
        lat = g.lat_min + g.step * j
        lon = g.lon_min + g.step * i
        return lat, ((lon + 180.0) % 360.0) - 180.0

    def _bracket(self, eta_h: float) -> Tuple[int, int, float, bool]:
        """Return (lead_lo, lead_hi, frac, extrapolated) for an ETA in hours."""
        lead = max(0.0, float(eta_h) / 24.0)
        lo = self.leads[0]
        if lead <= lo:
            return lo, lo, 0.0, False
        if lead >= self.leads[-1]:
            return self.leads[-1], self.leads[-1], 0.0, True   # hold last map, flag
        for a, b in zip(self.leads[:-1], self.leads[1:]):
            if a <= lead <= b:
                frac = (lead - a) / (b - a) if b > a else 0.0
                return a, b, frac, False
        return self.leads[-1], self.leads[-1], 0.0, True

    def risk_at(self, j: int, i: int, eta_h: float) -> Tuple[float, bool]:
        """Time-dependent total risk at a cell, with an ``uncertain`` flag (NaN or
        beyond the last modelled lead)."""
        a, b, frac, extrap = self._bracket(eta_h)
        ra = self.risk_by_lead[a][j, i]
        rb = self.risk_by_lead[b][j, i]
        if not np.isfinite(ra) or not np.isfinite(rb):
            return float(self.nan_risk), True
        return float(ra + frac * (rb - ra)), extrap

    def sic_at(self, j: int, i: int, eta_h: float) -> float:
        """Time-dependent SIC at a cell (NaN preserved so the speed model flags it)."""
        a, b, frac, _ = self._bracket(eta_h)
        sa = self.sic_by_lead[a][j, i]
        sb = self.sic_by_lead[b][j, i]
        if not np.isfinite(sa) or not np.isfinite(sb):
            return float("nan")
        return float(sa + frac * (sb - sa))

    def _riskmap_at_lead(self, lead: int) -> RiskMap:
        stack = self.layer_stacks[lead]
        return RiskMap(time=self.t0, grid=self.grid, total_risk=self.risk_by_lead[lead],
                       layers={n: stack[k] for k, n in enumerate(self.layer_names)},
                       weights=self.weights, lead_time_h=float(lead) * 24.0,
                       provenance={"note": f"lead {lead} d map"})

    def explain_at(self, lat: float, lon: float, eta_h: float) -> Dict:
        """Data-generated per-layer contributions at (lat,lon), governed by the
        lead nearest the ETA. Sums to total (up to clipping) — traceable, no
        hard-coded text."""
        a, b, frac, extrap = self._bracket(eta_h)
        lead = a if frac < 0.5 else b
        ex = self._riskmap_at_lead(lead).explain(lat, lon)
        dom = max((k for k in ex if k != "total"), key=lambda k: ex[k], default=None)
        return {"lead_days": lead, "eta_h": float(eta_h), "extrapolated": extrap,
                "dominant": dom, "contributions": ex}

    def recombine(self, weight_overrides: Dict[str, float]) -> "RiskField":
        """A copy with total risk recomputed from the stored layer stacks under
        perturbed weights (for +/-20% sensitivity). Confidence/SIC unchanged."""
        w = dict(self.weights); w.update(weight_overrides)
        new_risk = {}
        for Ld in self.leads:
            stack = self.layer_stacks[Ld]
            contrib = np.stack([w.get(n, 0.0) * stack[k]
                                for k, n in enumerate(self.layer_names)], axis=0)
            new_risk[Ld] = np.clip(contrib.sum(axis=0), 0.0, 1.0)
        return RiskField(self.grid, self.leads, new_risk, self.sic_by_lead,
                         self.conf_by_lead, self.layer_stacks, self.layer_names, w,
                         self.static_hazard, self.land_mask, self.t0, self.nan_risk)
