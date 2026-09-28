"""Transparent layer combination -> RiskMap contract.

The combination rule is a plain weighted sum (weights from config/risk.yaml):

    total_risk(cell) = clip( sum_k  weight_k * layer_k(cell),  0, 1 )

which is exactly what ``RiskMap.explain(lat, lon)`` reconstructs. We also derive,
per cell, the dominant contributing layer and a provenance-aware confidence, and
carry them alongside the contract for the report and the router.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

from ps59.contracts.risk import RiskMap
from ps59.contracts.state import GridSpec
from ps59.risk.layers import LayerResult


def combine_layers(layers: List[LayerResult], weights: Dict[str, float]
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (total_risk, dominant_layer_idx, confidence) on the grid.

    total_risk = clip(sum_k w_k * hazard_k, 0, 1).
    dominant_layer_idx[j,i] = argmax_k (w_k * hazard_k) — the biggest contributor.
    confidence[j,i] = confidence of that dominant layer (0 if it contributes 0).
    """
    contribs = np.stack([weights.get(l.name, 0.0) * l.hazard for l in layers], axis=0)
    total = np.clip(contribs.sum(axis=0), 0.0, 1.0)
    dom = np.argmax(contribs, axis=0)
    conf_stack = np.stack([l.confidence for l in layers], axis=0)
    j, i = np.indices(dom.shape)
    confidence = conf_stack[dom, j, i]
    # where every layer contributes ~0, confidence is meaningless -> 0
    confidence = np.where(contribs.max(axis=0) > 1e-9, confidence, 0.0)
    return total, dom.astype(np.int16), confidence


def build_risk_map(time: datetime, grid: GridSpec, layers: List[LayerResult],
                   weights: Dict[str, float], lead_days: float,
                   extra_provenance: Dict[str, str] | None = None) -> RiskMap:
    """Assemble the frozen RiskMap contract from the combined layers."""
    total, _, _ = combine_layers(layers, weights)
    prov = {l.name: l.provenance for l in layers}
    prov["combination"] = ("weighted_sum: total = clip(sum_k w_k * layer_k, 0, 1); "
                           "see RiskMap.explain()")
    if extra_provenance:
        prov.update(extra_provenance)
    return RiskMap(
        time=time, grid=grid,
        total_risk=total,
        layers={l.name: l.hazard for l in layers},
        weights={l.name: float(weights.get(l.name, 0.0)) for l in layers},
        lead_time_h=float(lead_days) * 24.0,
        provenance=prov,
    )


def layer_index_names(layers: List[LayerResult]) -> List[str]:
    """Names in the same order combine_layers stacks them (for dominant-idx lookup)."""
    return [l.name for l in layers]
