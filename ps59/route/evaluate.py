"""Monte-Carlo sampled iceberg-world evaluation of routes.

The encounter risk layer is generative: each berg has a CV+ML forecast position
and a calibrated isotropic sigma per lead (persisted in
artifacts/risk/forecast_bergs.json). We draw ``n_worlds`` seeded worlds; in each,
every berg is sampled from its Gaussian blob at each lead. A route "encounters" a
berg in a world if any of its waypoints comes within ``safety_radius_km`` of that
berg's sampled position at the lead matching the ship's ETA there.

Two routes (e.g. shortest vs recommended) are scored on the SAME worlds (same
seeds), so the benefit is a paired comparison. CIs come from bootstrapping worlds.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from ps59.geo import destination, geodesic_km


def _nearest_lead(eta_h: float, leads: List[int]) -> int:
    d = eta_h / 24.0
    return min(leads, key=lambda L: abs(L - d))


def _sample_world(bergs_by_lead: Dict[int, List[dict]], rng: np.random.Generator
                  ) -> Dict[int, List[Tuple[str, float, float]]]:
    """One world: sample each berg's position at each lead from its blob."""
    out: Dict[int, List[Tuple[str, float, float]]] = {}
    for lead, items in bergs_by_lead.items():
        pts = []
        for b in items:
            sig = float(b["sigma_km"])
            if sig <= 1e-6:
                lat, lon = float(b["fc_lat"]), float(b["fc_lon"])
            else:
                e = rng.normal(0.0, sig); n = rng.normal(0.0, sig)
                lat, lon = destination(float(b["fc_lat"]), float(b["fc_lon"]), e, n)
            pts.append((b["berg_id"], float(lat), float(lon)))
        out[lead] = pts
    return out


def _route_encounters(world: Dict[int, List[Tuple[str, float, float]]],
                      waypoints: List[dict], leads: List[int],
                      radius_km: float) -> int:
    """Number of distinct bergs the route comes within radius of (lead-matched)."""
    min_d: Dict[str, float] = defaultdict(lambda: np.inf)
    for wp in waypoints:
        L = _nearest_lead(wp["eta_h"], leads)
        for berg_id, blat, blon in world.get(L, []):
            d = geodesic_km(wp["lat"], wp["lon"], blat, blon)
            if d < min_d[berg_id]:
                min_d[berg_id] = d
    return int(sum(1 for d in min_d.values() if d <= radius_km))


def evaluate_routes(forecast_bergs: List[dict], routes: Dict[str, List[dict]],
                    n_worlds: int, seed: int, radius_km: float) -> dict:
    """Score each named route's per-world encounters on shared sampled worlds.

    ``routes`` maps a name -> that route's waypoint list. Returns per-route
    expected encounters, P(>=1 encounter), route confidence, and (for pairs) the
    bootstrap CI of the encounter-probability reduction vs the 'shortest' route.
    """
    bergs_by_lead: Dict[int, List[dict]] = defaultdict(list)
    for b in forecast_bergs:
        bergs_by_lead[int(b["lead_days"])].append(b)
    leads = sorted(bergs_by_lead)

    names = list(routes)
    n_enc = {nm: np.zeros(n_worlds, int) for nm in names}
    for w in range(n_worlds):
        rng = np.random.default_rng(seed + w)
        world = _sample_world(bergs_by_lead, rng)
        for nm in names:
            n_enc[nm][w] = _route_encounters(world, routes[nm], leads, radius_km)

    boot_rng = np.random.default_rng(seed)
    idx = boot_rng.integers(0, n_worlds, size=(1000, n_worlds))
    out: Dict[str, dict] = {}
    for nm in names:
        arr = n_enc[nm]
        hit = (arr >= 1).astype(float)
        p_boot = hit[idx].mean(axis=1)
        out[nm] = {
            "expected_encounters": float(arr.mean()),
            "p_at_least_one": float(hit.mean()),
            "p_ci": [float(np.percentile(p_boot, 2.5)), float(np.percentile(p_boot, 97.5))],
            "route_confidence": float(1.0 - hit.mean()),
        }
    result = {"n_worlds": n_worlds, "seed": seed, "radius_km": radius_km,
              "leads": leads, "per_route": out}
    # paired benefit vs 'shortest' if present
    if "shortest" in names:
        base = (n_enc["shortest"] >= 1).astype(float)
        for nm in names:
            if nm == "shortest":
                continue
            other = (n_enc[nm] >= 1).astype(float)
            diff = base[idx].mean(axis=1) - other[idx].mean(axis=1)
            out[nm]["p_reduction_vs_shortest"] = float(base.mean() - other.mean())
            out[nm]["p_reduction_ci"] = [float(np.percentile(diff, 2.5)),
                                         float(np.percentile(diff, 97.5))]
    return result
