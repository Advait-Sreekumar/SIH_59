"""The three hazard layers. Each is a pure, documented function of its inputs and
returns a ``LayerResult`` (the [0,1] hazard grid + a provenance/confidence tag),
so a cell's value is always traceable to the data and the formula that produced it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from ps59.contracts.state import GridSpec
from ps59.geo import haversine_km


@dataclass
class LayerResult:
    """A hazard layer on the canonical grid, with how much to trust it."""
    name: str
    hazard: np.ndarray                 # (n_lat, n_lon) in [0, 1]
    confidence: np.ndarray             # (n_lat, n_lon) in [0, 1] (per-cell trust)
    provenance: str                    # human-readable source + formula
    valid: np.ndarray = field(default=None)  # (n_lat, n_lon) bool; True where input usable


# --------------------------------------------------------------------------- #
# (1) Iceberg-encounter probability                                            #
# --------------------------------------------------------------------------- #
def _grid_axes(grid: GridSpec) -> Tuple[np.ndarray, np.ndarray]:
    lats = grid.lat_min + grid.step * np.arange(grid.n_lat)
    lons = grid.lon_min + grid.step * np.arange(grid.n_lon)
    return lats, lons


def _cell_of(lat: float, lon: float, grid: GridSpec) -> Tuple[int, int]:
    j = min(max(int(round((lat - grid.lat_min) / grid.step)), 0), grid.n_lat - 1)
    i = int(round(((lon - grid.lon_min) % 360.0) / grid.step)) % grid.n_lon
    return j, i


def _stencil_halfwidth(grid: GridSpec, radius_km: float, lat: float) -> Tuple[int, int]:
    """How many cells around a point can lie within ``radius_km`` (lat/lon half-widths)."""
    km_per_deg_lat = 111.32
    km_per_deg_lon = max(111.32 * np.cos(np.radians(lat)), 1e-3)
    dj = int(np.ceil(radius_km / (km_per_deg_lat * grid.step))) + 1
    di = int(np.ceil(radius_km / (km_per_deg_lon * grid.step))) + 1
    return dj, di


def _berg_stream_seed(base_seed: int, berg_id: str, lead: int) -> int:
    """Deterministic per-(berg, lead) RNG seed, order-independent."""
    import hashlib
    h = hashlib.sha1(f"{base_seed}:{berg_id}:{lead}".encode()).hexdigest()
    return int(h[:8], 16)


def iceberg_encounter_layer(grid: GridSpec, forecasts: List[dict], lead: int,
                            safety_radius_km: float, n_mc: int, base_seed: int,
                            base_confidence: float) -> LayerResult:
    """Per-cell probability that at least one forecast berg is within
    ``safety_radius_km`` at this lead, via seeded Monte-Carlo sampling of each
    berg's calibrated (isotropic conformal sigma) forecast blob.

    ``forecasts`` items: {berg_id, lat, lon, sigma_km}. For lead 0 sigma is ~0 so
    the berg is placed deterministically in its origin cell.
    """
    lats, lons = _grid_axes(grid)
    # per-berg hit probability, combined as P = 1 - prod(1 - p_b)
    log_miss = np.zeros((grid.n_lat, grid.n_lon), float)   # sum log(1 - p_b)
    n_bergs = 0
    for fc in forecasts:
        sig = float(fc.get("sigma_km", 0.0) or 0.0)
        rng = np.random.default_rng(_berg_stream_seed(base_seed, fc["berg_id"], lead))
        if sig <= 1e-6:
            slat = np.array([fc["lat"]]); slon = np.array([fc["lon"]]); n = 1
        else:
            # isotropic Gaussian in local km (east, north) about the forecast point.
            n = n_mc
            e = rng.normal(0.0, sig, n); nth = rng.normal(0.0, sig, n)
            from ps59.geo import destination
            slat, slon = destination(np.full(n, fc["lat"]), np.full(n, fc["lon"]), e, nth)
        counts = np.zeros((grid.n_lat, grid.n_lon), float)
        for k in range(len(slat)):
            j0, i0 = _cell_of(slat[k], slon[k], grid)
            dj, di = _stencil_halfwidth(grid, safety_radius_km, slat[k])
            jj = np.clip(np.arange(j0 - dj, j0 + dj + 1), 0, grid.n_lat - 1)
            ii = (np.arange(i0 - di, i0 + di + 1) % grid.n_lon)
            clat2d, clon2d = np.meshgrid(lats[jj], lons[ii], indexing="ij")
            d = haversine_km(slat[k], slon[k], clat2d, clon2d)
            within = d <= safety_radius_km
            if within.any():
                sub = counts[np.ix_(jj, ii)]
                sub[within] += 1.0          # count this sample once per covered cell
                counts[np.ix_(jj, ii)] = sub
        p_b = np.clip(counts / len(slat), 0.0, 1.0)
        log_miss += np.log1p(-np.clip(p_b, 0.0, 1.0 - 1e-12))
        n_bergs += 1
    hazard = 1.0 - np.exp(log_miss)
    conf = np.full_like(hazard, base_confidence)
    prov = (f"iceberg encounter: MC (n={n_mc}, seed={base_seed}) of CV+ML forecast "
            f"+ cross-conformal isotropic sigma; {n_bergs} bergs; keep-clear "
            f"radius {safety_radius_km:g} km; P=1-prod(1-p_berg)")
    return LayerResult("iceberg_encounter", hazard, conf, prov,
                       valid=np.ones_like(hazard, bool))


# --------------------------------------------------------------------------- #
# (2) Sea-ice hazard                                                           #
# --------------------------------------------------------------------------- #
def sea_ice_hazard(sic: np.ndarray, sic_low: float, sic_high: float) -> np.ndarray:
    """Explicit piecewise-linear hazard from sea-ice concentration.

    0 for SIC <= sic_low (open water), linearly up to 1 at SIC >= sic_high
    (heavy pack that can beset a hull). NaN SIC -> 0 hazard (handled by caller
    via the validity mask). Deliberately simple and documented, not learned.
    """
    x = np.asarray(sic, float)
    h = (x - sic_low) / max(sic_high - sic_low, 1e-6)
    return np.clip(np.nan_to_num(h, nan=0.0), 0.0, 1.0)


def sea_ice_layer(sic: np.ndarray, valid_sic: np.ndarray, sic_low: float,
                  sic_high: float, base_confidence: float,
                  clamped: bool, clamp_penalty: float) -> LayerResult:
    """Sea-ice layer for one lead. ``sic`` is the SIC field at the matching State
    day (clamped to the last available day past the window, with reduced
    confidence). SIT is unavailable (all-NaN) so it is not used."""
    valid = np.asarray(valid_sic, bool) & np.isfinite(np.asarray(sic, float))
    hazard = sea_ice_hazard(sic, sic_low, sic_high)
    hazard = np.where(valid, hazard, 0.0)
    conf = np.where(valid, base_confidence, 0.0)
    if clamped:
        conf = conf * clamp_penalty
    prov = (f"sea-ice: piecewise-linear hazard of NSIDC daily SIC "
            f"(0 at SIC<={sic_low:g}, 1 at SIC>={sic_high:g}); SIT unavailable "
            f"(all-NaN), not used" + ("; lead clamped past State window" if clamped else ""))
    return LayerResult("sea_ice", hazard, conf, prov, valid=valid)


# --------------------------------------------------------------------------- #
# (3) Static grounding / land hazard                                           #
# --------------------------------------------------------------------------- #
def static_hazard(land_mask: np.ndarray, bathymetry_m: np.ndarray,
                  shallow_water_m: float, deep_water_m: float) -> np.ndarray:
    """Land/ice-shelf = 1 (impassable). Over water, shallow-water grounding hazard
    ramps from 0 at depth >= deep_water_m to 1 at depth <= shallow_water_m.

    ``bathymetry_m`` is elevation (negative = water depth). depth = -bathymetry.
    """
    land = np.asarray(land_mask).astype(bool) | (np.asarray(bathymetry_m, float) >= 0.0)
    depth = -np.asarray(bathymetry_m, float)          # metres of water (>=0 over ocean)
    ramp = (deep_water_m - depth) / max(deep_water_m - shallow_water_m, 1e-6)
    ramp = np.clip(ramp, 0.0, 1.0)                    # 1 shallow, 0 deep
    hazard = np.where(land, 1.0, ramp)
    return np.clip(np.nan_to_num(hazard, nan=1.0), 0.0, 1.0)


def static_layer(land_mask: np.ndarray, bathymetry_m: np.ndarray,
                 shallow_water_m: float, deep_water_m: float,
                 base_confidence: float) -> LayerResult:
    hazard = static_hazard(land_mask, bathymetry_m, shallow_water_m, deep_water_m)
    valid = np.isfinite(np.asarray(bathymetry_m, float))
    conf = np.where(valid, base_confidence, 0.0)
    prov = (f"static: land/ice-shelf=1; shallow-water grounding ramp "
            f"(1 at depth<={shallow_water_m:g} m, 0 at depth>={deep_water_m:g} m) "
            f"from BEDMAP3 bathymetry")
    return LayerResult("static", hazard, conf, prov, valid=valid)
