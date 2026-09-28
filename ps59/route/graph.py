"""16-connected geodesic grid graph over the canonical 0.25-deg grid.

Nodes are ocean cells; land / ice-shelf cells (static hazard == 1) are removed so
no route crosses them. Connectivity is 16-way — the 8 king moves plus the 8
"knight" moves (+/-1,+/-2)/(+/-2,+/-1) — which roughly halves the angular
discretisation error of pure 8-connectivity, so a graph path length tracks the
true geodesic to a few percent (unit-tested). Every edge weight is a WGS84
geodesic distance in km (never degrees); longitude wraps at +/-180, latitude does
not. Time-dependent risk and vessel speed are applied by the planner per edge,
not baked into the graph, so one graph serves all three planners.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np

from ps59.contracts.state import GridSpec
from ps59.geo import geodesic_km

# 8 king + 8 knight moves.
_OFFSETS: List[Tuple[int, int]] = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
    (-1, -2), (-1, 2), (1, -2), (1, 2),
    (-2, -1), (-2, 1), (2, -1), (2, 1),
]


@dataclass
class GridGraph:
    grid: GridSpec
    blocked: np.ndarray                    # bool (ny,nx): True where impassable
    edge_km: np.ndarray                    # (ny, 16): geodesic km for each offset from row j
    offsets: List[Tuple[int, int]]
    wrap_lon: bool = True                  # wrap at +/-180 only on a global-width grid

    @classmethod
    def build(cls, grid: GridSpec, static_hazard: np.ndarray,
              window: Tuple[float, float, float, float] | None = None) -> "GridGraph":
        """``static_hazard`` == 1 marks land/ice-shelf (impassable). ``window`` =
        (lat_lo, lat_hi, lon_lo, lon_hi) restricts the searchable region (cells
        outside are blocked) to keep A* fast for a regional voyage."""
        ny, nx = grid.shape
        blocked = np.asarray(static_hazard, float) >= 1.0
        blocked = blocked | ~np.isfinite(np.asarray(static_hazard, float))
        if window is not None:
            lat_lo, lat_hi, lon_lo, lon_hi = window
            lats = grid.lat_min + grid.step * np.arange(ny)
            lons = grid.lon_min + grid.step * np.arange(nx)
            in_lat = (lats >= lat_lo) & (lats <= lat_hi)
            in_lon = (lons >= lon_lo) & (lons <= lon_hi)
            mask = np.ones((ny, nx), bool)
            mask[np.ix_(in_lat, in_lon)] = False
            blocked = blocked | mask

        # Per-row edge lengths: distance from (j,i) to (j+dj, i+di) is independent
        # of i (uniform longitude spacing), so precompute one column per offset.
        edge_km = np.zeros((ny, len(_OFFSETS)), float)
        lat0 = grid.lat_min + grid.step * np.arange(ny)
        for k, (dj, di) in enumerate(_OFFSETS):
            j2 = np.clip(np.arange(ny) + dj, 0, ny - 1)
            lat_a = lat0
            lat_b = grid.lat_min + grid.step * j2
            edge_km[:, k] = geodesic_km(lat_a, 0.0, lat_b, di * grid.step)
        # Only wrap longitude when the grid spans the full 360 deg (the canonical
        # 1440-cell grid). A regional/synthetic grid must NOT wrap, or the two lon
        # edges would be falsely adjacent.
        wrap_lon = abs(nx * grid.step - 360.0) < grid.step
        return cls(grid=grid, blocked=blocked, edge_km=edge_km,
                   offsets=list(_OFFSETS), wrap_lon=wrap_lon)

    def is_blocked(self, j: int, i: int) -> bool:
        return bool(self.blocked[j, i])

    def neighbors(self, j: int, i: int) -> Iterator[Tuple[int, int, float]]:
        """Yield (nj, ni, edge_km) for passable 16-neighbours (longitude wraps only
        on a global-width grid)."""
        ny, nx = self.grid.shape
        for k, (dj, di) in enumerate(self.offsets):
            nj = j + dj
            if nj < 0 or nj >= ny:
                continue
            ni = i + di
            if self.wrap_lon:
                ni %= nx
            elif ni < 0 or ni >= nx:
                continue
            if self.blocked[nj, ni]:
                continue
            yield nj, ni, float(self.edge_km[j, k])

    def nearest_navigable(self, j: int, i: int, max_ring: int = 8) -> Tuple[int, int] | None:
        """Nearest non-blocked cell to (j,i) within ``max_ring`` cells (used to snap
        a start/goal that lands on land/ice-shelf). None if none found."""
        ny, nx = self.grid.shape

        def _norm(ni: int) -> int | None:
            if self.wrap_lon:
                return ni % nx
            return ni if 0 <= ni < nx else None

        i0 = _norm(i)
        if i0 is not None and 0 <= j < ny and not self.blocked[j, i0]:
            return j, i0
        for r in range(1, max_ring + 1):
            best = None; best_d = None
            for dj in range(-r, r + 1):
                for di in range(-r, r + 1):
                    if max(abs(dj), abs(di)) != r:
                        continue
                    nj = j + dj
                    ni = _norm(i + di)
                    if ni is None or not (0 <= nj < ny):
                        continue
                    if not self.blocked[nj, ni]:
                        d = dj * dj + di * di
                        if best_d is None or d < best_d:
                            best_d, best = d, (nj, ni)
            if best is not None:
                return best
        return None
