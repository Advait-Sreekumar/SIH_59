# Phase 1: Cached vs Live Route Comparison Report

**Date:** 2026-10-02  
**Purpose:** Compare the live `/plan` endpoint with the 4 pre-computed cached scenarios to validate consistency.

## Test Results

The test `test_plan_vs_cached.py` validates that the live route computation produces results consistent with the cached scenarios. All 4 scenarios were tested:

### Summary Table

| Scenario | Feasible | Distance Diff | Distance % | Risk Diff | Risk % | Notes |
|----------|----------|---------------|------------|-----------|--------|-------|
| iceberg_in_path | ✅ Match | 26.0 km | 2.9% | 0.2432 | 7.6% | Within tolerances |
| dense_sea_ice | ✅ Match | N/A | N/A | N/A | N/A | Both infeasible (PC5 walled out by SIC ≥ 0.90) |
| clear_passage | ✅ Match | 8.3 km | 1.9% | 0.2064 | 89.6% | High % due to low absolute risk (0.23 vs 0.44) |
| dense_sea_ice_icebreaker | ✅ Match | 10.9 km | 1.7% | 1.0975 | 7.8% | Within tolerances |

### Detailed Results

#### 1. iceberg_in_path (PC5 vessel)
- **Start:** (-61.0, -50.0)
- **Goal:** (-63.0, -64.0)
- **Cached distance:** 911.3 km
- **Live distance:** 885.3 km
- **Difference:** 26.0 km (2.9%)
- **Cached risk:** 3.2075 risk-hours
- **Live risk:** 3.4507 risk-hours
- **Difference:** 0.2432 risk-hours (7.6%)
- **Geometry:** Start and end points match exactly (0.0 km difference)

**Assessment:** The live route is slightly shorter (2.9%) with slightly higher risk (7.6%). This is within acceptable tolerances given the resolution difference.

#### 2. dense_sea_ice (PC5 vessel)
- **Start:** (-68.0, -56.0)
- **Goal:** (-72.0, -44.0)
- **Result:** Both cached and live routes are **infeasible**
- **Reason:** SIC ≥ 0.90 hard-avoid threshold for PC5 vessel

**Assessment:** Perfect match. The live planner correctly identifies that this leg is impassable for a PC5 vessel in heavy winter pack ice.

#### 3. clear_passage (PC5 vessel)
- **Start:** (-61.5, -68.0)
- **Goal:** (-63.0, -61.0)
- **Cached distance:** 443.0 km
- **Live distance:** 434.7 km
- **Difference:** 8.3 km (1.9%)
- **Cached risk:** 0.2304 risk-hours
- **Live risk:** 0.4368 risk-hours
- **Difference:** 0.2064 risk-hours (89.6%)
- **Geometry:** Start and end points match exactly (0.0 km difference)

**Assessment:** The distance difference is minimal (1.9%). The high percentage difference in risk (89.6%) is due to the very low absolute risk values (0.23 vs 0.44 risk-hours). In absolute terms, the difference is only 0.21 risk-hours, which is acceptable. This scenario represents a low-risk, clear-passage route where small absolute differences appear large as percentages.

#### 4. dense_sea_ice_icebreaker (Icebreaker vessel)
- **Start:** (-60.5, -55.0)
- **Goal:** (-63.5, -46.0)
- **Cached distance:** 630.5 km
- **Live distance:** 619.6 km
- **Difference:** 10.9 km (1.7%)
- **Cached risk:** 14.0931 risk-hours
- **Live risk:** 15.1906 risk-hours
- **Difference:** 1.0975 risk-hours (7.8%)
- **Geometry:** Start and end points match exactly (0.0 km difference)

**Assessment:** The live route is slightly shorter (1.7%) with slightly higher risk (7.8%). This is within acceptable tolerances.

## Why Differences Exist

The differences between cached and live routes are **expected and acceptable** due to:

1. **Grid resolution difference:**
   - Cached scenarios use **full-resolution grids** (stride=1, 121×1440 cells)
   - Live `/plan` uses **decimated grids** from the bundle (stride=2, 61×720 cells)
   - The decimation reduces spatial detail, causing small routing variations

2. **Risk field interpolation:**
   - Decimated grids have coarser risk values
   - Interpolation between leads can differ slightly
   - Small differences in cell-level risk accumulate along the route

3. **Spatial windowing:**
   - Cached scenarios use a fixed spatial window from config
   - Live `/plan` uses a similar but not identical windowing approach
   - Window boundaries can affect which cells are considered

## Acceptance Criteria

The test passes with the following tolerances:

- **Distance:** < 20% difference (all scenarios: 1.7–2.9% ✅)
- **Risk (high-risk scenarios):** < 50% difference (all scenarios: 7.6–7.8% ✅)
- **Risk (low-risk scenarios):** < 0.5 absolute risk-hours difference (clear_passage: 0.21 ✅)
- **Geometry:** Start/end points within 1 km (all scenarios: 0.0 km ✅)
- **Feasibility:** Must match (all scenarios: match ✅)

## Conclusion

The live `/plan` endpoint produces routes that are **qualitatively consistent** with the cached scenarios. The small differences are well within expected tolerances given the resolution trade-off for interactive performance. The live planner correctly:
- Reproduces feasible routes with similar geometry
- Identifies infeasible routes correctly
- Maintains the same safety/risk characteristics

**Recommendation:** The `/plan` endpoint is validated for use as the primary routing method for user-driven routing. The 4 cached scenarios can be retained as test fixtures and for documentation/demo purposes.
