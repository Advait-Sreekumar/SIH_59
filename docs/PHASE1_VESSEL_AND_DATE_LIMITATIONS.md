# Phase 1: Vessel Class and Departure Date Support

## Vessel Class Support

**Status:** ✅ **Fully Supported**

The `/plan` endpoint already supports user selection of vessel class via the `vessel_class` parameter in the request body.

### Supported Vessel Classes

The system includes two pre-configured vessel class profiles (defined in `config/route.yaml`):

1. **PC5 ice-strengthened research/supply vessel (ASSUMPTION)**
   - Class ID: `pc5` or full name
   - Open water speed: 25.9 km/h (~14.0 kn)
   - Minimum speed: 3.7 km/h (~2.0 kn)
   - SIC free threshold: 0.15 (full speed below this)
   - SIC slow threshold: 0.80 (minimum speed at this)
   - Hard-avoid SIC: 0.90 (impassable above this)
   - NaN SIC speed: 3.7 km/h (cautious)
   - **Use case:** Standard Antarctic research/supply vessel

2. **Polar-icebreaker class ~PC3 (ASSUMPTION)**
   - Class ID: `icebreaker` or full name
   - Open water speed: 29.6 km/h (~16.0 kn)
   - Minimum speed: 5.6 km/h (~3.0 kn)
   - SIC free threshold: 0.30 (holds full speed through thicker marginal ice)
   - SIC slow threshold: 0.95 (only near-solid pack drops to minimum)
   - Hard-avoid SIC: 0.99 (forces pack up to ~solid)
   - NaN SIC speed: 5.6 km/h (cautious)
   - **Use case:** Heavy icebreaker capable of forcing through dense pack

### API Usage

```json
POST /plan
{
  "start": {"lat": -61.0, "lon": -50.0},
  "goal": {"lat": -63.0, "lon": -64.0},
  "vessel_class": "PC5 ice-strengthened research/supply vessel (ASSUMPTION)"
}
```

The `vessel_class` field must match exactly one of the configured class names. The system will return a 422 error if an unknown class is provided.

### Vessel Class Impact

The vessel class affects:
- **Feasibility:** Whether a route is possible (hard-avoid SIC threshold)
- **Speed:** How fast the vessel can travel through different sea ice concentrations
- **Route selection:** The risk-aware planner may choose different corridors based on ice tolerance
- **Risk exposure:** Time spent in high-risk areas depends on speed

### What's Missing

- **Custom vessel profiles:** Users cannot define their own vessel speed curves
- **Additional vessel classes:** Only two classes are pre-configured
- **Vessel-specific risk weights:** All vessels use the same risk layer weights

## Departure Date Support

**Status:** ❌ **NOT Supported**

The system does **not** support user-specified departure dates. All routing is based on a fixed origin time.

### Current Behavior

- **Fixed origin time:** `t0 = 2020-07-01` (hardcoded in the demo bundle)
- **Time-indexed risk maps:** Risk fields are indexed by lead days (0, 1, 2, 3, 5, 7 days from t0)
- **No seasonal variation:** The system uses a snapshot of conditions from July 2020
- **No real-time data:** Sea ice, iceberg forecasts, and other inputs are static

### Why This Limitation Exists

1. **Demo constraints:** The system is designed as an offline demo with a 1.57 MB bundle
2. **Data availability:** Real-time Antarctic data is limited and requires network access
3. **Model scope:** The ML model is trained on 2020-2023 data, not operational forecasting
4. **Computation:** Regenerating risk maps for arbitrary dates would require full pipeline rebuild

### Implications for Users

- All routes assume the same environmental conditions (July 2020 winter)
- Seasonal ice conditions are not represented (e.g., summer vs winter ice extent)
- Long-term forecasts beyond 7 days are not available
- The system is for **strategic planning** and **demonstration**, not operational navigation

### What Would Be Needed for Date Support

To support user-specified departure dates, the following would be required:

1. **Real-time data feeds:**
   - Daily NSIDC SIC updates
   - Live iceberg tracking (BYU or equivalent)
   - Current meteorological data (ERA5 winds, etc.)

2. **Pipeline modification:**
   - On-demand State construction for arbitrary dates
   - Real-time ML inference (not pre-computed)
   - Dynamic risk map generation
   - Much larger bundle sizes or network access

3. **Model retraining:**
   - Continuous model updates with new data
   - Validation against real-time conditions
   - Uncertainty calibration for operational use

### Documentation Requirements

When exposing the UI for route planning, the following must be clearly documented:

- **Fixed date assumption:** "All routes assume conditions from July 2020 (Southern Ocean winter)"
- **Strategic use only:** "This is for strategic corridor planning, not operational navigation"
- **No seasonal variation:** "Summer vs winter ice conditions are not represented"
- **7-day forecast window:** "Risk maps cover 0-7 days from origin; longer voyages extrapolate"

### Future Scope

If departure date support is added in the future, it would require:

- **Phase 4 work:** Offline mode would need to cache multiple seasonal snapshots
- **API changes:** Add `departure_date` parameter to `/plan` endpoint
- **UI changes:** Date picker with validation (no dates outside data range)
- **Backend changes:** On-demand risk map generation or seasonal bundle selection
- **Testing:** Validation against historical conditions for each season

## Summary

| Feature | Status | Notes |
|---------|--------|-------|
| Vessel class selection | ✅ Supported | 2 pre-configured classes (PC5, icebreaker) |
| Custom vessel profiles | ❌ Not supported | Would require UI for speed curve configuration |
| Departure date selection | ❌ Not supported | Fixed to t0 = 2020-07-01 |
| Seasonal conditions | ❌ Not supported | Uses July 2020 winter snapshot only |
| Real-time data | ❌ Not supported | All data is static in the bundle |

The vessel class feature is ready for Phase 1 UI integration. The departure date limitation must be clearly documented in the UI and is out of scope for Phase 1.
