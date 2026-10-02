# Simulated Autopilot Waypoint Export Format

The PS59 demo can download the **recommended route already computed in the offline demo bundle** as JSON. It is a generic waypoint interchange illustration, not a proprietary vessel protocol.

> **For demonstration only — illustrates how route output could integrate with a vessel's navigation system. Not connected to, tested with, or validated against any real vessel's systems. Not for operational use.**

## Envelope

```json
{
  "schema": "ps59-vessel-waypoint-export/1",
  "scenario_id": "string",
  "route_variant": "recommended",
  "origin_time": "ISO-8601 UTC timestamp",
  "vessel_class": "model assumption label",
  "waypoints": []
}
```

`route_variant` is always `recommended` in the downloaded UI export. The route comes directly from the cached `RouteRecommendation`; no waypoints are invented or interpolated for export.

## Waypoint fields

| Field | Type / units | Meaning |
| --- | --- | --- |
| `sequence` | integer, 1-based | Waypoint order along the computed route. |
| `latitude_wgs84_deg` | decimal degrees, WGS84 / EPSG:4326 | Latitude of the planner waypoint. |
| `longitude_wgs84_deg` | decimal degrees, WGS84 / EPSG:4326 | Longitude of the planner waypoint. |
| `planned_heading_true_deg` | degrees true, 0–360 | Great-circle initial bearing from this waypoint to the next. `null` at the final waypoint. |
| `planned_speed_kmh` | km/h | Segment distance divided by the route planner's existing ETA increment. `null` at the final waypoint. |
| `eta_utc` | ISO-8601 UTC timestamp | Cached route ETA at this waypoint. |
| `eta_hours_from_origin` | hours | Cached route ETA relative to the scenario origin time. |
| `risk_map_lead_days` | days | Available forecast lead nearest to the waypoint ETA. |
| `local_risk` | 0–1 | Quantised cached total-risk-map value at the waypoint and selected lead. |
| `local_confidence` | 0–1 | Quantised cached confidence-map value at the waypoint and selected lead. |

This is strategic decision-support output on a 0.25° grid. Converting it to a real vessel-specific navigation or autopilot format, validating it for operational navigation, and integrating it with vessel controls are explicitly outside PS59's scope.
