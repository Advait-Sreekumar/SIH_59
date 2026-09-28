"""Map residual-model outputs + conformal uncertainty onto the IcebergForecast
contract, so downstream (risk, routing, dashboard) consumes one frozen schema.

The conformal model produces an *isotropic* radial radius per lead, so we report
sigma_km directly and set sigma_along_km = sigma_cross_km = sigma_km. Decomposing
into a genuine along/cross ellipse is future work (see FUTURE_WORK.md).
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List

from ps59.contracts.forecast import IcebergForecast, TrajectoryPoint


def to_forecast(iceberg_id: str, origin_time, origin_lat: float, origin_lon: float,
                per_lead: List[dict], size_km2=None,
                model_name: str = "cv+ml",
                sigma_by_lead: Dict[int, float] | None = None) -> IcebergForecast:
    """Build an IcebergForecast from per-lead predictions.

    ``per_lead`` items: {lead_days, time, lat, lon, sigma_km?}. A per-lead sigma
    can instead be supplied via ``sigma_by_lead`` (lead_days -> 1-sigma radius km).
    """
    pts = []
    for row in sorted(per_lead, key=lambda r: r["lead_days"]):
        L = int(row["lead_days"])
        sig = row.get("sigma_km")
        if sig is None and sigma_by_lead is not None:
            sig = sigma_by_lead.get(L, 0.0)
        sig = float(sig if sig is not None else 0.0)
        pts.append(TrajectoryPoint(
            lead_time_h=L * 24.0,
            time=row["time"] if isinstance(row["time"], datetime) else row["time"],
            lat=float(row["lat"]), lon=float(row["lon"]),
            sigma_along_km=sig, sigma_cross_km=sig, sigma_km=sig))
    return IcebergForecast(
        iceberg_id=str(iceberg_id), origin_time=origin_time,
        origin_lat=float(origin_lat), origin_lon=float(origin_lon),
        size_km2=(None if size_km2 is None else float(size_km2)),
        model_name=model_name, track=pts, uncertainty_method="conformal")
