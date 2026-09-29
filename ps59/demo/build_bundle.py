"""Build the compact OFFLINE demo bundle from cached artifacts.

`python -m ps59.demo.build_bundle` reads `artifacts/{route,risk,state}/` and writes
a small, self-contained `demo_bundle/` that the API serves without the network or
the multi-GB `data/` folder. Grids are quantised to uint8 (risk/confidence/SIC 0..1
-> 0..255; dominant-layer index as-is) and base64-packed in JSON so the browser can
decode them with no map-tile server. Nothing is hand-entered: every number is read
back from the artifacts. Target size: well under 50 MB (measured at the end).
"""
from __future__ import annotations

import base64
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts"
BUNDLE = REPO / "demo_bundle"
LEADS = [0, 1, 2, 3, 5, 7]


def _b64_u8(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def _quant01(a: np.ndarray) -> np.ndarray:
    """Quantise a [0,1] field to uint8; NaN -> 255 sentinel handled by a mask array."""
    a = np.asarray(a, dtype=np.float64)
    out = np.clip(np.round(np.where(np.isfinite(a), a, 0.0) * 254.0), 0, 254).astype(np.uint8)
    out[~np.isfinite(a)] = 255  # 255 == "no data"; frontend treats as unknown, not 0
    return out


def _latest_state() -> Path:
    cands = sorted((ART / "state").glob("state_*.nc"))
    if not cands:
        raise FileNotFoundError("no artifacts/state/state_*.nc — run `make build-state` first")
    return cands[-1]


def _write(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    return path.stat().st_size


def _grid_meta(npz) -> dict:
    # The risk maps are on the canonical State grid (121 x 1440, EPSG:4326).
    total0 = npz["total_0"]
    n_lat, n_lon = total0.shape
    return {"n_lat": int(n_lat), "n_lon": int(n_lon), "lat_min": -90.0, "lat_max": -60.0,
            "lon_min": -180.0, "step": 0.25}


def _stride_for(n_lon: int, max_lon: int = 720) -> int:
    return max(1, int(np.ceil(n_lon / max_lon)))


def build(bundle_dir: Path = BUNDLE) -> dict:
    """Assemble the bundle; return a manifest dict (also written to disk)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    route_run = json.loads((ART / "route" / "run.json").read_text())
    risk_run = json.loads((ART / "risk" / "run.json").read_text())
    recs = json.loads((ART / "route" / "route_recs.json").read_text())
    bergs = json.loads((ART / "risk" / "forecast_bergs.json").read_text())

    sizes: dict[str, int] = {}

    # 1. Scenarios + planner config (display fields only; drops bulky pareto internals
    #    we don't render, keeps what the UI + metrics table need).
    scen_out = []
    for s in route_run["scenarios"]:
        keep = {k: s.get(k) for k in (
            "id", "description", "vessel_class", "feasible", "failure",
            "start_latlon", "goal_latlon", "recommended_lambda",
            "risk_reduction_pct", "distance_overhead_pct", "added_time_h",
            "added_distance_km", "shortest", "recommended", "fastest",
            "mc_eval", "explanation", "sensitivity", "pc5_contrast")}
        scen_out.append(keep)
    sizes["scenarios.json"] = _write(bundle_dir / "scenarios.json", {
        "scenarios": scen_out,
        "vessel": route_run["vessel"],
        "vessel_classes": route_run.get("vessel_classes", {}),
        "cost": route_run["cost"],
        "recommended_rule": route_run["recommended_rule"],
        "evaluation": route_run["evaluation"],
        "weights": route_run["weights"],
        "leads_days": route_run.get("leads_days", LEADS),
        "failure_modes": route_run["failure_modes"],
        "origin_time": route_run["origin_time"]})

    # 2. Route geometries (one LineString per planner variant), compacted per scenario.
    routes_geo: dict[str, dict] = {}
    for gj in sorted((ART / "route").glob("route_*_4326.geojson")):
        fc = json.loads(gj.read_text())
        for feat in fc["features"]:
            p = feat["properties"]
            routes_geo.setdefault(p["scenario_id"], {})[p["route_type"]] = {
                "coordinates": feat["geometry"]["coordinates"],
                "distance_km": p.get("distance_km"), "time_h": p.get("time_h"),
                "risk_exposure": p.get("risk_exposure"), "lambda": p.get("lambda")}
    sizes["routes_geojson.json"] = _write(bundle_dir / "routes_geojson.json", routes_geo)

    # 3. Forecast bergs (mean + per-lead sigma) and validated route contracts, copied.
    sizes["forecast_bergs.json"] = _write(bundle_dir / "forecast_bergs.json", bergs)
    sizes["route_recs.json"] = _write(bundle_dir / "route_recs.json", recs)

    # 4. Risk / SIC / dominant / confidence grids per lead, quantised uint8 + base64.
    npz = np.load(ART / "risk" / "risk_maps.npz")
    grid = _grid_meta(npz)
    layer_names = [str(x) for x in npz["layer_names"]]
    ds = xr.open_dataset(_latest_state())
    stride = _stride_for(grid["n_lon"])
    grid_ds = {**grid, "stride": stride,
               "n_lon_ds": len(range(0, grid["n_lon"], stride)),
               "n_lat_ds": len(range(0, grid["n_lat"], stride))}
    sic_days = ds["sic"].values  # (time, lat, lon)
    risk_dir = bundle_dir / "risk"
    for L in LEADS:
        total = npz[f"total_{L}"][::stride, ::stride]
        dom = npz[f"dominant_{L}"][::stride, ::stride].astype(np.int16)
        conf = npz[f"confidence_{L}"][::stride, ::stride]
        day = min(L, sic_days.shape[0] - 1)  # lead 7 clamps to last SIC day (day 6)
        sic = sic_days[day][::stride, ::stride]
        payload = {
            "lead": L, "sic_day": int(day), "sic_clamped": bool(L > sic_days.shape[0] - 1),
            "shape": [int(total.shape[0]), int(total.shape[1])],
            "total_u8": _b64_u8(_quant01(total)),
            "confidence_u8": _b64_u8(_quant01(conf)),
            "sic_u8": _b64_u8(_quant01(sic)),
            "dominant_u8": _b64_u8(np.clip(dom + 1, 0, 255).astype(np.uint8))}  # +1: 0 == "none"
        sizes[f"risk/lead_{L}.json"] = _write(risk_dir / f"lead_{L}.json", payload)

    # 5. Land + ice-shelf masks (for the locally-rendered coastline) from the real State.
    land = ds["land_mask"].values[::stride, ::stride]
    shelf = ds["ice_shelf_mask"].values[::stride, ::stride]
    sizes["coastline.json"] = _write(bundle_dir / "coastline.json", {
        **grid_ds,
        "land_u8": _b64_u8((np.asarray(land) > 0.5).astype(np.uint8)),
        "shelf_u8": _b64_u8((np.asarray(shelf) > 0.5).astype(np.uint8))})

    # 6. Provenance (State provenance + risk/route origins + versions).
    prov_state = json.loads(_latest_state().with_suffix(".provenance.json").read_text())
    sizes["provenance.json"] = _write(bundle_dir / "provenance.json", {
        "state": prov_state.get("provenance", {}),
        "risk": {"t0": risk_run.get("t0"), "chosen_model": risk_run.get("chosen_model"),
                 "cv_median_km": risk_run.get("cv_median_km"),
                 "layer_names": risk_run.get("layer_names"),
                 "safety_radius_km": risk_run.get("safety_radius_km")},
        "route": {"origin_time": route_run["origin_time"],
                  "n_worlds": route_run["evaluation"]["n_worlds"], "seed": 59}})

    total_bytes = sum(sizes.values())
    manifest = {
        "schema": "ps59-demo-bundle/1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t0": risk_run.get("t0"), "leads_days": LEADS, "seed": 59,
        "layer_names": layer_names, "weights": route_run["weights"],
        "grid": grid_ds, "files": sizes, "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "footer": "strategic advice on a 0.25 deg grid, not certified navigation"}
    _write(bundle_dir / "manifest.json", manifest)
    ds.close()
    return manifest


def main():
    m = build()
    print(f"[bundle] wrote {BUNDLE} — {m['total_mb']} MB across {len(m['files'])} files")
    for name, nbytes in sorted(m["files"].items(), key=lambda kv: -kv[1])[:6]:
        print(f"  {nbytes/1e6:7.3f} MB  {name}")
    if m["total_bytes"] > 50e6:
        raise SystemExit(f"[bundle] FAIL: {m['total_mb']} MB exceeds 50 MB budget")
    print(f"[bundle] OK: {m['total_mb']} MB (< 50 MB budget)")


if __name__ == "__main__":
    main()

