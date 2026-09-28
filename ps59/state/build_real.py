"""
Build the canonical PS59 State from the REAL data under data/ (manifest-driven).

Reuses the tested ``state_builder`` preprocessing (SpatialAligner, StateSchema,
MissingDataHandler, QualityController) but wires in the REAL datasets via
refactored adapters and honest, labelled handling of their limitations:

- SIC  : NSIDC G02202 real daily field, reprojected EPSG:3412 -> canonical grid.
- ocean: GLORYS single-day snapshot broadcast as a STATIC CLIMATOLOGY (flagged).
- SST  : OSTIA single-day snapshot broadcast as a STATIC CLIMATOLOGY (flagged).
- wind : ERA5 unusable as a grid -> left NaN (ML-absorb decision).
- masks: BEDMAP3 bed reprojected/coarsened -> bathymetry + coarse land mask.

Output: artifacts/state/state_<start>_<end>.nc  (+ provenance sidecar JSON).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "Code") not in sys.path:
    sys.path.insert(0, str(_REPO / "Code"))

from state_builder.adapters.sea_ice import SeaIceAdapter
from state_builder.adapters.ocean import OceanAdapter
from state_builder.adapters.atmosphere import AtmosphereAdapter
from state_builder.preprocessing.spatial import SpatialAligner
from state_builder.preprocessing.temporal import TemporalAligner
from state_builder.preprocessing.missing import MissingDataHandler
from state_builder.schemas.state_schema import StateSchema

PLACEHOLDER_BODY = "TO_BE_FILLED"


def load_manifest(path: Path | str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _data_dir(manifest: Dict[str, Any], key: str) -> Path:
    root = Path(manifest["data_root"])
    sub = manifest[key].get("dir", ".")
    return (root / sub) if sub not in (".", "") else root


def load_static_bedmap(manifest: Dict[str, Any], aligner: SpatialAligner
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproject/coarsen BEDMAP3 bed (EPSG:3031) -> canonical grid.

    Returns (land_mask, ice_shelf_mask, bathymetry). land_mask = bed above sea
    level (grounded/land); ice_shelf_mask is left 0 in M1 (refined later from
    bm3_masks.tif). Uses a decimated read so we never materialise the full
    13334x13334 raster.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from rasterio.transform import from_bounds

    bed_cfg = manifest["bathymetry"]
    bed_path = _data_dir(manifest, "bathymetry") / bed_cfg["bed_tif"]
    shape = aligner.shape

    with rasterio.open(bed_path) as src:
        # Decimated read: coarse enough to be fast, fine enough for 0.25 deg.
        dec = 12
        out_h = max(src.height // dec, 512)
        out_w = max(src.width // dec, 512)
        bed = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.average).astype(np.float32)
        src_transform = src.transform * src.transform.scale(src.width / out_w, src.height / out_h)
        src_crs = src.crs
        nodata = src.nodata if src.nodata is not None else -9999.0
        bed[bed == nodata] = np.nan

    # Destination = canonical lat/lon grid, north-up (we flip to ascending after).
    dst = np.full(shape, np.nan, dtype=np.float32)
    dst_transform = from_bounds(
        aligner.lon_min, aligner.lat_min, aligner.lon_max + aligner.lon_step,
        aligner.lat_max + aligner.lat_step, shape[1], shape[0],
    )
    reproject(
        source=bed, destination=dst,
        src_transform=src_transform, src_crs=src_crs,
        dst_transform=dst_transform, dst_crs="EPSG:4326",
        src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average,
    )
    # from_bounds is north-up (row 0 = north). Canonical lat is ascending -> flip.
    bathymetry = dst[::-1, :].astype(np.float32)
    bathymetry = np.nan_to_num(bathymetry, nan=-4000.0)  # open-ocean default

    land_mask = (bathymetry > 0.0).astype(np.int8)
    ice_shelf_mask = np.zeros(shape, dtype=np.int8)
    return land_mask, ice_shelf_mask, bathymetry


class _SICProvider:
    """Lazily opens the per-year NSIDC SIC file and serves the nearest day."""

    def __init__(self, manifest: Dict[str, Any], aligner: SpatialAligner):
        self.dir = _data_dir(manifest, "sic")
        self.pattern = manifest["sic"]["pattern"]
        self.crs = manifest["sic"].get("crs", "EPSG:3412")
        self.aligner = aligner
        self._cache: Dict[int, Dict[str, Any]] = {}

    def _file_for_year(self, year: int) -> Optional[Path]:
        for f in sorted(self.dir.glob(self.pattern)):
            if f"_{year}0101-" in f.name or f"pss25_{year}" in f.name:
                return f
        return None

    def day(self, when: pd.Timestamp) -> Optional[np.ndarray]:
        y = when.year
        if y not in self._cache:
            f = self._file_for_year(y)
            self._cache[y] = SeaIceAdapter.load_sic(f, crs=self.crs) if f else None
        raw = self._cache[y]
        if raw is None:
            return None
        src_times = pd.to_datetime(raw["times"]).tz_localize("UTC")
        idx = int(np.argmin(np.abs((src_times - when).total_seconds())))
        day = raw["data"][idx]
        if raw["is_2d_coords"]:
            return self.aligner.regrid_polar_stereo(day, raw["lats"], raw["lons"])
        return self.aligner.regrid_continuous(day, raw["lats"], raw["lons"])


def _load_climatology_field(aligner: SpatialAligner, arr2d, lats, lons,
                            cutoff_lat: Optional[float] = None) -> np.ndarray:
    return aligner.regrid_continuous(arr2d, lats, lons, domain_cutoff_lat=cutoff_lat)


CANON = StateSchema.CANONICAL_VARIABLES
VALID_RANGES = {
    "sic": (0.0, 1.0), "sit": (0.0, 10.0), "sst": (270.0, 315.0),
    "ocean_u": (-3.0, 3.0), "ocean_v": (-3.0, 3.0),
    "wind_u": (-50.0, 50.0), "wind_v": (-50.0, 50.0),
    "temperature": (180.0, 310.0), "pressure": (500.0, 1060.0),
}
UNITS = {
    "sic": "fraction", "sit": "m", "sst": "K", "ocean_u": "m s-1",
    "ocean_v": "m s-1", "wind_u": "m s-1", "wind_v": "m s-1",
    "temperature": "K", "pressure": "hPa",
}


def build(manifest: Dict[str, Any], start: str, end: str,
          out_path: Optional[Path] = None) -> Tuple[xr.Dataset, Dict[str, Any]]:
    aligner = SpatialAligner()
    temporal = TemporalAligner(frequency="D")
    times = temporal.generate_timeline(start, end)
    n_t = len(times)
    shape = aligner.shape

    # --- Static BEDMAP layers ---
    land_mask, ice_shelf_mask, bathymetry = load_static_bedmap(manifest, aligner)

    # --- SIC: real daily field ---
    sic_provider = _SICProvider(manifest, aligner)
    sic = np.full((n_t, *shape), np.nan, dtype=np.float32)
    for t, when in enumerate(times):
        day = sic_provider.day(when)
        if day is not None:
            day[land_mask == 1] = np.nan
            sic[t] = day

    # --- Ocean currents + SSH climatology (single day broadcast) ---
    u = np.full((n_t, *shape), np.nan, dtype=np.float32)
    v = np.full((n_t, *shape), np.nan, dtype=np.float32)
    cur_dir = _data_dir(manifest, "ocean_currents")
    cur_files = sorted(cur_dir.glob(manifest["ocean_currents"]["pattern"]))
    prov: Dict[str, str] = {}
    if cur_files:
        cur = OceanAdapter.load_currents(cur_files[0])
        u2d = _load_climatology_field(aligner, cur["data_u"][0], cur["lats"], cur["lons"], -80.0)
        v2d = _load_climatology_field(aligner, cur["data_v"][0], cur["lats"], cur["lons"], -80.0)
        u2d[land_mask == 1] = np.nan
        v2d[land_mask == 1] = np.nan
        u[:] = u2d[None, :, :]
        v[:] = v2d[None, :, :]
        prov["ocean_currents"] = f"GLORYS12 single-day climatology broadcast ({manifest['ocean_currents'].get('climatology_date')})"

    # --- SST climatology (single day broadcast) ---
    sst = np.full((n_t, *shape), np.nan, dtype=np.float32)
    sst_dir = _data_dir(manifest, "sst")
    sst_files = sorted(sst_dir.glob(manifest["sst"]["pattern"]))
    if sst_files:
        s = OceanAdapter.load_sst(sst_files[0])
        s2d = _load_climatology_field(aligner, s["data"][0], s["lats"], s["lons"])
        s2d[land_mask == 1] = np.nan
        sst[:] = s2d[None, :, :]
        prov["sst"] = f"OSTIA single-day climatology broadcast ({manifest['sst'].get('climatology_date')})"

    # --- Wind/pressure/temperature: ERA5 unusable as grid -> NaN (ML-absorb) ---
    nan_field = lambda: np.full((n_t, *shape), np.nan, dtype=np.float32)
    fields = {
        "sic": sic, "sit": nan_field(), "sst": sst,
        "ocean_u": u, "ocean_v": v,
        "wind_u": nan_field(), "wind_v": nan_field(),
        "temperature": nan_field(), "pressure": nan_field(),
    }
    prov["wind"] = "ERA5 single-point series unusable as grid -> NaN; ML-absorbs wind"
    prov["sit"] = "SIT deferred to M2 (AMSR monthly) -> NaN in M1"

    return _assemble(manifest, times, aligner, fields, land_mask, ice_shelf_mask,
                     bathymetry, prov, start, end, out_path)


def _assemble(manifest, times, aligner, fields, land_mask, ice_shelf_mask,
              bathymetry, prov, start, end, out_path):
    shape = aligner.shape
    data_vars: Dict[str, Any] = {}
    for var in CANON:
        data_vars[var] = (("time", "latitude", "longitude"), fields[var],
                          {"units": UNITS[var], "long_name": var})
    data_vars["land_mask"] = (("latitude", "longitude"), land_mask, {"units": "1", "long_name": "Grounded Land Mask"})
    data_vars["ice_shelf_mask"] = (("latitude", "longitude"), ice_shelf_mask, {"units": "1", "long_name": "Ice Shelf Mask"})
    data_vars["bathymetry"] = (("latitude", "longitude"), bathymetry, {"units": "m", "long_name": "Bed/Bathymetry"})

    for var in CANON:
        vmask = MissingDataHandler.create_validity_mask(fields[var], VALID_RANGES[var])
        data_vars[f"valid_{var}"] = (("time", "latitude", "longitude"), vmask,
                                     {"units": "1", "long_name": f"Validity flag for {var}"})

    coords = {
        "time": times.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
        "latitude": aligner.lats,
        "longitude": aligner.lons,
    }
    ds = xr.Dataset({k: xr.DataArray(v[1], dims=v[0], attrs=v[2]) for k, v in data_vars.items()},
                    coords=coords)
    ds["latitude"].attrs = {"standard_name": "latitude", "units": "degrees_north", "axis": "Y"}
    ds["longitude"].attrs = {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}
    ds["time"].attrs = {"standard_name": "time", "axis": "T"}

    now = datetime.now(timezone.utc).isoformat()
    ds.attrs = {
        "title": "PS59 Canonical Antarctic State (REAL DATA)",
        "schema_version": StateSchema.SCHEMA_VERSION,
        "model_version": "ps59_state_builder_real_v1.0",
        "generated_at": now,
        "input_time_range": f"{start} / {end}",
        "spatial_reference": "EPSG:4326",
        "grid_description": "EPSG:4326 regular grid, 0.25 deg, lat[-90,-60], lon[-180,180) -> 121x1440",
        "data_provenance": json.dumps(prov),
        "honest_limitations": json.dumps({
            "wind": "not available as grid (ERA5 single point); ML-absorbed",
            "ocean_currents": "single-day GLORYS climatology, NOT time-matched",
            "sst": "single-day OSTIA climatology, NOT time-matched",
            "sit": "NaN in M1 (AMSR monthly integrated in M2)",
        }),
    }

    ok, issues = StateSchema.validate_dataset(ds)
    report = {"schema_valid": ok, "issues": issues, "generated_at": now,
              "coverage": {v: float(np.mean(ds[f"valid_{v}"].values)) for v in CANON}}
    if not ok:
        raise ValueError(f"State failed schema validation: {issues}")

    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(out_path)
        with open(out_path.with_suffix(".provenance.json"), "w", encoding="utf-8") as f:
            json.dump({"provenance": prov, "report": report, "attrs": {k: str(v) for k, v in ds.attrs.items()}}, f, indent=2)
    return ds, report


def main():
    ap = argparse.ArgumentParser(description="Build canonical PS59 State from real data")
    ap.add_argument("--config", default="config/data_manifest.yaml")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--full", action="store_true", help="Build the full 2020-2023 range")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest = load_manifest(args.config)
    scope = manifest["scope"]
    if args.full:
        start, end = scope["time_start"], scope["time_end"]
    else:
        start = args.start or scope["demo_window"]["start"]
        end = args.end or scope["demo_window"]["end"]
    out = Path(args.out) if args.out else Path("artifacts/state") / f"state_{start}_{end}.nc"

    print(f"[build] real State {start} -> {end}")
    ds, report = build(manifest, start, end, out)
    print(f"[build] schema_valid={report['schema_valid']}  written={out}")
    print("[build] observed-coverage fraction per variable:")
    for k, v in report["coverage"].items():
        print(f"         {k:12s} {v:6.3f}")


if __name__ == "__main__":
    main()
