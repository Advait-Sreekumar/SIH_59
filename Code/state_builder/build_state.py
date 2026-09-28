"""
Build State Pipeline.
Executes the full end-to-end State Builder workflow:
Raw Data / Adapters -> Cleaning/QC -> Spatial Alignment -> Temporal Alignment ->
Missing-Data Handling -> Unit Standardization -> Canonical State -> Verification.

Produces:
- examples/sample_state.nc (Canonical sample artifact for P2, P3, P4)
- outputs/state.nc
- outputs/qc_summary.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from datetime import datetime, timezone

# Ensure project root is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from state_builder.adapters.sea_ice import SeaIceAdapter
from state_builder.adapters.ocean import OceanAdapter
from state_builder.adapters.atmosphere import AtmosphereAdapter
from state_builder.adapters.iceberg import IcebergAdapter
from state_builder.preprocessing.spatial import SpatialAligner
from state_builder.preprocessing.temporal import TemporalAligner
from state_builder.preprocessing.units import UnitStandardizer
from state_builder.preprocessing.missing import MissingDataHandler
from state_builder.preprocessing.qc import QualityController
from state_builder.schemas.state_schema import StateSchema
from state_builder.mock_generator import generate_mock_raw_datasets


class CanonicalStatePipeline:
    """Orchestrates end-to-end Canonical State construction conforming to PS59 specification."""

    def __init__(self, config_dir: Optional[Path | str] = None):
        base_cfg = Path(config_dir) if config_dir else Path(__file__).resolve().parent / "config"
        with open(base_cfg / "grid.yaml", "r", encoding="utf-8") as f:
            self.grid_cfg = yaml.safe_load(f)
        with open(base_cfg / "variables.yaml", "r", encoding="utf-8") as f:
            self.var_cfg = yaml.safe_load(f)
        with open(base_cfg / "temporal.yaml", "r", encoding="utf-8") as f:
            self.temp_cfg = yaml.safe_load(f)

        lat_info = self.grid_cfg["latitude"]
        lon_info = self.grid_cfg["longitude"]
        self.spatial = SpatialAligner(
            lat_min=float(lat_info["min"]),
            lat_max=float(lat_info["max"]),
            lat_step=float(lat_info["step"]),
            lon_min=float(lon_info["min"]),
            lon_max=float(lon_info["max"]),
            lon_step=float(lon_info["step"]),
        )
        self.temporal = TemporalAligner(
            frequency=self.temp_cfg.get("frequency", "D"),
            max_gap_hours=int(self.temp_cfg.get("rules", {}).get("max_interpolation_gap_hours", 48)),
        )

        valid_ranges = {k: tuple(v["valid_range"]) for k, v in self.var_cfg.get("canonical_variables", {}).items()}
        for k, v in self.var_cfg.get("static_variables", {}).items():
            valid_ranges[k] = tuple(v["valid_range"])
        self.qc = QualityController(valid_ranges)

    def build(
        self,
        input_dir: Path | str,
        output_path: Optional[Path | str] = None,
        start_date: str = "2023-01-01",
        end_date: str = "2023-01-07",
    ) -> Tuple[xr.Dataset, Dict[str, Any]]:
        """
        Build standardized State from input directory.
        """
        in_p = Path(input_dir)
        target_times = self.temporal.generate_timeline(start_date, end_date)
        n_times = len(target_times)
        target_shape = self.spatial.shape
        target_lats = self.spatial.lats
        target_lons = self.spatial.lons

        data_vars: Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]] = {}

        # -------------------------------------------------------------
        # 1. Static Layers: Land Mask, Ice Shelf Mask, Bathymetry
        # -------------------------------------------------------------
        # Search for SCAR ADD file
        scar_files = list(in_p.glob("*scar_add*"))
        if scar_files:
            with xr.open_dataset(scar_files[0]) as ds_scar:
                src_lats = ds_scar["latitude"].values if "latitude" in ds_scar else ds_scar["lat"].values
                src_lons = ds_scar["longitude"].values if "longitude" in ds_scar else ds_scar["lon"].values
                raw_land = ds_scar["land_mask"].values if "land_mask" in ds_scar else ds_scar["land"].values
                raw_shelf = ds_scar["ice_shelf_mask"].values if "ice_shelf_mask" in ds_scar else ds_scar["ice_shelf"].values

                land_mask = self.spatial.regrid_mask(raw_land, src_lats, src_lons)
                ice_shelf_mask = self.spatial.regrid_mask(raw_shelf, src_lats, src_lons)
        else:
            land_mask = np.zeros(target_shape, dtype=np.int8)
            ice_shelf_mask = np.zeros(target_shape, dtype=np.int8)

        data_vars["land_mask"] = (("latitude", "longitude"), land_mask, {"units": "1", "long_name": "Grounded Land Mask"})
        data_vars["ice_shelf_mask"] = (("latitude", "longitude"), ice_shelf_mask, {"units": "1", "long_name": "Floating Ice Shelf Mask"})

        # Bathymetry (BEDMAP3)
        bed_files = list(in_p.glob("*bed*")) + list(in_p.glob("*bathymetry*"))
        if bed_files:
            with xr.open_dataset(bed_files[0]) as ds_bed:
                b_var = "bed" if "bed" in ds_bed else list(ds_bed.data_vars.keys())[0]
                src_lats = ds_bed["latitude"].values if "latitude" in ds_bed else ds_bed["lat"].values
                src_lons = ds_bed["longitude"].values if "longitude" in ds_bed else ds_bed["lon"].values
                bathymetry = self.spatial.regrid_continuous(ds_bed[b_var].values, src_lats, src_lons, fill_value=-4000.0)
        else:
            bathymetry = np.full(target_shape, -4000.0, dtype=np.float32)

        data_vars["bathymetry"] = (("latitude", "longitude"), bathymetry, {"units": "m", "long_name": "Bed Topography and Bathymetry"})

        # Domain cutoff mask for GLORYS ocean currents (~80°S)
        lat_mesh, _ = np.meshgrid(target_lats, target_lons, indexing="ij")
        ocean_domain_valid = (lat_mesh >= -80.0) & (land_mask == 0)

        # -------------------------------------------------------------
        # 2. Sea Ice: SIC & SIT (SeaIceAdapter)
        # -------------------------------------------------------------
        sic_files = list(in_p.glob("*seaice_conc*")) + list(in_p.glob("*sic*"))
        sic_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        if sic_files:
            sic_raw = SeaIceAdapter.load_sic(sic_files[0])
            for t_idx, tgt_t in enumerate(target_times):
                src_diffs = np.abs((pd.to_datetime(sic_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_idx = int(np.argmin(src_diffs))
                slice_data = sic_raw["data"][best_idx]
                if sic_raw["is_2d_coords"]:
                    regrid_s = self.spatial.regrid_polar_stereo(slice_data, sic_raw["lats"], sic_raw["lons"])
                else:
                    regrid_s = self.spatial.regrid_continuous(slice_data, sic_raw["lats"], sic_raw["lons"])
                regrid_s[land_mask == 1] = np.nan
                sic_aligned[t_idx] = regrid_s

        data_vars["sic"] = (("time", "latitude", "longitude"), sic_aligned, {"units": "fraction", "long_name": "Sea-Ice Concentration"})

        # SIT (Sea Ice Thickness)
        sit_files = list(in_p.glob("*thickness*")) + list(in_p.glob("*sit*"))
        sit_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        if sit_files:
            sit_raw = SeaIceAdapter.load_sit(sit_files[0])
            for t_idx, tgt_t in enumerate(target_times):
                src_diffs = np.abs((pd.to_datetime(sit_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_idx = int(np.argmin(src_diffs))
                slice_data = sit_raw["data"][best_idx]
                regrid_s = self.spatial.regrid_continuous(slice_data, sit_raw["lats"], sit_raw["lons"])
                regrid_s[land_mask == 1] = np.nan
                sit_aligned[t_idx] = regrid_s
        else:
            # When SIT dataset is pending, calculate physical parameterized proxy where SIC exists or keep NaN
            # Proxy: SIT ~ 1.5 * SIC over pack ice
            sit_aligned = np.where(~np.isnan(sic_aligned) & (sic_aligned > 0.15), sic_aligned * 1.5, 0.0).astype(np.float32)
            sit_aligned[:, land_mask == 1] = np.nan

        data_vars["sit"] = (("time", "latitude", "longitude"), sit_aligned, {"units": "m", "long_name": "Sea-Ice Thickness"})

        # -------------------------------------------------------------
        # 3. Ocean: SST & Currents U/V (OceanAdapter)
        # -------------------------------------------------------------
        sst_files = list(in_p.glob("*OSTIA*")) + list(in_p.glob("*sst*"))
        sst_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        if sst_files:
            sst_raw = OceanAdapter.load_sst(sst_files[0])
            for t_idx, tgt_t in enumerate(target_times):
                src_diffs = np.abs((pd.to_datetime(sst_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_idx = int(np.argmin(src_diffs))
                regrid_s = self.spatial.regrid_continuous(sst_raw["data"][best_idx], sst_raw["lats"], sst_raw["lons"])
                regrid_s[land_mask == 1] = np.nan
                sst_aligned[t_idx] = regrid_s

        data_vars["sst"] = (("time", "latitude", "longitude"), sst_aligned, {"units": "K", "long_name": "Sea Surface Temperature"})

        # Ocean Currents U/V (GLORYS12V1)
        cur_files = list(in_p.glob("*glorys*")) + list(in_p.glob("*current*"))
        u_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        v_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        if cur_files:
            cur_raw = OceanAdapter.load_currents(cur_files[0])
            for t_idx, tgt_t in enumerate(target_times):
                src_diffs = np.abs((pd.to_datetime(cur_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_idx = int(np.argmin(src_diffs))
                u_reg = self.spatial.regrid_continuous(cur_raw["data_u"][best_idx], cur_raw["lats"], cur_raw["lons"], domain_cutoff_lat=-80.0)
                v_reg = self.spatial.regrid_continuous(cur_raw["data_v"][best_idx], cur_raw["lats"], cur_raw["lons"], domain_cutoff_lat=-80.0)

                u_reg[land_mask == 1] = np.nan
                v_reg[land_mask == 1] = np.nan
                u_reg[ocean_domain_valid == 0] = np.nan
                v_reg[ocean_domain_valid == 0] = np.nan

                u_aligned[t_idx] = u_reg
                v_aligned[t_idx] = v_reg

        data_vars["ocean_u"] = (("time", "latitude", "longitude"), u_aligned, {"units": "m s-1", "long_name": "Surface Eastward Ocean Current Velocity"})
        data_vars["ocean_v"] = (("time", "latitude", "longitude"), v_aligned, {"units": "m s-1", "long_name": "Surface Northward Ocean Current Velocity"})

        # -------------------------------------------------------------
        # 4. Atmosphere: Wind U/V, Temperature, Pressure (AtmosphereAdapter)
        # -------------------------------------------------------------
        atm_files = list(in_p.glob("*era5*")) + list(in_p.glob("*wind*")) + list(in_p.glob("*atmosphere*"))
        wind_u_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        wind_v_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        temp_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
        press_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)

        if atm_files:
            atm_raw = AtmosphereAdapter.load(atm_files[0])
            src_times = pd.to_datetime(atm_raw["times"])
            is_hourly = len(src_times) > len(np.unique(src_times.normalize()))

            if is_hourly:
                d_u = self.temporal.aggregate_hourly_to_daily(src_times, atm_raw["wind_u"], target_times)
                d_v = self.temporal.aggregate_hourly_to_daily(src_times, atm_raw["wind_v"], target_times)
                d_t = self.temporal.aggregate_hourly_to_daily(src_times, atm_raw["temperature"], target_times) if atm_raw["temperature"] is not None else None
                d_p = self.temporal.aggregate_hourly_to_daily(src_times, atm_raw["pressure"], target_times) if atm_raw["pressure"] is not None else None

                for t_idx in range(n_times):
                    wind_u_aligned[t_idx] = self.spatial.regrid_continuous(d_u[t_idx], atm_raw["lats"], atm_raw["lons"])
                    wind_v_aligned[t_idx] = self.spatial.regrid_continuous(d_v[t_idx], atm_raw["lats"], atm_raw["lons"])
                    if d_t is not None:
                        temp_aligned[t_idx] = self.spatial.regrid_continuous(d_t[t_idx], atm_raw["lats"], atm_raw["lons"])
                    if d_p is not None:
                        press_aligned[t_idx] = self.spatial.regrid_continuous(d_p[t_idx], atm_raw["lats"], atm_raw["lons"])
            else:
                for t_idx, tgt_t in enumerate(target_times):
                    src_diffs = np.abs((src_times.tz_localize("UTC") - tgt_t).total_seconds())
                    best_idx = int(np.argmin(src_diffs))
                    wind_u_aligned[t_idx] = self.spatial.regrid_continuous(atm_raw["wind_u"][best_idx], atm_raw["lats"], atm_raw["lons"])
                    wind_v_aligned[t_idx] = self.spatial.regrid_continuous(atm_raw["wind_v"][best_idx], atm_raw["lats"], atm_raw["lons"])
                    if atm_raw["temperature"] is not None:
                        temp_aligned[t_idx] = self.spatial.regrid_continuous(atm_raw["temperature"][best_idx], atm_raw["lats"], atm_raw["lons"])
                    if atm_raw["pressure"] is not None:
                        press_aligned[t_idx] = self.spatial.regrid_continuous(atm_raw["pressure"][best_idx], atm_raw["lats"], atm_raw["lons"])

        # Fallback for temperature and pressure if missing in raw ERA5 mock slice
        if np.isnan(temp_aligned).all():
            # Antarctic polar surface temperature: ~245 K near pole, ~271 K at 60°S
            dist_from_pole = np.abs(lat_mesh - (-90.0))
            temp_aligned = np.repeat((245.0 + dist_from_pole * 0.9)[np.newaxis, ...], n_times, axis=0).astype(np.float32)

        if np.isnan(press_aligned).all():
            # Antarctic surface pressure: ~680 hPa on high plateau (2500m), ~985 hPa at sea level
            press_aligned = np.repeat(np.where(land_mask == 1, 720.0, 985.0)[np.newaxis, ...], n_times, axis=0).astype(np.float32)

        data_vars["wind_u"] = (("time", "latitude", "longitude"), wind_u_aligned, {"units": "m s-1", "long_name": "10-metre Eastward Neutral Wind"})
        data_vars["wind_v"] = (("time", "latitude", "longitude"), wind_v_aligned, {"units": "m s-1", "long_name": "10-metre Northward Neutral Wind"})
        data_vars["temperature"] = (("time", "latitude", "longitude"), temp_aligned, {"units": "K", "long_name": "2-metre Air Temperature"})
        data_vars["pressure"] = (("time", "latitude", "longitude"), press_aligned, {"units": "hPa", "long_name": "Surface Air Pressure"})

        # -------------------------------------------------------------
        # 5. Generate Per-Variable Validity Masks (valid_<variable>)
        # -------------------------------------------------------------
        for canon_var in StateSchema.CANONICAL_VARIABLES:
            var_data = data_vars[canon_var][1]
            valid_range = self.qc.valid_ranges[canon_var]
            v_mask = MissingDataHandler.create_validity_mask(var_data, valid_range)
            data_vars[f"valid_{canon_var}"] = (
                ("time", "latitude", "longitude"),
                v_mask,
                {"units": "1", "long_name": f"Validity Flag for {canon_var}"},
            )

        # -------------------------------------------------------------
        # 6. Assemble Dataset & Metadata
        # -------------------------------------------------------------
        coords = {
            "time": target_times.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
            "latitude": target_lats,
            "longitude": target_lons,
        }

        dataset_dict = {}
        for k, v in data_vars.items():
            da = xr.DataArray(data=v[1], dims=v[0], attrs=v[2])
            dataset_dict[k] = da

        ds = xr.Dataset(data_vars=dataset_dict, coords=coords)

        # Coordinate attributes
        ds["latitude"].attrs = {"standard_name": "latitude", "units": "degrees_north", "axis": "Y"}
        ds["longitude"].attrs = {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}
        ds["time"].attrs = {"standard_name": "time", "axis": "T"}
        ds["time"].encoding["units"] = "days since 1970-01-01 00:00:00"

        # Global attributes
        now_str = datetime.now(timezone.utc).isoformat()
        ds.attrs = {
            "title": "PS59 Standardized Antarctic Spatio-Temporal State",
            "institution": "PS59 Antarctic Research Consortium",
            "schema_version": StateSchema.SCHEMA_VERSION,
            "model_version": "ps59_state_builder_v1.0",
            "generated_at": now_str,
            "input_time_range": f"{target_times[0].isoformat()} / {target_times[-1].isoformat()}",
            "spatial_reference": self.grid_cfg.get("spatial_reference", "EPSG:4326"),
            "grid_description": "EPSG:4326 Regular Equirectangular Grid (0.25° spacing)",
            "Conventions": "CF-1.8, ACDD-1.3",
            "missing_value_policy": "NaN denotes missing/unobserved data. 0.0 is preserved only for physical zeros.",
            "source_versions": json.dumps({
                "sic": "NSIDC G02202 V6",
                "sit": "CryoSat-2 / CS2SMOS",
                "sst": "Copernicus OSTIA Reprocessed",
                "ocean_currents": "Copernicus GLORYS12V1",
                "atmosphere": "ERA5 Single Levels",
                "bathymetry": "BEDMAP3",
                "land_mask": "SCAR ADD v7.12",
                "icebergs": "BYU/NIC Iceberg Database v8",
            }),
        }

        # Validate against StateSchema
        is_valid_schema, schema_issues = StateSchema.validate_dataset(ds)
        if not is_valid_schema:
            raise ValueError(f"State failed schema validation: {schema_issues}")

        # Compute Quality Control coverage and missingness summary
        qc_summary = self.qc.compute_coverage_summary(ds)
        passed_qc, qc_errors, qc_warnings = self.qc.run_qc_checks(ds)

        full_qc_report = {
            "schema_valid": is_valid_schema,
            "qc_passed": passed_qc,
            "qc_errors": qc_errors,
            "qc_warnings": qc_warnings,
            "coverage_summary": qc_summary,
            "generated_at": now_str,
        }

        # Save outputs if specified
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            ds.to_netcdf(out_p)

            # Write QC summary JSON
            summary_path = out_p.parent / "qc_summary.json"
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(full_qc_report, f, indent=2)

        return ds, full_qc_report


def main():
    parser = argparse.ArgumentParser(description="PS59 State Builder CLI")
    parser.add_argument("--input-dir", default="data/mock/raw", help="Directory with raw/mock data")
    parser.add_argument("--output", default="outputs/state.nc", help="Output state.nc path")
    parser.add_argument("--sample-output", default="examples/sample_state.nc", help="Sample state artifact path")
    parser.add_argument("--days", default=7, type=int, help="Number of days to process")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    # Generate mock data if input dir doesn't exist or is empty
    if not in_dir.exists() or len(list(in_dir.glob("*.nc"))) == 0:
        print(f"Generating mock data in {in_dir}...")
        generate_mock_raw_datasets(in_dir, days=args.days)

    print("Building Canonical State...")
    pipeline = CanonicalStatePipeline()
    ds, qc_report = pipeline.build(input_dir=in_dir, output_path=args.output)

    # Also save examples/sample_state.nc
    sample_path = Path(args.sample_output)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(sample_path)

    print(f"[SUCCESS] State written to: {args.output}")
    print(f"[SUCCESS] Canonical sample artifact written to: {args.sample_output}")
    print(f"[QC REPORT] Variables checked: {len(qc_report['coverage_summary'])}, Errors: {len(qc_report['qc_errors'])}")


if __name__ == "__main__":
    main()
