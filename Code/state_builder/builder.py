"""
Standardized Antarctic State Builder for PS59.
Harmonizes and aligns raw Antarctic environmental datasets into a single standardized state.nc.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import numpy as np
import pandas as pd
import xarray as xr

from state_builder.config import StateBuilderConfig, load_config
from state_builder.inventory import DatasetInventory
from state_builder.spatial import (
    SpatialGridManager,
    regrid_regular_latlon,
    regrid_categorical_mask,
    regrid_polar_stereo_to_latlon,
)
from state_builder.temporal import TemporalManager
from state_builder.masking import MaskManager
from state_builder.metadata import MetadataManager
from state_builder.validation import StateValidator, ValidationResult
from state_builder.loaders import (
    NSIDCLoader,
    OSTIALoader,
    GLORYSLoader,
    ERA5Loader,
    SCARADDLoader,
    BEDMAP3Loader,
)


class StateBuilder:
    """Orchestrates end-to-end pipeline: Raw Data -> Clean/Regrid/Align -> Standardized State."""

    def __init__(self, config: Optional[StateBuilderConfig] = None):
        self.config = config or load_config()
        self.grid_mgr = SpatialGridManager(self.config.grid)
        self.temporal_mgr = TemporalManager(self.config.temporal)
        self.meta_mgr = MetadataManager(self.config)
        self.validator = StateValidator(self.config)
        self.inventory_engine = DatasetInventory()

    def build_state(
        self,
        input_dir: Optional[Path | str] = None,
        output_file: Optional[Path | str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Tuple[xr.Dataset, ValidationResult]:
        """
        Build standardized state from files in input_dir and export to output_file.
        """
        in_path = Path(input_dir) if input_dir else self.config.paths.get("raw_data_dir", Path("data/raw"))
        if not in_path.exists():
            # Check mock directory if raw doesn't exist
            mock_dir = self.config.paths.get("mock_data_dir", Path("data/mock/raw"))
            if mock_dir.exists():
                in_path = mock_dir

        target_lats = self.grid_mgr.lats
        target_lons = self.grid_mgr.lons
        target_shape = self.grid_mgr.shape

        # Generate target timestamps (Daily UTC ISO-8601)
        target_times = self.temporal_mgr.generate_target_timestamps(start_date, end_date)
        n_times = len(target_times)

        # Audit directory to see what is available vs pending
        audit = self.inventory_engine.audit_directory(in_path)

        data_vars: Dict[str, Tuple[Tuple[str, ...], np.ndarray]] = {}

        # -------------------------------------------------------------
        # 1. STATIC: Land & Ice Shelf Masks (SCAR ADD v7.12)
        # -------------------------------------------------------------
        land_mask = np.zeros(target_shape, dtype=np.int8)
        ice_shelf_mask = np.zeros(target_shape, dtype=np.int8)

        scar_audit = audit["datasets"].get("land_ice_shelf", {})
        if scar_audit.get("file_found"):
            scar_data = SCARADDLoader.load(scar_audit["file_found"])
            land_mask = regrid_categorical_mask(
                scar_data["land_mask"],
                scar_data["lats"],
                scar_data["lons"],
                target_lats,
                target_lons,
            )
            ice_shelf_mask = regrid_categorical_mask(
                scar_data["ice_shelf_mask"],
                scar_data["lats"],
                scar_data["lons"],
                target_lats,
                target_lons,
            )

        data_vars["land_mask"] = (("latitude", "longitude"), land_mask)
        data_vars["ice_shelf_mask"] = (("latitude", "longitude"), ice_shelf_mask)

        # -------------------------------------------------------------
        # 2. STATIC: Ocean Current Valid Domain Mask
        # -------------------------------------------------------------
        ocean_valid_mask = MaskManager.create_ocean_current_domain_mask(
            target_lats, target_lons, land_mask, cutoff_lat=-80.0
        )
        data_vars["ocean_current_valid_mask"] = (("latitude", "longitude"), ocean_valid_mask)

        # -------------------------------------------------------------
        # 3. STATIC: Bathymetry (BEDMAP3)
        # -------------------------------------------------------------
        bed_audit = audit["datasets"].get("bathymetry", {})
        if bed_audit.get("file_found"):
            bed_raw = BEDMAP3Loader.load(bed_audit["file_found"])
            regridded_bed = regrid_regular_latlon(
                bed_raw["data"],
                bed_raw["lats"],
                bed_raw["lons"],
                target_lats,
                target_lons,
                method="linear",
                fill_value=-4000.0,
            ).astype(np.float32)
            data_vars["bathymetry"] = (("latitude", "longitude"), regridded_bed)

        # -------------------------------------------------------------
        # 4. DYNAMIC: Sea Ice Concentration (NSIDC G02202 V6)
        # -------------------------------------------------------------
        sic_audit = audit["datasets"].get("sic", {})
        if sic_audit.get("file_found"):
            sic_raw = NSIDCLoader.load(sic_audit["file_found"])
            # Initialize array
            sic_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)

            for t_idx, tgt_t in enumerate(target_times):
                # Find matching time in source
                src_diffs = np.abs((pd.to_datetime(sic_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_src_idx = int(np.argmin(src_diffs))

                src_slice = sic_raw["data"][best_src_idx]
                if sic_raw.get("is_2d_coords"):
                    regridded_slice = regrid_polar_stereo_to_latlon(
                        src_slice,
                        sic_raw["lats"],
                        sic_raw["lons"],
                        target_lats,
                        target_lons,
                    )
                else:
                    regridded_slice = regrid_regular_latlon(
                        src_slice,
                        sic_raw["lats"],
                        sic_raw["lons"],
                        target_lats,
                        target_lons,
                        method="linear",
                        fill_value=np.nan,
                    ).astype(np.float32)

                # Over land: set to NaN
                regridded_slice[land_mask == 1] = np.nan
                sic_aligned[t_idx] = regridded_slice

            data_vars["sic"] = (("time", "latitude", "longitude"), sic_aligned)

        # -------------------------------------------------------------
        # 5. DYNAMIC: Sea Surface Temperature (OSTIA)
        # -------------------------------------------------------------
        sst_audit = audit["datasets"].get("sst", {})
        if sst_audit.get("file_found"):
            sst_raw = OSTIALoader.load(sst_audit["file_found"])
            sst_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)

            for t_idx, tgt_t in enumerate(target_times):
                src_diffs = np.abs((pd.to_datetime(sst_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_src_idx = int(np.argmin(src_diffs))

                src_slice = sst_raw["data"][best_src_idx]
                regridded_slice = regrid_regular_latlon(
                    src_slice,
                    sst_raw["lats"],
                    sst_raw["lons"],
                    target_lats,
                    target_lons,
                    method="linear",
                    fill_value=np.nan,
                ).astype(np.float32)

                # Over land: set to NaN (strictly no 0.0 K!)
                regridded_slice[land_mask == 1] = np.nan
                sst_aligned[t_idx] = regridded_slice

            data_vars["sst"] = (("time", "latitude", "longitude"), sst_aligned)

        # -------------------------------------------------------------
        # 6. DYNAMIC: Ocean U/V Currents (GLORYS12V1)
        # -------------------------------------------------------------
        glorys_audit = audit["datasets"].get("ocean_currents", {})
        if glorys_audit.get("file_found"):
            glorys_raw = GLORYSLoader.load(glorys_audit["file_found"])
            ocean_u_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
            ocean_v_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)

            for t_idx, tgt_t in enumerate(target_times):
                src_diffs = np.abs((pd.to_datetime(glorys_raw["times"]).tz_localize("UTC") - tgt_t).total_seconds())
                best_src_idx = int(np.argmin(src_diffs))

                u_slice = glorys_raw["data_u"][best_src_idx]
                v_slice = glorys_raw["data_v"][best_src_idx]

                # Regrid with domain cutoff at -80.0°S
                u_regrid = regrid_regular_latlon(
                    u_slice,
                    glorys_raw["lats"],
                    glorys_raw["lons"],
                    target_lats,
                    target_lons,
                    method="linear",
                    fill_value=np.nan,
                    domain_cutoff_lat=-80.0,
                ).astype(np.float32)

                v_regrid = regrid_regular_latlon(
                    v_slice,
                    glorys_raw["lats"],
                    glorys_raw["lons"],
                    target_lats,
                    target_lons,
                    method="linear",
                    fill_value=np.nan,
                    domain_cutoff_lat=-80.0,
                ).astype(np.float32)

                # Mask over land and south of 80°S as NaN (NEVER zero!)
                u_regrid[land_mask == 1] = np.nan
                v_regrid[land_mask == 1] = np.nan
                u_regrid[ocean_valid_mask == 0] = np.nan
                v_regrid[ocean_valid_mask == 0] = np.nan

                ocean_u_aligned[t_idx] = u_regrid
                ocean_v_aligned[t_idx] = v_regrid

            data_vars["ocean_u"] = (("time", "latitude", "longitude"), ocean_u_aligned)
            data_vars["ocean_v"] = (("time", "latitude", "longitude"), ocean_v_aligned)

        # -------------------------------------------------------------
        # 7. DYNAMIC: Wind U/V (ERA5 Single Levels)
        # -------------------------------------------------------------
        wind_audit = audit["datasets"].get("wind", {})
        if wind_audit.get("file_found"):
            wind_raw = ERA5Loader.load(wind_audit["file_found"])
            wind_u_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)
            wind_v_aligned = np.full((n_times, *target_shape), np.nan, dtype=np.float32)

            src_times = pd.to_datetime(wind_raw["times"])
            # If hourly, aggregate to daily first
            if len(src_times) > len(np.unique(src_times.normalize())):
                daily_u = self.temporal_mgr.aggregate_hourly_to_daily(src_times, wind_raw["data_u"], target_times)
                daily_v = self.temporal_mgr.aggregate_hourly_to_daily(src_times, wind_raw["data_v"], target_times)
                for t_idx in range(n_times):
                    wind_u_aligned[t_idx] = regrid_regular_latlon(
                        daily_u[t_idx], wind_raw["lats"], wind_raw["lons"], target_lats, target_lons, method="linear"
                    ).astype(np.float32)
                    wind_v_aligned[t_idx] = regrid_regular_latlon(
                        daily_v[t_idx], wind_raw["lats"], wind_raw["lons"], target_lats, target_lons, method="linear"
                    ).astype(np.float32)
            else:
                for t_idx, tgt_t in enumerate(target_times):
                    src_diffs = np.abs((src_times.tz_localize("UTC") - tgt_t).total_seconds())
                    best_src_idx = int(np.argmin(src_diffs))
                    wind_u_aligned[t_idx] = regrid_regular_latlon(
                        wind_raw["data_u"][best_src_idx], wind_raw["lats"], wind_raw["lons"], target_lats, target_lons, method="linear"
                    ).astype(np.float32)
                    wind_v_aligned[t_idx] = regrid_regular_latlon(
                        wind_raw["data_v"][best_src_idx], wind_raw["lats"], wind_raw["lons"], target_lats, target_lons, method="linear"
                    ).astype(np.float32)

            data_vars["wind_u"] = (("time", "latitude", "longitude"), wind_u_aligned)
            data_vars["wind_v"] = (("time", "latitude", "longitude"), wind_v_aligned)

        # -------------------------------------------------------------
        # Assemble Dataset
        # -------------------------------------------------------------
        coords = {
            "time": target_times.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
            "latitude": target_lats.astype(np.float32),
            "longitude": target_lons.astype(np.float32),
        }

        ds = xr.Dataset(data_vars=data_vars, coords=coords)

        # Attach global and variable attributes
        time_min_str = target_times[0].isoformat()
        time_max_str = target_times[-1].isoformat()
        ds.attrs.update(self.meta_mgr.create_global_attributes(time_min_str, time_max_str))
        ds = self.meta_mgr.attach_variable_attributes(ds)

        # Validate
        validation_result = self.validator.validate(ds)

        # Save to disk if requested
        if output_file:
            out_p = Path(output_file)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            ds.to_netcdf(out_p)

            # Also save validation report
            report_path = out_p.parent / "validation_report.json"
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(validation_result.to_dict(), f, indent=2)

        return ds, validation_result
