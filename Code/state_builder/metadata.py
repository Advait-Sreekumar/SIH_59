"""
Metadata and Schema Engine for PS59 Standardized Antarctic State.
Generates CF-1.8 compliant attributes and enforces PS59 contract fields:
(schema_version, model_version, generated_at, input_time_range, units, provenance).
"""
from datetime import datetime, timezone
from typing import Any, Dict
import xarray as xr
from state_builder.config import StateBuilderConfig


class MetadataManager:
    """Attaches standard attributes and metadata to xarray Dataset."""

    def __init__(self, config: StateBuilderConfig):
        self.config = config

    def create_global_attributes(self, time_min: str, time_max: str) -> Dict[str, str]:
        now_utc = datetime.now(timezone.utc).isoformat()
        return {
            "title": "PS59 Standardized Antarctic Spatio-Temporal State",
            "institution": "PS59 Antarctic Research Consortium",
            "source": "Harmonized and regridded multi-source Antarctic environmental datasets",
            "history": f"Generated on {now_utc} by PS59 State Builder",
            "references": "PS59 Work Handoff Specification",
            "Conventions": "CF-1.8, ACDD-1.3",
            "schema_version": self.config.schema_version,
            "model_version": self.config.model_version,
            "generated_at": now_utc,
            "input_time_range": f"{time_min} / {time_max}",
            "spatial_reference": self.config.grid.spatial_reference,
            "grid_description": self.config.grid.description,
            "grid_resolution_degrees": str(self.config.grid.lat_step),
            "temporal_resolution": self.config.temporal.resolution,
            "missing_value_policy": (
                "NaN represents missing/unobserved data. Physical zero is preserved only for actual zero "
                "measurements (e.g. 0% ice in open water). Ocean currents south of 80°S are NaN and masked "
                "by ocean_current_valid_mask."
            ),
        }

    def attach_variable_attributes(self, ds: xr.Dataset) -> xr.Dataset:
        """Attach units, standard names, long names, and valid ranges to each variable."""
        # Coordinate attributes
        if "latitude" in ds:
            ds["latitude"].attrs.update({
                "standard_name": "latitude",
                "long_name": "Latitude coordinate",
                "units": "degrees_north",
                "axis": "Y",
                "valid_min": self.config.grid.lat_min,
                "valid_max": self.config.grid.lat_max,
            })

        if "longitude" in ds:
            ds["longitude"].attrs.update({
                "standard_name": "longitude",
                "long_name": "Longitude coordinate",
                "units": "degrees_east",
                "axis": "X",
                "valid_min": self.config.grid.lon_min,
                "valid_max": self.config.grid.lon_max,
            })

        if "time" in ds:
            ds["time"].attrs.update({
                "standard_name": "time",
                "long_name": "UTC ISO-8601 valid time",
                "axis": "T",
            })

        # Data variables attributes
        for var_key, var_cfg in self.config.variables.items():
            out_name = var_cfg.output_name
            if out_name in ds:
                attrs = {
                    "standard_name": var_cfg.standard_name,
                    "long_name": var_cfg.description or out_name,
                    "units": var_cfg.units,
                    "source_dataset": var_cfg.source_dataset,
                    "source_variable": var_cfg.source_var,
                    "valid_range": list(var_cfg.valid_range),
                }
                if var_cfg.coverage_note:
                    attrs["coverage_note"] = var_cfg.coverage_note
                ds[out_name].attrs.update(attrs)

        return ds
