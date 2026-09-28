"""
Configuration loader and validator for PS59 State Builder.
Loads YAML configs and exposes strongly-typed, immutable accessors.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml
import numpy as np


@dataclass(frozen=True)
class GridConfig:
    spatial_reference: str
    description: str
    lat_min: float
    lat_max: float
    lat_step: float
    lat_direction: str
    lat_name: str
    lat_units: str
    lon_min: float
    lon_max: float
    lon_step: float
    lon_convention: str
    lon_name: str
    lon_units: str

    @property
    def lats(self) -> np.ndarray:
        """Construct the 1D latitude coordinate array."""
        # Using np.arange with round to avoid floating point precision drifts
        num_points = int(round((self.lat_max - self.lat_min) / self.lat_step)) + 1
        arr = np.linspace(self.lat_min, self.lat_max, num_points)
        if self.lat_direction == "descending":
            arr = arr[::-1]
        return arr

    @property
    def lons(self) -> np.ndarray:
        """Construct the 1D longitude coordinate array."""
        num_points = int(round((self.lon_max - self.lon_min) / self.lon_step)) + 1
        return np.linspace(self.lon_min, self.lon_max, num_points)

    @property
    def shape(self) -> Tuple[int, int]:
        return (len(self.lats), len(self.lons))


@dataclass(frozen=True)
class TemporalConfig:
    resolution: str
    frequency: str
    time_zone: str
    format: str
    timestamp_anchor: str
    time_coordinate_name: str
    units: str
    calendar: str
    max_interpolation_gap_hours: int
    start_date: str
    end_date: str


@dataclass(frozen=True)
class VariableConfig:
    output_name: str
    standard_name: str
    units: str
    valid_range: Tuple[float, float]
    dtype: str
    source_dataset: str
    source_var: str
    is_dynamic: bool
    coverage_note: Optional[str] = None
    description: Optional[str] = None


@dataclass
class StateBuilderConfig:
    schema_version: str
    model_version: str
    description: str
    grid: GridConfig
    temporal: TemporalConfig
    regridding: Dict[str, Any]
    missing_values: Dict[str, Any]
    variables: Dict[str, VariableConfig]
    paths: Dict[str, Path]
    raw_config_dict: Dict[str, Any] = field(default_factory=dict)


def load_config(config_path: Optional[str | Path] = None) -> StateBuilderConfig:
    """
    Load state builder configuration from a YAML file.
    If path is not provided, defaults to configs/state_builder.yaml relative to package root.
    """
    if config_path is None:
        # Default to state_builder/configs/state_builder.yaml
        pkg_root = Path(__file__).resolve().parent
        config_path = pkg_root / "configs" / "state_builder.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Parse Grid
    g = data["grid"]
    lat_c = g["latitude"]
    lon_c = g["longitude"]
    grid_cfg = GridConfig(
        spatial_reference=g.get("spatial_reference", "EPSG:4326"),
        description=g.get("description", "Antarctic Lat-Lon Grid"),
        lat_min=float(lat_c["min"]),
        lat_max=float(lat_c["max"]),
        lat_step=float(lat_c["step"]),
        lat_direction=lat_c.get("direction", "ascending"),
        lat_name=lat_c.get("coordinate_name", "latitude"),
        lat_units=lat_c.get("units", "degrees_north"),
        lon_min=float(lon_c["min"]),
        lon_max=float(lon_c["max"]),
        lon_step=float(lon_c["step"]),
        lon_convention=lon_c.get("convention", "[-180, 180)"),
        lon_name=lon_c.get("coordinate_name", "longitude"),
        lon_units=lon_c.get("units", "degrees_east"),
    )

    # Parse Temporal
    t = data["temporal"]
    tr = t.get("time_range", {})
    temporal_cfg = TemporalConfig(
        resolution=t.get("resolution", "1D"),
        frequency=t.get("frequency", "D"),
        time_zone=t.get("time_zone", "UTC"),
        format=t.get("format", "ISO-8601"),
        timestamp_anchor=t.get("timestamp_anchor", "00:00:00Z"),
        time_coordinate_name=t.get("time_coordinate_name", "time"),
        units=t.get("units", "days since 1970-01-01 00:00:00 UTC"),
        calendar=t.get("calendar", "standard"),
        max_interpolation_gap_hours=int(t.get("max_interpolation_gap_hours", 48)),
        start_date=str(tr.get("start_date", "2023-01-01")),
        end_date=str(tr.get("end_date", "2023-01-07")),
    )

    # Parse Variables
    var_dict = {}
    for k, v in data.get("variables", {}).items():
        vr = v.get("valid_range", [-np.inf, np.inf])
        var_dict[k] = VariableConfig(
            output_name=v.get("output_name", k),
            standard_name=v.get("standard_name", k),
            units=v.get("units", ""),
            valid_range=(float(vr[0]), float(vr[1])),
            dtype=v.get("dtype", "float32"),
            source_dataset=v.get("source_dataset", ""),
            source_var=v.get("source_var", ""),
            is_dynamic=bool(v.get("is_dynamic", True)),
            coverage_note=v.get("coverage_note"),
            description=v.get("description"),
        )

    # Parse Paths (resolving relative paths to workspace/package root)
    base_dir = config_path.parent.parent
    paths_dict = {}
    for pk, pv in data.get("paths", {}).items():
        p = Path(pv)
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        paths_dict[pk] = p

    return StateBuilderConfig(
        schema_version=data.get("schema_version", "1.0.0"),
        model_version=data.get("model_version", "state_builder_v1.0"),
        description=data.get("description", "Standardized Antarctic State"),
        grid=grid_cfg,
        temporal=temporal_cfg,
        regridding=data.get("regridding", {}),
        missing_values=data.get("missing_values", {}),
        variables=var_dict,
        paths=paths_dict,
        raw_config_dict=data,
    )
