"""
Unit tests for automated quality control StateValidator.
"""
import numpy as np
import pandas as pd
import xarray as xr
import pytest
from state_builder.config import load_config
from state_builder.metadata import MetadataManager
from state_builder.validation import StateValidator


@pytest.fixture
def base_valid_dataset():
    cfg = load_config()
    meta = MetadataManager(cfg)
    lats = cfg.grid.lats
    lons = cfg.grid.lons
    times = pd.date_range("2023-01-01", periods=2, freq="D").to_numpy(dtype="datetime64[ns]")

    ds = xr.Dataset(
        data_vars={
            "sic": (["time", "latitude", "longitude"], np.full((2, len(lats), len(lons)), 0.5, dtype=np.float32)),
            "sst": (["time", "latitude", "longitude"], np.full((2, len(lats), len(lons)), 273.15, dtype=np.float32)),
            "ocean_u": (["time", "latitude", "longitude"], np.full((2, len(lats), len(lons)), 0.1, dtype=np.float32)),
            "ocean_v": (["time", "latitude", "longitude"], np.full((2, len(lats), len(lons)), 0.1, dtype=np.float32)),
            "wind_u": (["time", "latitude", "longitude"], np.full((2, len(lats), len(lons)), 5.0, dtype=np.float32)),
            "wind_v": (["time", "latitude", "longitude"], np.full((2, len(lats), len(lons)), -2.0, dtype=np.float32)),
            "bathymetry": (["latitude", "longitude"], np.full((len(lats), len(lons)), -3000.0, dtype=np.float32)),
            "land_mask": (["latitude", "longitude"], np.zeros((len(lats), len(lons)), dtype=np.int8)),
            "ice_shelf_mask": (["latitude", "longitude"], np.zeros((len(lats), len(lons)), dtype=np.int8)),
            "ocean_current_valid_mask": (["latitude", "longitude"], np.ones((len(lats), len(lons)), dtype=np.int8)),
        },
        coords={
            "time": times,
            "latitude": lats,
            "longitude": lons,
        }
    )
    ds.attrs.update(meta.create_global_attributes("2023-01-01", "2023-01-02"))
    ds = meta.attach_variable_attributes(ds)
    return ds


def test_validator_passes_valid_dataset(base_valid_dataset):
    cfg = load_config()
    validator = StateValidator(cfg)
    res = validator.validate(base_valid_dataset)
    assert res.passed
    assert len(res.errors) == 0


def test_validator_detects_unphysical_sic(base_valid_dataset):
    cfg = load_config()
    validator = StateValidator(cfg)

    # Corrupt SIC to 1.5 (> 1.0)
    base_valid_dataset["sic"].values[0, 0, 0] = 1.5
    res = validator.validate(base_valid_dataset)

    assert not res.passed
    assert any("exceed valid physical range" in err for err in res.errors)


def test_validator_detects_non_monotonic_coordinates(base_valid_dataset):
    cfg = load_config()
    validator = StateValidator(cfg)

    # Break latitude monotonicity
    lats = base_valid_dataset["latitude"].values.copy()
    lats[5] = lats[3]  # Not strictly increasing
    corrupt_ds = base_valid_dataset.assign_coords(latitude=lats)

    res = validator.validate(corrupt_ds)
    assert not res.passed
    assert any("not strictly monotonic" in err for err in res.errors)
