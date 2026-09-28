"""
Unit tests for each dataset adapter independently.
Tests:
- SeaIceAdapter (SIC, SIT)
- OceanAdapter (SST, GLORYS currents)
- AtmosphereAdapter (ERA5 wind, temp, pressure)
- IcebergAdapter (BYU/NIC tracks, coordinates, jump anomaly detection)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import pytest

from state_builder.adapters.sea_ice import SeaIceAdapter
from state_builder.adapters.ocean import OceanAdapter
from state_builder.adapters.atmosphere import AtmosphereAdapter
from state_builder.adapters.iceberg import IcebergAdapter
from state_builder.mock_generator import generate_mock_raw_datasets


@pytest.fixture(scope="module")
def mock_raw_dir(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("raw_data")
    generate_mock_raw_datasets(out_dir, days=3, seed=42)
    return out_dir


def test_sea_ice_adapter(mock_raw_dir):
    sic_files = list(mock_raw_dir.glob("*seaice_conc*"))
    assert len(sic_files) > 0

    res = SeaIceAdapter.load_sic(sic_files[0])
    assert res["variable"] == "sic"
    assert res["units"] == "fraction"
    assert res["data"].shape[0] == 3
    # Check that flag values (>1.0) were filtered to NaN
    assert not np.any(res["data"] > 1.0)
    assert not np.any(res["data"] < 0.0)


def test_ocean_adapter_sst(mock_raw_dir):
    sst_files = list(mock_raw_dir.glob("*OSTIA*"))
    assert len(sst_files) > 0

    res = OceanAdapter.load_sst(sst_files[0])
    assert res["variable"] == "sst"
    assert res["units"] == "K"
    # Unphysical values < 200 K must be filtered to NaN
    assert not np.any(res["data"] < 200.0)


def test_ocean_adapter_currents(mock_raw_dir):
    cur_files = list(mock_raw_dir.glob("*glorys*"))
    assert len(cur_files) > 0

    res = OceanAdapter.load_currents(cur_files[0])
    assert res["variable_u"] == "ocean_u"
    assert res["variable_v"] == "ocean_v"
    assert res["units"] == "m s-1"
    # South of 80°S is NaN in GLORYS mock
    cutoff_lats = res["lats"] < -80.0
    assert np.isnan(res["data_u"][:, cutoff_lats, :]).all()


def test_atmosphere_adapter(mock_raw_dir):
    atm_files = list(mock_raw_dir.glob("*era5*"))
    assert len(atm_files) > 0

    res = AtmosphereAdapter.load(atm_files[0])
    assert res["wind_u"] is not None
    assert res["wind_v"] is not None
    assert res["units"]["wind_u"] == "m s-1"
    # Verify hourly times length = 3 days * 24h = 72
    assert len(res["times"]) == 72


def test_iceberg_adapter(mock_raw_dir):
    ice_files = list(mock_raw_dir.glob("*iceberg*"))
    assert len(ice_files) > 0

    res = IcebergAdapter.load(ice_files[0])
    assert res["total_observations"] > 0
    assert res["unique_icebergs"] >= 3
    assert res["invalid_coords_count"] == 0
    assert "iceberg_id" in res["records"].columns
    assert "timestamp" in res["records"].columns
