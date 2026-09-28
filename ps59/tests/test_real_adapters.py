"""Real-data adapter tests. Skipped automatically if data/ is not present.

These guard the REAL-format handling that the mock tests cannot exercise:
BYU YYYYDDD parsing + id-from-filename, and NSIDC SIC projected-xy reprojection.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "Code"))

from state_builder.adapters.iceberg import IcebergAdapter
from state_builder.adapters.sea_ice import SeaIceAdapter
from state_builder.preprocessing.spatial import SpatialAligner

DATA = _REPO / "data"
SIC_FILE = DATA / "sic" / "sic_pss25_20200101-20201231_v06r00.nc"
BERG_DIR = DATA / "stats_database_v7.1"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="real data/ not present")


@pytest.mark.skipif(not BERG_DIR.exists(), reason="BYU tracks not present")
def test_byu_iceberg_real_format():
    r = IcebergAdapter.load(BERG_DIR / "a23a.csv")
    df = r["records"]
    assert df["iceberg_id"].iloc[0] == "a23a"           # id from filename
    assert str(df["timestamp"].dt.tz) == "UTC"          # YYYYDDD parsed to UTC
    assert df["timestamp"].iloc[0].year >= 1989
    assert {"disp", "size", "vel_angle"}.issubset(df.columns)


@pytest.mark.skipif(not BERG_DIR.exists(), reason="BYU tracks not present")
def test_byu_database_time_filter():
    db = IcebergAdapter.load_database(BERG_DIR, time_start="2020-01-01", time_end="2023-12-31")
    assert db["unique_icebergs"] > 0
    assert db["records"]["timestamp"].min().year >= 2020


@pytest.mark.skipif(not SIC_FILE.exists(), reason="NSIDC SIC not present")
def test_sic_projected_xy_reprojects_and_regrids():
    r = SeaIceAdapter.load_sic(SIC_FILE)
    assert r["is_2d_coords"] and r["lats"].ndim == 2
    assert -90.0 <= float(np.nanmin(r["lats"])) and float(np.nanmax(r["lats"])) <= -39.0
    grid = SpatialAligner().regrid_polar_stereo(r["data"][181], r["lats"], r["lons"])
    assert grid.shape == (121, 1440)
    assert float(np.nanmin(grid)) >= 0.0 and float(np.nanmax(grid)) <= 1.0
