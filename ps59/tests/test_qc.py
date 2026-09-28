"""Track-QC rule tests: each rule fires and is counted."""
import numpy as np
import pandas as pd

from ps59.physics.qc import QCConfig, clean_tracks


def _fix(berg, day, lat, lon, size=100.0):
    return {"iceberg_id": berg, "timestamp": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=day),
            "latitude": lat, "longitude": lon, "size": size}


def test_grounded_bergs_retained_by_cleaning():
    """clean_tracks is pure cleaning now: a barely-moving berg is NOT dropped
    (grounded handling is causal + per-sample in dataset.apply_inclusion)."""
    rows = []
    # grounded berg: barely moves
    for d in range(6):
        rows.append(_fix("ground", d, -70.0 + 0.001 * d, 0.0))
    # drifter: ~15 km/day east
    for d in range(6):
        rows.append(_fix("drift", d, -65.0, 0.0 + 0.4 * d))
    clean, rep = clean_tracks(pd.DataFrame(rows), QCConfig())
    assert "ground" in set(clean["iceberg_id"])          # retained, not discarded
    assert "grounded_bergs" not in rep["removed"]          # rule removed from QC


def test_duplicate_and_jump_and_gap_and_breakup():
    rows = [
        _fix("b", 0, -65.0, 0.0),
        _fix("b", 0, -65.0, 0.01),        # duplicate calendar-day
        _fix("b", 1, -65.0, 0.4),
        _fix("b", 2, -20.0, 0.4),         # unphysical jump (huge lat change)
        _fix("b", 3, -65.0, 0.8),
        _fix("b", 10, -65.0, 1.2),        # >3-day gap -> segment split
        _fix("b", 11, -65.0, 1.6, size=10.0),  # >50% size drop -> breakup split
    ]
    clean, rep = clean_tracks(pd.DataFrame(rows), QCConfig())
    assert rep["removed"]["duplicate_day_fixes"] >= 1
    assert rep["removed"]["unphysical_jump_fixes"] >= 1
    assert rep["removed"]["gap_splits"] >= 1
    assert rep["removed"]["breakup_splits"] >= 1
    assert clean["segment_id"].nunique() >= 3
