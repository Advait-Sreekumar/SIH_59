"""Build (berg, t0, lead) prediction samples and leakage-proof train/test splits.

Daily fixes mean leads are in *days*. Each sample pairs an origin fix at day d
with the same segment's fix at day d+lead (exact-day match — gaps simply yield
fewer samples). Baselines that need recent motion read it from the per-segment
history arrays, never from anything at or after the target.

Three split regimes are provided, each disjoint by construction:
  - time     : train = origin years 2020-2021, test = 2022-2023
  - iceberg  : deterministic berg partition (seed 59), test bergs unseen in train
  - combined : unseen bergs AND later period (the headline regime)
Samples that straddle the 2021/2022 boundary (origin before, target after) are
dropped from the time/combined regimes so the split is strict.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

DEFAULT_LEADS = (1, 2, 3, 5, 7)
TRAIN_YEARS = (2020, 2021)
TEST_YEARS = (2022, 2023)


def build_samples(clean_df: pd.DataFrame, leads=DEFAULT_LEADS
                  ) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """Return (samples_df, segments). ``segments[seg]`` holds sorted lat/lon/day arrays."""
    segments: Dict[str, Dict[str, np.ndarray]] = {}
    rows: List[Dict[str, Any]] = []

    for seg, g in clean_df.groupby("segment_id", sort=False):
        g = g.sort_values("timestamp")
        lat = g["latitude"].to_numpy(float)
        lon = g["longitude"].to_numpy(float)
        t = pd.to_datetime(g["timestamp"].to_numpy())
        day = (t.view("int64") // (86_400 * 1_000_000_000)).astype(np.int64)  # days since epoch
        size = g["size"].to_numpy(float) if "size" in g else np.full(len(g), np.nan)
        berg = g["iceberg_id"].iloc[0]
        segments[seg] = {"lat": lat, "lon": lon, "day": day, "time": t.values, "iceberg_id": berg}
        day_to_pos = {int(d): i for i, d in enumerate(day)}

        for i in range(len(g)):
            for L in leads:
                tgt = day_to_pos.get(int(day[i]) + int(L))
                if tgt is None:
                    continue
                rows.append({
                    "iceberg_id": berg, "segment_id": seg, "origin_pos": i,
                    "origin_time": t[i], "origin_lat": lat[i], "origin_lon": lon[i],
                    "lead_days": int(L),
                    "target_time": t[tgt], "target_lat": lat[tgt], "target_lon": lon[tgt],
                    "origin_size": size[i],
                })
    samples = pd.DataFrame(rows)
    if len(samples):
        samples["origin_year"] = pd.to_datetime(samples["origin_time"]).dt.year
        samples["target_year"] = pd.to_datetime(samples["target_time"]).dt.year
    return samples, segments


def _berg_is_test(berg: str, seed: int, test_pct: int) -> bool:
    h = hashlib.sha1(f"{seed}:{berg}".encode()).hexdigest()
    return (int(h[:8], 16) % 100) < test_pct


def berg_test_set(bergs, seed: int = 59, test_pct: int = 30) -> set:
    return {b for b in set(bergs) if _berg_is_test(b, seed, test_pct)}


def split(samples: pd.DataFrame, regime: str, seed: int = 59, test_pct: int = 30
          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) for regime in {time, iceberg, combined}. Leakage-proof."""
    s = samples
    if regime == "time":
        train = s[s["target_year"].isin(TRAIN_YEARS)]
        test = s[s["origin_year"].isin(TEST_YEARS)]
    elif regime == "iceberg":
        test_bergs = berg_test_set(s["iceberg_id"], seed, test_pct)
        train = s[~s["iceberg_id"].isin(test_bergs)]
        test = s[s["iceberg_id"].isin(test_bergs)]
    elif regime == "combined":
        test_bergs = berg_test_set(s["iceberg_id"], seed, test_pct)
        train = s[(~s["iceberg_id"].isin(test_bergs)) & (s["target_year"].isin(TRAIN_YEARS))]
        test = s[(s["iceberg_id"].isin(test_bergs)) & (s["origin_year"].isin(TEST_YEARS))]
    else:
        raise ValueError(f"unknown regime {regime!r}")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def assert_no_leakage(train: pd.DataFrame, test: pd.DataFrame, regime: str) -> None:
    """Raise AssertionError if the split leaks bergs or time across train/test."""
    if regime in ("iceberg", "combined"):
        overlap = set(train["iceberg_id"]) & set(test["iceberg_id"])
        assert not overlap, f"berg leakage in {regime}: {sorted(overlap)[:5]}"
    if regime in ("time", "combined"):
        if len(train) and len(test):
            assert train["target_year"].max() < test["origin_year"].min(), \
                f"time leakage in {regime}: train target year overlaps test origin year"
