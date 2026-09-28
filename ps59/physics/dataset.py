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

from ps59.geo import geodesic_km

DEFAULT_LEADS = (1, 2, 3, 5, 7)
TRAIN_YEARS = (2020, 2021)
TEST_YEARS = (2022, 2023)

# Causal grounded/stationary filter (see docs/LIMITATIONS.md). A sample is kept
# only if the berg was drifting in the *trailing* window ending at the origin —
# information available at or before t0, never after it. Default chosen on the
# train split; robustness shown by the sensitivity sweep in the M2 report.
INCLUDE_THRESHOLD_KMDAY = 1.0
INCLUDE_WINDOW_DAYS = 5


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


# ---------------------------------------------------------------------------
# Causal grounded/stationary inclusion (M3). Everything below reads motion only
# at or before the origin fix, so which samples are kept never depends on the
# future. See docs/LIMITATIONS.md and the sensitivity sweep in the M2 report.
# ---------------------------------------------------------------------------

def _segment_cum_path(seg: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Cumulative geodesic path length (km) at each fix and the fix days."""
    lat, lon = seg["lat"], seg["lon"]
    day = seg["day"].astype(float)
    if len(lat) < 2:
        return np.zeros(len(lat)), day
    step = geodesic_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    cum = np.concatenate([[0.0], np.cumsum(step)])
    return cum, day


def trailing_speed(samples: pd.DataFrame, segments: Dict[str, Dict[str, np.ndarray]],
                   window_days: int = INCLUDE_WINDOW_DAYS) -> np.ndarray:
    """Mean daily drift speed (km/day) over the trailing ``window_days`` ending at
    each sample's origin fix, using ONLY fixes at/before the origin.

    Returns an array aligned to ``samples`` rows; ``NaN`` where the origin has no
    prior fix inside the window (so nothing at or after t0 is ever consulted).
    """
    cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        sid: _segment_cum_path(seg) for sid, seg in segments.items()}
    seg_ids = samples["segment_id"].to_numpy()
    pos = samples["origin_pos"].to_numpy()
    out = np.full(len(samples), np.nan)
    for r in range(len(samples)):
        cum, day = cache[seg_ids[r]]
        i = int(pos[r])
        if i == 0:
            continue  # first fix of the segment -> no trailing history
        lo = i
        while lo > 0 and (day[i] - day[lo - 1]) <= window_days:
            lo -= 1
        if lo >= i:
            continue  # no prior fix within the window
        elapsed = day[i] - day[lo]
        if elapsed <= 0:
            continue
        out[r] = (cum[i] - cum[lo]) / elapsed
    return out


def apply_inclusion(samples: pd.DataFrame, segments: Dict[str, Dict[str, np.ndarray]],
                    threshold_kmday: float = INCLUDE_THRESHOLD_KMDAY,
                    window_days: int = INCLUDE_WINDOW_DAYS) -> pd.DataFrame:
    """Keep only samples whose trailing-window drift speed >= ``threshold_kmday``.

    Causal: samples with no trailing history (``NaN`` speed) are dropped because
    we cannot assess them without looking ahead. Adds a ``trailing_speed_kmday``
    column to the returned frame.
    """
    spd = trailing_speed(samples, segments, window_days)
    keep = spd >= threshold_kmday  # NaN >= threshold is False -> excluded
    out = samples.loc[keep].copy()
    out["trailing_speed_kmday"] = spd[keep]
    return out.reset_index(drop=True)


def grounded_bergs(samples: pd.DataFrame, segments: Dict[str, Dict[str, np.ndarray]],
                   window_days: int = INCLUDE_WINDOW_DAYS,
                   min_kmday: float = 0.5) -> list:
    """Bergs that never reach ``min_kmday`` in any trailing window — the
    'effectively grounded' set, reported separately (not silently discarded).
    Descriptive only, and still computed from past-only trailing motion.
    """
    spd = trailing_speed(samples, segments, window_days)
    df = samples[["iceberg_id"]].copy()
    df["spd"] = spd
    peak = df.groupby("iceberg_id")["spd"].max()
    grounded = peak[(peak.isna()) | (peak < min_kmday)].index.tolist()
    return sorted(grounded)
