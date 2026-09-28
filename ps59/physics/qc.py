"""Track quality-control for the BYU/NIC iceberg tracks.

Every rule is explicit and *counted* — the QC report says how many bergs and
fixes each rule removes, so the dataset shrinkage is auditable rather than
hand-wavy. QC here is pure *cleaning*: deduplication, unphysical-jump removal
and segmentation at gaps / break-ups. It does **not** drop grounded bergs.

Grounded/stationary handling moved (M3): the old whole-track median-speed rule
looked at a berg's *entire* track — including fixes after t0 — to decide whether
to keep it, which both threw away ~69% of fixes and used the future to select
samples. It is replaced by a *causal, per-sample* trailing-window inclusion rule
in ``ps59.physics.dataset`` (``apply_inclusion``) that only ever reads motion at
or before t0. See docs/LIMITATIONS.md and FUTURE_WORK.md.

Output: a cleaned frame with a ``segment_id`` (a berg's track is split at large
time gaps and at break-up events, so no sample ever spans a discontinuity), plus
a structured report dict.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
import pandas as pd

from ps59.geo import geodesic_km


@dataclass
class QCConfig:
    max_speed_kmday: float = 100.0   # drift faster than this is unphysical for a daily fix
    gap_max_days: float = 3.0        # split a track when consecutive fixes are >3 days apart
    breakup_size_drop: float = 0.5   # >50% size drop between fixes = break-up -> split


def clean_tracks(df: pd.DataFrame, config: QCConfig | None = None
                 ) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply QC rules to the tidy multi-berg frame; return (clean_df, report)."""
    cfg = config or QCConfig()
    rep: Dict[str, Any] = {"config": cfg.__dict__.copy(),
                           "input": {"bergs": int(df["iceberg_id"].nunique()),
                                     "fixes": int(len(df))},
                           "removed": {}}
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["day"] = df["timestamp"].dt.floor("D")

    # 1) Duplicate (berg, calendar-day) fixes -> keep first.
    before = len(df)
    df = df.sort_values(["iceberg_id", "timestamp"]).drop_duplicates(["iceberg_id", "day"], keep="first")
    rep["removed"]["duplicate_day_fixes"] = int(before - len(df))

    # 2) Unphysical jumps -> drop the arriving fix. One forward pass per berg.
    keep_idx = []
    n_jump = 0
    for _, g in df.groupby("iceberg_id", sort=False):
        g = g.sort_values("timestamp")
        last_lat = last_lon = last_t = None
        for idx, row in g.iterrows():
            if last_lat is None:
                keep_idx.append(idx); last_lat, last_lon, last_t = row["latitude"], row["longitude"], row["timestamp"]
                continue
            dt = (row["timestamp"] - last_t).total_seconds() / 86400.0
            spd = geodesic_km(last_lat, last_lon, row["latitude"], row["longitude"]) / dt if dt > 0 else np.inf
            if spd > cfg.max_speed_kmday:
                n_jump += 1
                continue  # drop this fix, keep previous anchor
            keep_idx.append(idx); last_lat, last_lon, last_t = row["latitude"], row["longitude"], row["timestamp"]
    df = df.loc[keep_idx].sort_values(["iceberg_id", "timestamp"])
    rep["removed"]["unphysical_jump_fixes"] = int(n_jump)

    # 3) Segment by time gap and by break-up (large size drop).
    seg_ids = []
    n_gap_splits = 0
    n_breakups = 0
    for berg, g in df.groupby("iceberg_id", sort=False):
        g = g.sort_values("timestamp")
        seg = 0
        prev_t = prev_size = None
        for _, row in g.iterrows():
            if prev_t is not None:
                gap = (row["timestamp"] - prev_t).total_seconds() / 86400.0
                new_seg = False
                if gap > cfg.gap_max_days:
                    new_seg = True; n_gap_splits += 1
                if (prev_size is not None and pd.notna(prev_size) and pd.notna(row["size"])
                        and prev_size > 0 and row["size"] < (1 - cfg.breakup_size_drop) * prev_size):
                    new_seg = True; n_breakups += 1
                if new_seg:
                    seg += 1
            seg_ids.append(f"{berg}#{seg}")
            prev_t, prev_size = row["timestamp"], row["size"]
    df["segment_id"] = seg_ids
    rep["removed"]["gap_splits"] = int(n_gap_splits)
    rep["removed"]["breakup_splits"] = int(n_breakups)

    # NOTE (M3): grounded/stationary bergs are NOT dropped here. Inclusion is
    # decided per-sample and causally by ps59.physics.dataset.apply_inclusion,
    # which reads only trailing motion at/before t0. clean_tracks stays pure
    # cleaning + segmentation so the same clean frame feeds every inclusion rule
    # in the sensitivity sweep.
    rep["output"] = {"bergs": int(df["iceberg_id"].nunique()),
                     "segments": int(df["segment_id"].nunique()),
                     "fixes": int(len(df))}
    df = df.sort_values(["segment_id", "timestamp"]).reset_index(drop=True)
    return df, rep
