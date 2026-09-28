"""
Iceberg Observations Adapter — BYU/NIC Antarctic Iceberg Database.

REAL format (data/stats_database_v7.1/, verified — see docs/data_inventory.md):
one CSV per named iceberg (``a23a.csv`` -> id ``a23a``) with columns
``date`` (YYYYDDD), ``date_gap``, ``disp`` (km since prev fix), ``flags``,
``lat``, ``lon``, ``mask``, ``size`` (km^2), ``vel_angle`` (heading deg).

``load`` handles ONE real CSV (id from filename); ``load_database`` ingests a
whole directory into a single tidy frame. A legacy path is kept for files that
already carry ``iceberg_id`` + timestamp columns (mock/other sources).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


def _parse_yyyyddd(series: pd.Series) -> pd.Series:
    """Parse BYU ``YYYYDDD`` integer dates (e.g. 2017244) -> tz-aware UTC datetimes."""
    s = series.astype("Int64").astype(str).str.zfill(7)
    return pd.to_datetime(s, format="%Y%j", utc=True)


class IcebergAdapter:
    """Adapter for the BYU/NIC Antarctic Iceberg Database (v7.1 cleaned tracks)."""

    REAL_COLUMNS = {"date", "lat", "lon"}

    @staticmethod
    def load(file_path: Path | str, max_speed_kmh: float = 15.0,
             iceberg_id: Optional[str] = None) -> Dict[str, Any]:
        p = Path(file_path)
        df = pd.read_csv(p)
        cols = set(df.columns)

        if IcebergAdapter.REAL_COLUMNS.issubset(cols) and "iceberg_id" not in cols:
            # ---- REAL BYU v7.1 per-berg file ----
            berg = iceberg_id or p.stem
            df = df.rename(columns={"lat": "latitude", "lon": "longitude"})
            df["iceberg_id"] = berg
            df["timestamp"] = _parse_yyyyddd(df["date"])
            # Preserve native track quantities.
            for c in ("disp", "size", "vel_angle", "date_gap", "flags", "mask"):
                if c not in df.columns:
                    df[c] = np.nan
        else:
            # ---- Legacy / mock path ----
            for c in ("iceberg_id", "latitude", "longitude"):
                if c not in df.columns:
                    raise ValueError(f"Missing required iceberg column: {c}")
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            elif "year" in df.columns and "day_of_year" in df.columns:
                df["timestamp"] = pd.to_datetime(
                    df["year"].astype(str) + df["day_of_year"].astype(str),
                    format="%Y%j", utc=True,
                )
            else:
                raise ValueError("Unable to determine timestamp from columns.")

        df = df.sort_values(by=["iceberg_id", "timestamp"]).reset_index(drop=True)

        # Coordinate bounds check for Antarctic domain.
        coord_valid = (
            (df["latitude"] <= -40.0) & (df["latitude"] >= -90.0)
            & (df["longitude"] >= -180.0) & (df["longitude"] <= 180.0)
        )
        invalid_coords_count = int((~coord_valid).sum())

        anomalies = IcebergAdapter._detect_jumps(df, max_speed_kmh)

        return {
            "records": df,
            "total_observations": len(df),
            "unique_icebergs": int(df["iceberg_id"].nunique()),
            "invalid_coords_count": invalid_coords_count,
            "anomalies_detected": anomalies,
            "provenance": {
                "source_dataset": "BYU/NIC Antarctic Iceberg Database v7.1",
                "file_name": p.name,
                "coverage": "Southern Ocean (Antarctic domain)",
            },
        }

    @staticmethod
    def load_database(dir_path: Path | str, pattern: str = "*.csv",
                      max_speed_kmh: float = 15.0,
                      time_start: Optional[str] = None,
                      time_end: Optional[str] = None) -> Dict[str, Any]:
        """Load every per-berg CSV in a directory into one tidy frame.

        Skips editor lock/temp files (``#*.csv#``). Optional [time_start, time_end]
        (inclusive) filters fixes AFTER parsing — useful to restrict to 2020-2023.
        """
        d = Path(dir_path)
        files = [f for f in sorted(d.glob(pattern)) if not f.name.startswith("#")]
        frames: List[pd.DataFrame] = []
        for f in files:
            try:
                frames.append(IcebergAdapter.load(f, max_speed_kmh=max_speed_kmh)["records"])
            except Exception:
                continue
        if not frames:
            raise ValueError(f"No usable iceberg CSVs under {d}")
        df = pd.concat(frames, ignore_index=True)

        if time_start is not None:
            df = df[df["timestamp"] >= pd.Timestamp(time_start, tz="UTC")]
        if time_end is not None:
            df = df[df["timestamp"] <= pd.Timestamp(time_end, tz="UTC")]
        df = df.sort_values(["iceberg_id", "timestamp"]).reset_index(drop=True)

        return {
            "records": df,
            "total_observations": len(df),
            "unique_icebergs": int(df["iceberg_id"].nunique()),
            "n_files": len(files),
            "time_range": (
                (df["timestamp"].min().isoformat(), df["timestamp"].max().isoformat())
                if len(df) else (None, None)
            ),
            "provenance": {
                "source_dataset": "BYU/NIC Antarctic Iceberg Database v7.1",
                "directory": str(d),
                "n_bergs": int(df["iceberg_id"].nunique()),
            },
        }

    @staticmethod
    def _detect_jumps(df: pd.DataFrame, max_speed_kmh: float) -> List[Dict[str, Any]]:
        anomalies: List[Dict[str, Any]] = []
        for iceberg_id, group in df.groupby("iceberg_id"):
            if len(group) < 2:
                continue
            group = group.sort_values("timestamp")
            time_diff_hours = group["timestamp"].diff().dt.total_seconds() / 3600.0
            dlat = group["latitude"].diff() * 111.0
            dlon = group["longitude"].diff() * 111.0 * np.cos(np.radians(group["latitude"]))
            dist_km = np.sqrt(dlat ** 2 + dlon ** 2)
            speeds = dist_km / time_diff_hours
            jump_mask = speeds > max_speed_kmh
            if jump_mask.any():
                for idx in group[jump_mask].index:
                    anomalies.append({
                        "iceberg_id": iceberg_id,
                        "timestamp": group.loc[idx, "timestamp"].isoformat(),
                        "speed_kmh": float(speeds.loc[idx]),
                        "row_index": int(idx),
                    })
        return anomalies
