"""Dataset construction + leakage-proof split tests."""
import numpy as np
import pandas as pd

from ps59.physics import dataset


def _clean_df():
    rows = []
    # bergs spanning 2020-2023 with daily fixes so all leads are supported
    specs = [("b1", "2020-01-01"), ("b2", "2020-06-01"), ("b3", "2021-03-01"),
             ("b4", "2022-02-01"), ("b5", "2022-09-01"), ("b6", "2023-05-01")]
    for berg, start in specs:
        t0 = pd.Timestamp(start, tz="UTC")
        for d in range(12):
            rows.append({"iceberg_id": berg, "segment_id": f"{berg}#0",
                         "timestamp": t0 + pd.Timedelta(days=d),
                         "latitude": -65.0 + 0.1 * d, "longitude": 0.0 + 0.2 * d,
                         "size": 100.0})
    return pd.DataFrame(rows)


def test_samples_have_all_leads():
    samples, segments = dataset.build_samples(_clean_df())
    assert set(samples["lead_days"].unique()) == set(dataset.DEFAULT_LEADS)
    assert len(segments) == 6
    # target is strictly lead days after origin
    row = samples.iloc[0]
    assert (pd.Timestamp(row["target_time"]) - pd.Timestamp(row["origin_time"])).days == row["lead_days"]


def test_all_regimes_leakage_free():
    samples, _ = dataset.build_samples(_clean_df())
    for regime in ("time", "iceberg", "combined"):
        train, test = dataset.split(samples, regime)
        dataset.assert_no_leakage(train, test, regime)  # raises on leak
        if regime in ("iceberg", "combined"):
            assert not (set(train["iceberg_id"]) & set(test["iceberg_id"]))


def test_time_split_respects_boundary():
    samples, _ = dataset.build_samples(_clean_df())
    train, test = dataset.split(samples, "time")
    assert train["target_year"].max() <= 2021
    assert test["origin_year"].min() >= 2022
