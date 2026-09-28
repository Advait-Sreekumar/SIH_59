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


def _moving_and_grounded():
    rows = []
    t0 = pd.Timestamp("2020-01-01", tz="UTC")
    for d in range(8):  # drifter ~14 km/day east
        rows.append({"iceberg_id": "drift", "segment_id": "drift#0",
                     "timestamp": t0 + pd.Timedelta(days=d),
                     "latitude": -65.0, "longitude": 0.0 + 0.3 * d, "size": 100.0})
    for d in range(8):  # grounded ~0.06 km/day
        rows.append({"iceberg_id": "ground", "segment_id": "ground#0",
                     "timestamp": t0 + pd.Timedelta(days=d),
                     "latitude": -70.0 + 0.0005 * d, "longitude": 0.0, "size": 100.0})
    return dataset.build_samples(pd.DataFrame(rows))


def test_apply_inclusion_drops_grounded_keeps_drifter():
    samples, segments = _moving_and_grounded()
    kept = dataset.apply_inclusion(samples, segments, threshold_kmday=1.0, window_days=5)
    assert set(kept["iceberg_id"]) == {"drift"}
    assert (kept["trailing_speed_kmday"] >= 1.0).all()
    assert "ground" in dataset.grounded_bergs(samples, segments, window_days=5, min_kmday=0.5)


def test_first_fix_has_no_trailing_history():
    samples, segments = _moving_and_grounded()
    first = samples[(samples["segment_id"] == "drift#0") & (samples["origin_pos"] == 0)].iloc[[0]]
    assert np.isnan(dataset.trailing_speed(first, segments, window_days=5)[0])


def test_inclusion_rule_uses_only_past_data():
    """The causal contract: changing any fix AT OR AFTER the origin must not
    change a sample's trailing speed; changing a PAST fix must."""
    import copy
    samples, segments = _moving_and_grounded()
    row = samples[(samples["segment_id"] == "drift#0") & (samples["origin_pos"] == 4)].iloc[[0]]
    base = dataset.trailing_speed(row, segments, window_days=5)[0]
    assert not np.isnan(base)

    future = copy.deepcopy(segments)         # teleport every fix after the origin
    future["drift#0"]["lat"][5:] = -20.0
    future["drift#0"]["lon"][5:] = 170.0
    assert np.isclose(base, dataset.trailing_speed(row, future, window_days=5)[0])

    past = copy.deepcopy(segments)           # flatten the trailing window
    past["drift#0"]["lat"][:4] = -65.0
    past["drift#0"]["lon"][:4] = 0.0
    assert not np.isclose(base, dataset.trailing_speed(row, past, window_days=5)[0])
