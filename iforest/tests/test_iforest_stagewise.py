import numpy as np
import pandas as pd

import iforest_stagewise as stagewise
from models import lstm_autoencoder as lae


def test_stage_groups_cover_each_feature_once():
    features = [
        "1_SENSOR",
        "2_SENSOR",
        "2A_SENSOR",
        "2B_SENSOR",
        "3_SENSOR",
        "LEAK_DIFF_PRESSURE",
        "TOTAL_CONS_REQUIRED_FLOW",
        "UNPREFIXED_SENSOR",
    ]
    groups, non_stage = stagewise.feature_groups(features)
    assigned = [feature for group in stagewise.GROUP_NAMES for feature in groups[group]]
    assert len(assigned) == len(features)
    assert set(assigned) == set(features)
    assert groups["S1"] == ["1_SENSOR"]
    assert groups["S2"] == ["2_SENSOR"]
    assert groups["S2AB"] == ["2A_SENSOR", "2B_SENSOR"]
    assert groups["S3"] == ["3_SENSOR"]
    assert groups["PLANT"] == [
        "LEAK_DIFF_PRESSURE",
        "TOTAL_CONS_REQUIRED_FLOW",
        "UNPREFIXED_SENSOR",
    ]
    assert non_stage == groups["PLANT"]


def test_combined_score_is_max_of_normalized_group_scores():
    raw_scores = {
        group: np.asarray(values, dtype=float)
        for group, values in zip(
            stagewise.GROUP_NAMES,
            ([2, 1], [4, 8], [1, 4], [6, 2], [3, 5]),
        )
    }
    scales = dict(zip(stagewise.GROUP_NAMES, (2, 4, 2, 3, 5)))
    combined, normalized, winners = stagewise.combine_normalized_scores(
        raw_scores, scales
    )
    expected = np.column_stack(
        [raw_scores[group] / scales[group] for group in stagewise.GROUP_NAMES]
    )
    np.testing.assert_allclose(combined, expected.max(axis=1))
    np.testing.assert_allclose(
        np.column_stack([normalized[group] for group in stagewise.GROUP_NAMES]),
        expected,
    )
    np.testing.assert_array_equal(winners, expected.argmax(axis=1))


def test_threshold_is_calibrated_from_val_threshold_scores_only():
    val_threshold_scores = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5])
    early_stop_scores = np.asarray([10.0, 20.0])
    threshold = stagewise.threshold_from_val_threshold(val_threshold_scores)
    assert threshold == np.percentile(val_threshold_scores, 99)
    assert threshold != np.percentile(
        np.r_[early_stop_scores, val_threshold_scores], 99
    )


def test_group_windows_do_not_cross_segment_boundaries():
    n = 50
    timestamps = pd.date_range("2020-01-01", periods=n, freq="10s")
    segment_ids = np.r_[np.zeros(25, dtype=int), np.ones(25, dtype=int)]
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "label": np.zeros(n, dtype=np.int8),
            "segment_id": segment_ids,
            "1_SENSOR": np.arange(n, dtype=np.float32),
            "2_SENSOR": np.arange(n, dtype=np.float32) * 2,
        }
    )
    windows = stagewise._windows_for_group(
        frame, ["1_SENSOR", "2_SENSOR"], "synthetic"
    )
    assert len(windows.X) == 12
    for end in windows.ends:
        end_pos = frame.index[frame["timestamp"] == end][0]
        assert frame.loc[end_pos - 19:end_pos, "segment_id"].nunique() == 1


def test_attack_cohorts_are_a1_a7_dev_and_a8_a14_held_out():
    cohorts = stagewise.cohort_attacks()
    assert cohorts["DEV"] == tuple(f"A{i}" for i in range(1, 8))
    assert cohorts["HELD-OUT"] == tuple(f"A{i}" for i in range(8, 15))
    assert cohorts["ALL"] == tuple(f"A{i}" for i in range(1, 15))
    assert [stagewise.attack_cohort(f"A{i}") for i in range(1, 15)] == [
        "DEV",
    ] * 7 + ["HELD-OUT"] * 7
