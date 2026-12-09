"""Unit tests for the 3-member ensemble combination logic (synthetic data only).

No real artifacts are read here: every test builds small in-memory frames and checks alignment,
OR-vote, z-score standardisation (fit on normal rows only) and the weighted average.
"""

import numpy as np
import pandas as pd
import pytest

from models import ensemble as ens


def _frame(timestamps, labels, scores):
    return pd.DataFrame({
        "timestamp": pd.to_datetime(list(timestamps)),
        "label": list(labels),
        "score": list(scores),
    })


def test_align_inner_join_drops_non_shared_timestamps():
    a = _frame(["2020-01-01 00:00:00", "2020-01-01 00:00:10", "2020-01-01 00:00:20"], [0, 0, 1], [1.0, 2.0, 3.0])
    b = _frame(["2020-01-01 00:00:10", "2020-01-01 00:00:20", "2020-01-01 00:00:30"], [0, 1, 0], [4.0, 5.0, 6.0])
    aligned, info = ens.align_by_timestamp({"sensorreg": a, "lstmae": b})
    # only the two shared timestamps survive the inner join
    assert list(aligned["timestamp"]) == list(pd.to_datetime(["2020-01-01 00:00:10", "2020-01-01 00:00:20"]))
    assert info["aligned_windows"] == 2
    assert set(aligned.columns) == {"timestamp", "label", "score_sensorreg", "score_lstmae"}


def test_align_keeps_canonical_label_and_counts_benign_lstmfc_edge_disagreement():
    ts = ["2020-01-01 00:00:00", "2020-01-01 00:00:10"]
    sr = _frame(ts, [0, 1], [1.0, 2.0])
    ae = _frame(ts, [0, 1], [1.0, 2.0])
    # lstmfc (longer window) flags the first window as attack where the size-20 members do not.
    fc = _frame(ts, [1, 1], [5.0, 6.0])
    aligned, info = ens.align_by_timestamp({"sensorreg": sr, "lstmae": ae, "lstmfc": fc})
    # canonical (size-20) label wins -> first row stays 0
    assert list(aligned["label"]) == [0, 1]
    assert info["label_disagreements"] == 1


def test_align_raises_when_canonical_members_disagree():
    ts = ["2020-01-01 00:00:00", "2020-01-01 00:00:10"]
    sr = _frame(ts, [0, 1], [1.0, 2.0])
    ae = _frame(ts, [1, 1], [1.0, 2.0])   # size-20 members must agree; here they do not
    with pytest.raises(ValueError):
        ens.align_by_timestamp({"sensorreg": sr, "lstmae": ae})


def test_or_vote_flags_if_any_member_exceeds_its_threshold():
    aligned = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10", "2020-01-01 00:00:20"]),
        "label": [0, 1, 0],
        "score_a": [0.1, 0.9, 0.2],
        "score_b": [0.9, 0.1, 0.2],
    })
    flags = ens.or_vote(aligned, {"a": 0.5, "b": 0.5})
    # row0: b over; row1: a over; row2: neither
    assert list(flags) == [True, True, False]


def _vote_frame():
    # three members, four windows with 0,1,2,3 members over their (0.5) threshold respectively.
    return pd.DataFrame({
        "timestamp": pd.to_datetime([f"2020-01-01 00:00:{10*i:02d}" for i in range(4)]),
        "label": [0, 0, 1, 1],
        "score_a": [0.1, 0.9, 0.9, 0.9],
        "score_b": [0.1, 0.1, 0.9, 0.9],
        "score_c": [0.1, 0.1, 0.1, 0.9],
    })


def test_vote_count_counts_members_over_their_thresholds():
    thresholds = {"a": 0.5, "b": 0.5, "c": 0.5}
    assert list(ens.vote_count(_vote_frame(), thresholds)) == [0, 1, 2, 3]


def test_k_of_n_vote_k1_equals_or_vote():
    aligned = _vote_frame()
    thresholds = {"a": 0.5, "b": 0.5, "c": 0.5}
    np.testing.assert_array_equal(ens.k_of_n_vote(aligned, thresholds, 1),
                                  ens.or_vote(aligned, thresholds))
    # k=1 flags every window where at least one member is over
    assert list(ens.k_of_n_vote(aligned, thresholds, 1)) == [False, True, True, True]


def test_k_of_n_vote_majority_and_unanimous():
    aligned = _vote_frame()
    thresholds = {"a": 0.5, "b": 0.5, "c": 0.5}
    assert list(ens.k_of_n_vote(aligned, thresholds, 2)) == [False, False, True, True]
    assert list(ens.k_of_n_vote(aligned, thresholds, 3)) == [False, False, False, True]


def test_k_of_n_vote_rejects_out_of_range_k():
    aligned = _vote_frame()
    thresholds = {"a": 0.5, "b": 0.5, "c": 0.5}
    for bad_k in (0, 4):
        with pytest.raises(ValueError):
            ens.k_of_n_vote(aligned, thresholds, bad_k)


def test_zscore_stats_fit_on_normal_rows_only():
    aligned_val = pd.DataFrame({
        "timestamp": pd.to_datetime([f"2020-01-01 00:00:{10*i:02d}" for i in range(4)]),
        "label": [0, 0, 0, 1],                 # last row is attack and must be ignored by the fit
        "score_a": [1.0, 3.0, 5.0, 1000.0],
    })
    stats = ens.zscore_stats(aligned_val)
    normal = np.array([1.0, 3.0, 5.0])
    assert stats["a"]["mean"] == pytest.approx(normal.mean())
    assert stats["a"]["std"] == pytest.approx(normal.std(ddof=0))


def test_standardize_uses_given_stats():
    aligned = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10"]),
        "label": [0, 1],
        "score_a": [2.0, 6.0],
    })
    stats = {"a": {"mean": 2.0, "std": 2.0}}
    z = ens.standardize(aligned, stats)
    np.testing.assert_allclose(z["a"], [(2.0 - 2.0) / 2.0, (6.0 - 2.0) / 2.0])


def test_zscore_degenerate_std_falls_back_to_one():
    aligned_val = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10"]),
        "label": [0, 0],
        "score_a": [4.0, 4.0],                 # zero variance
    })
    stats = ens.zscore_stats(aligned_val)
    assert stats["a"]["std"] == 1.0


def test_weighted_average_equal_weights_matches_mean_of_zscores():
    aligned = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10"]),
        "label": [0, 1],
        "score_a": [2.0, 4.0],
        "score_b": [0.0, 10.0],
    })
    stats = {"a": {"mean": 2.0, "std": 2.0}, "b": {"mean": 0.0, "std": 5.0}}
    combined = ens.weighted_average(aligned, {"a": 1.0, "b": 1.0}, stats)
    za = (aligned["score_a"].to_numpy() - 2.0) / 2.0
    zb = (aligned["score_b"].to_numpy() - 0.0) / 5.0
    np.testing.assert_allclose(combined, (za + zb) / 2.0)


def test_weighted_average_weights_normalized_to_sum_one():
    aligned = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00:00"]),
        "label": [0],
        "score_a": [4.0],
        "score_b": [4.0],
    })
    stats = {"a": {"mean": 0.0, "std": 1.0}, "b": {"mean": 0.0, "std": 1.0}}
    # both z == 4; any positive equal-ratio weights give the same normalised combination
    c1 = ens.weighted_average(aligned, {"a": 1.0, "b": 1.0}, stats)
    c2 = ens.weighted_average(aligned, {"a": 10.0, "b": 10.0}, stats)
    np.testing.assert_allclose(c1, c2)
    np.testing.assert_allclose(c1, [4.0])


def test_weighted_average_rejects_nonpositive_weight_sum():
    aligned = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00:00"]),
        "label": [0],
        "score_a": [1.0],
    })
    stats = {"a": {"mean": 0.0, "std": 1.0}}
    with pytest.raises(ValueError):
        ens.weighted_average(aligned, {"a": 0.0}, stats)
