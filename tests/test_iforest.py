import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import baseline_iforest as iforest
import preprocess
from models import lstm_autoencoder as lae


def _frame(
    values: np.ndarray,
    start: str = "2020-01-01",
    segment_ids: np.ndarray | None = None,
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=len(values), freq="10s")
    if segment_ids is None:
        segment_ids = np.zeros(len(values), dtype=np.int32)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "label": np.zeros(len(values), dtype=np.int8),
            "segment_id": segment_ids,
            "sensor": values.astype(np.float32),
        }
    )


def test_injected_outlier_window_scores_above_normal_windows():
    rng = np.random.default_rng(42)
    train = rng.normal(0, 0.1, size=(100, 20, 2)).astype(np.float32)
    forest = IsolationForest(
        n_estimators=100, random_state=42, n_jobs=1, contamination="auto"
    )
    forest.fit(preprocess.flatten_window_summary(train))
    normal = np.zeros((1, 20, 2), dtype=np.float32)
    outlier = normal.copy()
    outlier[:, :, 0] = 8.0
    assert iforest.score_windows(forest, outlier)[0] > iforest.score_windows(forest, normal)[0]


def test_windows_do_not_cross_segment_boundaries():
    rng = np.random.default_rng(0)
    values = rng.normal(size=50)
    segments = np.r_[np.zeros(25, dtype=np.int32), np.ones(25, dtype=np.int32)]
    df = _frame(values, segment_ids=segments)
    windows = lae.build_windows(df, ["sensor"], size=20, stride=1, split="synthetic")
    assert len(windows.X) == 12
    end_segment = pd.Series(df["segment_id"].to_numpy(), index=df["timestamp"])
    assert set(end_segment.loc[windows.ends].to_numpy()) == {0, 1}
    for end in windows.ends:
        end_pos = df.index[df["timestamp"] == end][0]
        assert df.loc[end_pos - 19:end_pos, "segment_id"].nunique() == 1


def test_threshold_uses_only_val_threshold_scores():
    threshold_scores = np.array([1.0, 2.0, 3.0, 4.0])
    unrelated_early_scores = np.array([100.0, 200.0])
    threshold = lae.calibrate_threshold(
        threshold_scores, method="percentile", param=99
    )
    assert threshold == np.percentile(threshold_scores, 99)
    assert threshold != np.percentile(
        np.r_[unrelated_early_scores, threshold_scores], 99
    )


def test_freeze_completes_without_a_test_frame_or_test_labels(tmp_path):
    rng = np.random.default_rng(4)
    train_df = _frame(rng.normal(size=120), "2020-01-01")
    val_df = _frame(rng.normal(size=200), "2020-01-02")
    _, output_dir = iforest.resolve_experiment(
        "iforest_unsupervised", tmp_path
    )
    experiment, _ = iforest.resolve_experiment("iforest_unsupervised", tmp_path)
    result = iforest.fit_and_freeze(
        experiment, output_dir, ["sensor"], train_df, val_df
    )
    assert (output_dir / "model.joblib").is_file()
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "threshold.json").is_file()
    assert (output_dir / "val_scores.csv").is_file()
    saved_threshold = json.loads(
        (output_dir / "threshold.json").read_text(encoding="utf-8")
    )
    assert saved_threshold["freeze"]["model_sha256"]
    assert result["calibration_split"] == "val_threshold"


def test_freeze_is_written_before_test_loader_reads_labels(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    train_df = _frame(rng.normal(size=120), "2020-01-01")
    val_df = _frame(rng.normal(size=200), "2020-01-02")
    test_df = _frame(rng.normal(size=100), "2020-01-03")
    experiment, output_dir = iforest.resolve_experiment(
        "iforest_unsupervised", tmp_path
    )

    def fake_load_split(_processed_dir, split, _features):
        if split == "train":
            return train_df.copy()
        if split == "val":
            return val_df.copy()
        assert (output_dir / "model.joblib").is_file()
        assert (output_dir / "threshold.json").is_file()
        assert (output_dir / "config.json").is_file()
        return test_df.drop(columns="label")

    monkeypatch.setattr(lae, "load_split", fake_load_split)
    monkeypatch.setattr(lae, "load_feature_names", lambda _path: ["sensor"])
    monkeypatch.setattr(
        iforest, "resolve_experiment", lambda _name, _root: (experiment, output_dir)
    )
    monkeypatch.setattr(
        iforest,
        "evaluate_frozen",
        lambda *args, **kwargs: {
            "freeze_verified": True,
            "window_metrics": {
                "roc_auc": 0.5,
                "pr_auc": 0.5,
                "f1": 0.0,
                "false_positive_rate": 0.0,
                "alert_count": 0,
            },
            "episodes": {"detected": 0, "labelled_episodes": 0},
        },
    )
    assert iforest.run_experiment("iforest_unsupervised", tmp_path)["freeze_verified"]
