import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

import evaluate_lstm_autoencoder
import preprocess
import train_lstm_autoencoder
from models import lstm_autoencoder as lae

REPO = Path(__file__).resolve().parents[2]
LABEL_COLUMN = "Attack LABLE (1:No Attack, -1:Attack)"
CONTINUOUS = ["1_AIT_001_PV", "1_FIT_001_PV", "2B_AIT_002_PV", "3_AIT_001_PV"]
DISCRETE = ["1_P_001_STATUS"]
CONSTANT = "1_MV_002_STATUS"
ATTACK_ROWS = (400, 700)


# --------------------------------------------------------------------------- #
# Synthetic WaDi-shaped root
# --------------------------------------------------------------------------- #
def _sensor_frame(n: int, rng: np.random.Generator, shift: float = 0.0) -> pd.DataFrame:
    t = np.arange(n)
    return pd.DataFrame(
        {
            "Row": t + 1,
            "Date": "10/9/2017",
            "Time": "6:00:00.000 PM",
            "1_AIT_001_PV": np.sin(t / 300) + rng.normal(0, 0.05, n) + shift,
            "1_FIT_001_PV": np.cos(t / 200) + rng.normal(0, 0.05, n),
            "2B_AIT_002_PV": rng.normal(5, 0.2, n) + shift,
            "3_AIT_001_PV": rng.choice([1.0, 1.000001, 1.000002], n),
            "1_P_001_STATUS": ((t // 250) % 2).astype(float),
            CONSTANT: np.ones(n),
        }
    )


def _write_config(root: Path, **overrides) -> None:
    config = {
        # Interleaved on purpose: downsample() reorders columns as continuous+discrete.
        "features": CONTINUOUS[:2] + DISCRETE + CONTINUOUS[2:],
        "totalisers_use_diff_or_drop": [],
        "continuous": CONTINUOUS,
        "discrete": DISCRETE,
        "dropped_all_nan": [],
        "dropped_constant_normal": [CONSTANT],
        "constant_normal_but_attacked": [CONSTANT],
        "high_drift_sensors": ["2B_AIT_002_PV"],
        "correlated_groups": {},
        "pca_components_95": 2,
    }
    config.update(overrides)
    (root / "data_exploration" / "wadi_feature_config.json").write_text(json.dumps(config))


def _write_attack(root: Path, rng: np.random.Generator, labels: np.ndarray | None = None, shift: float = 0.0) -> None:
    attack = _sensor_frame(1500, rng, shift=shift)
    if labels is None:
        labels = np.ones(len(attack))
        labels[ATTACK_ROWS[0]:ATTACK_ROWS[1]] = -1
    attack[LABEL_COLUMN] = labels
    attack.to_csv(root / "dataset" / "WADI_attackdataLABLE.csv", index=False)


def make_root(path: Path) -> Path:
    (path / "dataset").mkdir(parents=True)
    (path / "data_exploration").mkdir()
    rng = np.random.default_rng(0)
    _sensor_frame(8000, rng).to_csv(path / "dataset" / "WADI_14days_new.csv", index=False)
    _write_attack(path, np.random.default_rng(1))
    _write_config(path)
    anchor = pd.Timestamp("2017-10-09 00:06:00")
    pd.DataFrame(
        {
            "attack": ["A1"],
            "start": [str(anchor + pd.Timedelta(seconds=ATTACK_ROWS[0]))],
            "duration_min": [(ATTACK_ROWS[1] - ATTACK_ROWS[0]) / 60],
        }
    ).to_csv(path / "data_exploration" / "wadi_attack_catalogue.csv", index=False)
    return path


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    root = make_root(tmp_path_factory.mktemp("wadi"))
    preprocess.preprocess(root, mode="default")
    preprocess.preprocess(root, mode="unsupervised")
    return root


@pytest.fixture(scope="module")
def trained_root(synthetic_root, tmp_path_factory):
    root = tmp_path_factory.mktemp("trained") / "root"
    shutil.copytree(synthetic_root, root)
    train_lstm_autoencoder.main(
        ["--experiment", "lstm_ae_unsupervised", "--root", str(root), "--max-epochs", "2"]
    )
    evaluate_lstm_autoencoder.main(["--experiment", "lstm_ae_unsupervised", "--root", str(root)])
    return root


def _frozen_outputs(root: Path) -> dict:
    _, artifacts = preprocess.output_paths(root, "unsupervised")
    processed, _ = preprocess.output_paths(root, "unsupervised")
    scaler = joblib.load(artifacts / "scaler.joblib")
    return {
        "features": json.loads((artifacts / "feature_names.json").read_text()),
        "dropped": json.loads((artifacts / "dropped_degenerate.json").read_text()),
        "mean": scaler.mean_.copy(),
        "scale": scaler.scale_.copy(),
        "train": pd.read_parquet(processed / "train.parquet"),
        "val": pd.read_parquet(processed / "val.parquet"),
    }


# --------------------------------------------------------------------------- #
# Model and scores
# --------------------------------------------------------------------------- #
def test_model_output_shape():
    model = lae.LSTMAutoencoder(n_features=7, seq_len=20)
    x = torch.randn(5, 20, 7)
    assert model(x).shape == (5, 20, 7)


def test_model_rejects_wrong_input_shape():
    model = lae.LSTMAutoencoder(n_features=7, seq_len=20)
    with pytest.raises(ValueError):
        model(torch.randn(5, 19, 7))


def test_reconstruction_error_finite_nonnegative_and_consistent():
    torch.manual_seed(0)
    model = lae.LSTMAutoencoder(n_features=4, seq_len=20)
    X = np.random.default_rng(0).normal(size=(9, 20, 4)).astype(np.float32)
    errors = lae.reconstruction_errors(model, X, batch_size=4)
    assert errors["feature_errors"].shape == (9, 4)
    for values in errors.values():
        assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(errors["score"], errors["feature_errors"].mean(axis=1))
    with torch.no_grad():
        recon = model(torch.from_numpy(X)).numpy()
    np.testing.assert_allclose(errors["score"], ((X - recon) ** 2).mean(axis=(1, 2)), rtol=1e-5)


class _Offset(torch.nn.Module):
    """Reconstruction = input, except feature `j` is off by `delta`."""

    def __init__(self, j, delta):
        super().__init__()
        self.j, self.delta = j, delta

    def forward(self, x):
        out = x.clone()
        out[:, :, self.j] += self.delta
        return out


def test_feature_error_vector_preserves_feature_order():
    X = np.zeros((3, 20, 5), dtype=np.float32)
    errors = lae.reconstruction_errors(_Offset(3, 2.0), X)
    expected = np.zeros(5)
    expected[3] = 4.0
    np.testing.assert_allclose(errors["feature_errors"], np.tile(expected, (3, 1)))


# --------------------------------------------------------------------------- #
# Windowing and data checks
# --------------------------------------------------------------------------- #
def _split_frame(n=60, features=("a", "b"), gap_at=None):
    ts = pd.date_range("2020-01-01", periods=n, freq="10s")
    if gap_at is not None:
        ts = ts.where(np.arange(n) < gap_at, ts + pd.Timedelta(hours=1))
    df = pd.DataFrame({"timestamp": ts, "label": 0})
    for i, f in enumerate(features):
        df[f] = np.arange(n, dtype=np.float32) + i
    diffs = df["timestamp"].diff().dt.total_seconds()
    df["segment_id"] = (diffs.isna() | (diffs != 10)).cumsum().astype("int32")
    return df


def test_windows_do_not_cross_segment_boundaries():
    df = _split_frame(n=60, gap_at=30)
    w = lae.build_windows(df, ["a", "b"], size=20, stride=1, split="t")
    assert len(w.X) == 2 * (30 - 20 + 1)
    for window in w.X:
        assert np.all(np.diff(window[:, 0]) == 1)  # contiguous rows only


def test_window_segment_check_rejects_crossing_window():
    df = _split_frame(n=40, gap_at=20)
    bad_ends = pd.DatetimeIndex([df["timestamp"].iloc[25]])
    with pytest.raises(ValueError):
        lae.assert_windows_within_segments(df, bad_ends, size=20)


@pytest.mark.parametrize(
    "split_columns",
    [["a"], ["a", "b", "c"], ["b", "a"]],
    ids=["missing", "extra", "reordered"],
)
def test_mismatched_feature_columns_fail(split_columns):
    df = _split_frame(features=("a", "b", "c"))[["timestamp", "label", "segment_id", *split_columns]]
    with pytest.raises(ValueError):
        lae.check_feature_columns(df, ["a", "b"], "t")


def test_duplicate_feature_names_fail(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps(["a", "a"]))
    with pytest.raises(ValueError):
        lae.load_feature_names(path)


def test_validation_split_is_disjoint_with_buffer():
    df = _split_frame(n=200)
    early, thresh, info = lae.split_validation(df, size=20, early_stop_fraction=0.7)
    assert early["timestamp"].max() < thresh["timestamp"].min()
    assert not set(early["timestamp"]) & set(thresh["timestamp"])
    assert info["buffer_rows"] == 19
    assert len(early) + len(thresh) + 19 == 200


def test_validation_split_snaps_to_segment_boundary_without_buffer():
    df = _split_frame(n=200, gap_at=135)
    early, thresh, info = lae.split_validation(df, size=20, early_stop_fraction=0.7)
    assert info["split_at_segment_boundary"] and info["buffer_rows"] == 0
    assert len(early) == 135 and len(thresh) == 65


def test_validation_split_rejects_attack_rows():
    df = _split_frame(n=200)
    df.loc[150, "label"] = 1
    with pytest.raises(ValueError):
        lae.split_validation(df)


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
def test_threshold_methods_and_empty_input():
    scores = np.arange(1, 101, dtype=float)
    assert lae.calibrate_threshold(scores, "percentile", 99) == pytest.approx(np.percentile(scores, 99))
    assert lae.calibrate_threshold(scores, "mean_plus_std", 2) == pytest.approx(scores.mean() + 2 * scores.std())
    assert lae.calibrate_threshold(scores, "median_plus_mad", 3) > np.median(scores)
    with pytest.raises(ValueError):
        lae.calibrate_threshold(np.array([]))
    with pytest.raises(ValueError):
        lae.calibrate_threshold(scores, "nope")


# --------------------------------------------------------------------------- #
# Episodes and catalogue
# --------------------------------------------------------------------------- #
def test_contiguous_attack_episodes_counted_and_delays():
    labels = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0, 1])
    preds = np.array([0, 0, 1, 0, 0, 0, 0, 0, 1, 1])
    ends = pd.date_range("2020-01-01", periods=len(labels), freq="10s")
    episodes = lae.evaluate_episodes(labels, preds, ends)
    assert [(e["first_index"], e["last_index"]) for e in episodes] == [(1, 2), (5, 7), (9, 9)]
    assert [e["detected"] for e in episodes] == [True, False, True]
    assert episodes[0]["detection_delay_s"] == 10.0
    assert episodes[1]["detection_delay_s"] is None
    assert episodes[2]["detection_delay_s"] == 0.0


def test_episode_split_by_timestamp_gap():
    labels = np.array([1, 1, 1, 1])
    ends = pd.DatetimeIndex(["2020-01-01 00:00:00", "2020-01-01 00:00:10", "2020-01-01 01:00:00", "2020-01-01 01:00:10"])
    assert len(lae.find_episodes(labels, ends)) == 2


def test_fourteen_catalogue_attacks_matched_on_real_labels():
    test_path = REPO / "lstmae" / "data" / "processed" / "test.parquet"
    if not test_path.exists():
        pytest.skip("processed test split not present")
    test = pd.read_parquet(test_path, columns=["timestamp", "label", "segment_id"])
    test["x"] = 0.0
    w = lae.build_windows(test, ["x"], 20, 1, "test")
    episodes = lae.evaluate_episodes(w.labels, np.zeros(len(w.labels), bool), w.ends)
    catalogue = pd.read_csv(REPO / "data_exploration" / "wadi_attack_catalogue.csv")
    rows = lae.match_catalogue(episodes, catalogue, pd.DatetimeIndex(test["timestamp"]), 20)
    catalogue_rows = [r for r in rows if r["attack"] is not None]
    assert len(catalogue_rows) == len(catalogue) == 14
    for row in catalogue_rows:
        assert len(row["matched_episodes"]) == 1, row
    assert len(rows) == 14  # no labelled episode without a catalogue entry


# --------------------------------------------------------------------------- #
# Unsupervised preprocessing isolation
# --------------------------------------------------------------------------- #
def test_unsupervised_mode_does_not_modify_default_outputs(synthetic_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    processed, artifacts = preprocess.output_paths(root, "default")
    before = {p: p.read_bytes() for p in list(processed.glob("*.parquet")) + list(artifacts.glob("*.*"))}
    preprocess.preprocess(root, mode="unsupervised")
    after = {p: p.read_bytes() for p in list(processed.glob("*.parquet")) + list(artifacts.glob("*.*"))}
    assert before == after


def test_unsupervised_skips_test_derived_force_drop(synthetic_root):
    default_dropped = json.loads((synthetic_root / "lstmae" / "artifacts" / "dropped_after_split.json").read_text())
    unsup = _frozen_outputs(synthetic_root)
    assert "2B_AIT_002_PV" in default_dropped  # forced drop in default mode
    assert "2B_AIT_002_PV" in unsup["features"]
    assert "3_AIT_001_PV" in unsup["dropped"] and "3_AIT_001_PV" not in unsup["features"]
    assert "KS_attack" not in unsup["dropped"]["3_AIT_001_PV"]
    assert not (synthetic_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised" / "rule_sensors.json").exists()


@pytest.mark.parametrize("change", ["zero_labels", "perturb_values"])
def test_unsupervised_freeze_independent_of_attack_file(synthetic_root, tmp_path, change):
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    rng = np.random.default_rng(99)
    if change == "zero_labels":
        _write_attack(root, np.random.default_rng(1), labels=np.ones(1500))
    else:
        _write_attack(root, rng, shift=1000.0)
    preprocess.preprocess(root, mode="unsupervised")
    a, b = _frozen_outputs(synthetic_root), _frozen_outputs(root)
    assert a["features"] == b["features"] and a["dropped"] == b["dropped"]
    np.testing.assert_array_equal(a["mean"], b["mean"])
    np.testing.assert_array_equal(a["scale"], b["scale"])
    pd.testing.assert_frame_equal(a["train"], b["train"])
    pd.testing.assert_frame_equal(a["val"], b["val"])


def test_unsupervised_ignores_attack_derived_config_and_files(synthetic_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    # Poison every non-structural key and remove attack-derived files: if the
    # unsupervised path touched them, preprocessing would fail or change.
    _write_config(root, constant_normal_but_attacked=123, high_drift_sensors=123,
                  correlated_groups=123, pca_components_95="bad")
    for name in ("wadi_attack_catalogue.csv", "wadi_sensor_summary_v2.csv"):
        (root / name).unlink(missing_ok=True)
    shutil.rmtree(root / "lstmae" / "artifacts" / "lstm_ae_unsupervised")
    for name in ("rule_sensors.json", "dropped_after_split.json", "feature_names.json"):
        (root / "lstmae" / "artifacts" / name).unlink()
    preprocess.preprocess(root, mode="unsupervised")
    train_lstm_autoencoder.main(["--experiment", "lstm_ae_unsupervised", "--root", str(root), "--max-epochs", "1"])
    assert _frozen_outputs(root)["features"] == _frozen_outputs(synthetic_root)["features"]


def test_real_test_derived_drops_absent_from_model1_features():
    model1 = REPO / "lstmae" / "artifacts" / "lstm_ae_unsupervised"
    if not (model1 / "feature_names.json").exists():
        pytest.skip("run `python preprocess.py --mode unsupervised` first")
    features = json.loads((model1 / "feature_names.json").read_text())
    train_only = json.loads((model1 / "dropped_degenerate.json").read_text())
    default_drops = json.loads((REPO / "lstmae" / "artifacts" / "dropped_after_split.json").read_text())
    test_derived = [c for c in default_drops if c not in train_only]
    assert test_derived, "expected at least one test-derived drop in the default pipeline"
    assert all(c in features for c in test_derived)
    assert len(set(features)) == len(features)


# --------------------------------------------------------------------------- #
# Training, freeze, export, checkpoints
# --------------------------------------------------------------------------- #
def test_training_never_reads_test_split(synthetic_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    processed, artifacts = preprocess.output_paths(root, "unsupervised")
    args = ["--experiment", "lstm_ae_unsupervised", "--root", str(root), "--max-epochs", "2"]
    first = train_lstm_autoencoder.main(args)
    first_state = torch.load(artifacts / "checkpoint.pt", weights_only=False)["model_state_dict"]
    (processed / "test.parquet").unlink()
    second = train_lstm_autoencoder.main(args)
    second_state = torch.load(artifacts / "checkpoint.pt", weights_only=False)["model_state_dict"]
    assert first["threshold"] == second["threshold"]
    for key in first_state:
        torch.testing.assert_close(first_state[key], second_state[key])


def test_threshold_comes_from_val_threshold_scores(trained_root):
    out = trained_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised"
    info = json.loads((out / "threshold.json").read_text())
    val_scores = pd.read_csv(out / "val_scores.csv", parse_dates=["timestamp"])
    assert info["threshold"] == pytest.approx(np.percentile(val_scores["score"], 99))
    assert info["validation_scores"]["count"] == len(val_scores)
    assert val_scores["timestamp"].min() > pd.Timestamp(info["validation_split"]["val_early_stop"]["end"])
    for key in ("mean", "std", "median", "mad"):
        assert key in info["validation_scores"]


def test_score_csvs_match_feature_list_finite_and_ordered(trained_root):
    out = trained_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised"
    features = json.loads((out / "feature_names.json").read_text())
    for name in ("val_scores.csv", "test_scores.csv"):
        frame = pd.read_csv(out / name, parse_dates=["timestamp"])
        assert list(frame.columns) == ["timestamp", "label", "score"] + [f"err_{f}" for f in features]
        assert np.isfinite(frame.drop(columns="timestamp").to_numpy()).all()
        assert frame["timestamp"].is_monotonic_increasing
        np.testing.assert_allclose(frame["score"], frame[[f"err_{f}" for f in features]].mean(axis=1), rtol=1e-6)


def test_checkpoint_metadata_and_weight_restore(trained_root):
    out = trained_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised"
    features = json.loads((out / "feature_names.json").read_text())
    checkpoint = lae.load_checkpoint(out / "checkpoint.pt", features, "lstm_ae_unsupervised")
    assert checkpoint["experiment"] == "lstm_ae_unsupervised"
    model = lae.model_from_checkpoint(checkpoint)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, checkpoint["model_state_dict"][key])
    with pytest.raises(ValueError):
        lae.load_checkpoint(out / "checkpoint.pt", features[::-1], "lstm_ae_unsupervised")
    with pytest.raises(ValueError):
        lae.load_checkpoint(out / "checkpoint.pt", features, "lstm_ae_attack_informed")


def test_evaluation_reports_catalogue_and_episodes(trained_root):
    report = json.loads((trained_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised" / "evaluation.json").read_text())
    assert report["freeze_verified"] and report["window_metrics"]["point_adjust"] is False
    assert report["catalogue"]["catalogue_attacks"] == 1
    assert report["catalogue"]["per_attack"][0]["matched_episodes"] == [1]


def test_resume_invalidates_threshold_and_evaluation_rejects_stale(trained_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(trained_root, root)
    out = root / "lstmae" / "artifacts" / "lstm_ae_unsupervised"
    stale = (out / "threshold.json").read_text()

    # A checkpoint that no longer matches threshold.json must be rejected.
    checkpoint = torch.load(out / "checkpoint.pt", weights_only=False)
    checkpoint["epoch"] += 1
    torch.save(checkpoint, out / "checkpoint.pt")
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate_lstm_autoencoder.main(["--experiment", "lstm_ae_unsupervised", "--root", str(root)])

    # Resuming deletes the old freeze before training continues.
    seen = {}
    original = train_lstm_autoencoder.run_epoch

    def spy(*args, **kwargs):
        seen.setdefault("threshold_present", (out / "threshold.json").exists())
        return original(*args, **kwargs)

    train_lstm_autoencoder.run_epoch = spy
    try:
        train_lstm_autoencoder.main(
            ["--experiment", "lstm_ae_unsupervised", "--root", str(root), "--resume", "--max-epochs", "4"]
        )
    finally:
        train_lstm_autoencoder.run_epoch = original
    assert seen.get("threshold_present") is False
    assert (out / "threshold.json").read_text() != stale


def test_attack_informed_experiment_uses_default_artifacts(synthetic_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    info = train_lstm_autoencoder.main(["--experiment", "lstm_ae_attack_informed", "--root", str(root), "--max-epochs", "1"])
    default_features = json.loads((root / "lstmae" / "artifacts" / "feature_names.json").read_text())
    assert info["feature_count"] == len(default_features)
    assert "2B_AIT_002_PV" not in default_features
    config = json.loads((root / "lstmae" / "artifacts" / "lstm_ae_attack_informed" / "config.json").read_text())
    assert config["attack_informed"] is True and config["experiment"] == "lstm_ae_attack_informed"


# --------------------------------------------------------------------------- #
# Version 2: normalised, clipped score
# --------------------------------------------------------------------------- #
def test_normalized_clipped_score_floor_and_cap():
    early = np.array([[1.0, 0.0, 4.0], [3.0, 0.0, 4.0]])
    spec = lae.fit_score_spec({"method": "normalized_clipped_mean", "cap": 100.0, "eps": 1e-8}, early)
    assert spec["feature_medians"] == [2.0, 1e-8, 4.0]  # zero median floored, not zero
    fe = np.array([[2.0, 0.0, 4.0], [2.0, 1.0, 1e9]])
    scores = lae.aggregate_scores(fe, spec)
    np.testing.assert_allclose(scores, [(1 + 0 + 1) / 3, (1 + 100 + 100) / 3])
    assert lae.aggregate_scores(fe, {"method": "mean_mse"}).tolist() == fe.mean(axis=1).tolist()


def test_normalized_score_requires_val_early_stop_errors():
    with pytest.raises(ValueError):
        lae.fit_score_spec({"method": "normalized_clipped_mean", "cap": 100.0, "eps": 1e-8}, None)


def test_v2_experiments_share_data_but_not_artifacts(tmp_path):
    for base in lae.BASE_EXPERIMENTS:
        v1, v2 = lae.get_experiment(base, tmp_path), lae.get_experiment(f"{base}_v2", tmp_path)
        assert v1.processed_dir == v2.processed_dir and v1.feature_names_path == v2.feature_names_path
        assert v1.artifact_dir != v2.artifact_dir
        assert v2.max_epochs == 200 and v2.score_method == "normalized_clipped_mean"
        assert v1.max_epochs == 100 and v1.score_method == "mean_mse"


def test_v2_training_leaves_v1_untouched_and_score_recomputable(trained_root, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(trained_root, root)
    v1_dir = root / "lstmae" / "artifacts" / "lstm_ae_unsupervised"
    before = {p.name: p.read_bytes() for p in v1_dir.iterdir()}
    args = ["--experiment", "lstm_ae_unsupervised_v2", "--root", str(root), "--max-epochs", "2"]
    train_lstm_autoencoder.main(args)
    report = evaluate_lstm_autoencoder.main(args[:4])
    assert {p.name: p.read_bytes() for p in v1_dir.iterdir()} == before

    out = root / "lstmae" / "artifacts" / "lstm_ae_unsupervised_v2"
    info = json.loads((out / "threshold.json").read_text())
    assert info["score"]["method"] == "normalized_clipped_mean" and info["version"] == "v2"
    assert info["score"]["median_source"] == "val_early_stop"
    features = json.loads((v1_dir / "feature_names.json").read_text())
    for name in ("val_scores.csv", "test_scores.csv"):
        frame = pd.read_csv(out / name)
        recomputed = lae.aggregate_scores(frame[[f"err_{f}" for f in features]].to_numpy(), info["score"])
        np.testing.assert_allclose(frame["score"], recomputed, rtol=1e-9)
    val = pd.read_csv(out / "val_scores.csv")
    assert info["threshold"] == pytest.approx(np.percentile(val["score"], 99))
    assert report["reference_mean_mse"]["window_metrics"]["point_adjust"] is False
    assert json.loads((out / "config.json").read_text())["max_epochs"] == 2


def test_feature_contributions_average_to_score():
    early = np.random.default_rng(0).uniform(0.1, 1, size=(50, 4))
    spec = lae.fit_score_spec({"method": "normalized_clipped_mean", "cap": 100.0, "eps": 1e-8}, early)
    fe = np.random.default_rng(1).uniform(0, 500, size=(10, 4))
    for s in (spec, {"method": "mean_mse"}):
        np.testing.assert_allclose(lae.feature_contributions(fe, s).mean(axis=1), lae.aggregate_scores(fe, s))
