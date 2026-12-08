"""Unit tests for the per-sensor Ridge detector (synthetic data only)."""

import numpy as np
import pytest

from models import sensor_regressor as sr
from shared import lae


def _linear_rows(n=400, seed=0):
    """Sensor 0 = 2*s1 - s2 (perfectly linear); sensor 3 = pure noise independent of the rest."""
    rng = np.random.default_rng(seed)
    s1 = rng.normal(size=n)
    s2 = rng.normal(size=n)
    s0 = 2.0 * s1 - s2
    s3 = rng.normal(size=n)
    return np.column_stack([s0, s1, s2, s3])


def test_fit_and_row_residuals_shape_and_linear_relation():
    rows = _linear_rows()
    model = sr.PerSensorRidge(n_features=4).fit(rows, rows)
    residuals = model.row_residuals(rows)
    assert residuals.shape == (len(rows), 4)
    assert (residuals >= 0).all() and np.isfinite(residuals).all()
    # Sensor 0 is an exact linear combination of the others -> tiny residual.
    # Sensor 3 is pure noise -> much larger residual.
    assert residuals[:, 0].mean() < 1e-3
    assert residuals[:, 3].mean() > residuals[:, 0].mean()


def test_alpha_selected_per_sensor_from_grid():
    rows = _linear_rows()
    model = sr.PerSensorRidge(n_features=4, alpha_grid=(0.1, 1.0, 10.0)).fit(rows, rows)
    assert model.alphas_.shape == (4,)
    assert set(np.unique(model.alphas_)).issubset({0.1, 1.0, 10.0})


def test_window_residuals_average_rows_and_shape():
    rows = _linear_rows()
    model = sr.PerSensorRidge(n_features=4).fit(rows, rows)
    X = rows[: 20 * 5].reshape(5, 20, 4)
    fe = sr.window_residuals(model, X)
    assert fe.shape == (5, 4)
    assert (fe >= 0).all() and np.isfinite(fe).all()
    # window residual == mean over the window's rows of the per-row squared residuals
    expected = model.row_residuals(X.reshape(100, 4)).reshape(5, 20, 4).mean(axis=1)
    np.testing.assert_allclose(fe, expected)


def test_save_load_roundtrip_reproduces_residuals(tmp_path):
    rows = _linear_rows()
    model = sr.PerSensorRidge(n_features=4).fit(rows, rows)
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = sr.PerSensorRidge.load(path)
    np.testing.assert_allclose(loaded.row_residuals(rows), model.row_residuals(rows))
    np.testing.assert_array_equal(loaded.alphas_, model.alphas_)


def test_window_residuals_rejects_wrong_feature_count():
    rows = _linear_rows()
    model = sr.PerSensorRidge(n_features=4).fit(rows, rows)
    with pytest.raises(ValueError):
        sr.window_residuals(model, np.zeros((3, 20, 5)))


def test_experiment_reuses_autoencoder_settings_with_its_own_artifact_folder(tmp_path):
    exp = sr.get_experiment("sensorreg_unsupervised_v1", tmp_path)
    ae = lae.get_experiment("lstm_ae_unsupervised_v3", tmp_path)
    assert exp.artifact_dir == tmp_path.resolve() / "sensorreg" / "artifacts" / "sensorreg_unsupervised_v1"
    assert exp.processed_dir == ae.processed_dir and exp.feature_names_path == ae.feature_names_path
    assert exp.clip_sigma == ae.clip_sigma == 5.0 and exp.score_topk == ae.score_topk
    assert sr.WINDOW_SIZE == 20
    with pytest.raises(ValueError):
        sr.get_experiment("lstm_ae_unsupervised_v3", tmp_path)
