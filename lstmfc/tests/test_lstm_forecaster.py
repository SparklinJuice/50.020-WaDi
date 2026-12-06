"""Unit tests for the LSTM forecaster (synthetic data only)."""

import numpy as np
import pytest
import torch

from models import lstm_forecaster as lfc
from shared import lae


def test_forward_shape_and_input_checks():
    model = lfc.LSTMForecaster(n_features=7)
    assert model(torch.randn(3, 20, 7)).shape == (3, 7)
    with pytest.raises(ValueError):
        model(torch.randn(3, 19, 7))


def test_forecast_errors_use_the_last_step_as_target_and_keep_feature_order():
    class Fixed(lfc.LSTMForecaster):
        def forward(self, x):
            out = x[:, -1, :].clone()      # "persistence" prediction: next = last
            out[:, 2] += 3.0               # sensor 2 is always off by 3
            return out
    model = Fixed(n_features=4)
    X = np.zeros((5, 21, 4), dtype=np.float32)
    fe = lfc.forecast_errors(model, X)["feature_errors"]
    np.testing.assert_allclose(fe, np.tile([0, 0, 9.0, 0], (5, 1)))
    with pytest.raises(ValueError):
        lfc.forecast_errors(model, np.zeros((2, 20, 4), dtype=np.float32))


def test_binary_head_loss_error_decode_and_checkpoint_roundtrip():
    model = lfc.LSTMForecaster(n_features=3, binary_idx=[1], binary_levels=[[-1.0, 2.0]])
    y = torch.zeros(4, 3); y[:, 1] = 2.0
    pred = torch.zeros(4, 3); pred[:, 1] = 10.0
    assert model.feature_errors(pred, y)[:, 1].max() < 1e-3
    pred[:, 1] = -10.0
    assert model.feature_errors(pred, y)[:, 1].min() > 0.99
    assert model.forecast_loss(pred, y) > 0
    assert model.decode(torch.zeros(1, 3))[0, 1].item() == pytest.approx(0.5)
    clone = lfc.LSTMForecaster(**model.architecture())
    clone.load_state_dict(model.state_dict())
    assert clone.binary_idx == (1,)


def test_plain_model_matches_mse_and_has_no_binary_keys():
    model = lfc.LSTMForecaster(n_features=4)
    p, y = torch.randn(6, 4), torch.randn(6, 4)
    assert model.forecast_loss(p, y).item() == pytest.approx(torch.nn.functional.mse_loss(p, y).item())
    assert set(model.architecture()) == {"n_features", "seq_len", "hidden", "dropout"}


def test_experiment_reuses_autoencoder_settings_with_its_own_artifact_folder(tmp_path):
    exp = lfc.get_experiment("lstm_fc_unsupervised_v3", tmp_path)
    ae = lae.get_experiment("lstm_ae_unsupervised_v3", tmp_path)
    assert exp.artifact_dir == tmp_path.resolve() / "lstmfc" / "artifacts" / "lstm_fc_unsupervised_v3"
    assert exp.processed_dir == ae.processed_dir and exp.feature_names_path == ae.feature_names_path
    assert exp.clip_sigma == ae.clip_sigma == 5.0 and exp.score_topk == ae.score_topk
    assert lfc.WINDOW_SIZE == lfc.INPUT_STEPS + 1
    with pytest.raises(ValueError):
        lfc.get_experiment("lstm_ae_unsupervised_v3", tmp_path)
