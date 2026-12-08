"""Tests for the version-3 changes (STEP 0-5). Synthetic data only."""

import numpy as np
import pandas as pd
import pytest
import torch

from models import lstm_autoencoder as lae


# ---- STEP 0: clipping
def test_step0_clip_frame_limits_every_feature_and_keeps_meta():
    df = pd.DataFrame({"timestamp": pd.date_range("2020", periods=3, freq="10s"), "label": 0, "segment_id": 0,
                       "a": [-50.0, 0.0, 9.0], "b": [1.0, 2.0, 1e4]})
    out = lae.clip_frame(df, ["a", "b"], 5.0)
    assert out[["a", "b"]].abs().to_numpy().max() == 5.0
    assert df["a"].iloc[0] == -50.0  # input untouched
    assert lae.clip_frame(df, ["a", "b"], None) is df
    assert lae.clipped_fraction(df, ["a", "b"], 5.0) == pytest.approx(3 / 6)


# ---- STEP 1: top-k score
def _spec(k=2, n=5):
    return {"method": "topk_normalized", "cap": 100.0, "eps": 1e-8, "topk": k, "feature_medians": [1.0] * n}


def test_step1_topk_is_not_diluted_by_other_sensors():
    fe = np.full((2, 5), 1.0)
    fe[1, 3] = 50.0
    s = lae.aggregate_scores(fe, _spec(k=2))
    np.testing.assert_allclose(s, [1.0, (50 + 1) / 2])
    assert s[1] > lae.aggregate_scores(fe, {"method": "mean_mse"})[1]


def test_step1_cap_and_contributions_mean_equals_score():
    fe = np.abs(np.random.default_rng(0).normal(size=(20, 6))) * 500
    spec = _spec(k=3, n=6)
    s = lae.aggregate_scores(fe, spec)
    assert s.max() <= 100.0
    np.testing.assert_allclose(lae.feature_contributions(fe, spec).mean(axis=1), s)


def test_step1_fit_requires_topk():
    with pytest.raises(ValueError):
        lae.fit_score_spec({"method": "topk_normalized", "cap": 100.0, "eps": 1e-8}, np.ones((4, 3)))
    spec = lae.fit_score_spec({"method": "topk_normalized", "cap": 100.0, "eps": 1e-8, "topk": 2,
                               "smooth_windows": 6, "persist_windows": 3}, np.ones((4, 3)))
    assert spec["topk"] == 2 and spec["smooth_windows"] == 6 and spec["persist_windows"] == 3
    assert "top" in lae.describe_score(spec) and "persistence" in lae.describe_score(spec)


# ---- STEP 2: binary actuators
def test_step2_detect_binary_features():
    X = np.stack([np.tile([0.0, 1.0], 50), np.linspace(0, 1, 100), np.zeros(100), np.tile([-1.0, 3.0], 50)], axis=1)
    idx, levels = lae.detect_binary_features(X)
    assert idx == [0, 3] and levels == [[0.0, 1.0], [-1.0, 3.0]]


def test_step2_binary_loss_error_decode_and_checkpoint_roundtrip():
    model = lae.LSTMAutoencoder(n_features=3, seq_len=20, binary_idx=[1], binary_levels=[[-1.0, 2.0]])
    x = torch.zeros(4, 20, 3)
    x[:, :, 1] = 2.0  # "on"
    recon = torch.zeros_like(x)
    recon[:, :, 1] = 10.0  # confident "on"
    err = model.timestep_errors(x, recon)
    assert err[:, :, 1].max() < 1e-3 and err.shape == x.shape
    recon[:, :, 1] = -10.0  # confident "off" -> Brier error ~1
    assert model.timestep_errors(x, recon)[:, :, 1].min() > 0.99
    assert model.reconstruction_loss(recon, x) > 0
    dec = model.decode(torch.full_like(x, 0.0))
    assert dec[0, 0, 1].item() == pytest.approx(0.5)  # p=0.5 -> midpoint of (-1, 2)
    arch = model.architecture()
    clone = lae.LSTMAutoencoder(**arch)
    clone.load_state_dict(model.state_dict())
    assert clone.binary_idx == (1,)
    errs = lae.reconstruction_errors(model, np.zeros((3, 20, 3), dtype=np.float32), batch_size=2)
    assert errs["feature_errors"].shape == (3, 3)


def test_step2_no_binary_matches_plain_mse_and_old_architecture_keys():
    model = lae.LSTMAutoencoder(n_features=4, seq_len=20)
    x, r = torch.randn(2, 20, 4), torch.randn(2, 20, 4)
    assert model.reconstruction_loss(r, x).item() == pytest.approx(torch.nn.functional.mse_loss(r, x).item())
    assert set(model.architecture()) == {"n_features", "seq_len", "encoder_hidden", "latent_dim",
                                         "decoder_hidden", "dropout"}


# ---- STEP 3: block thresholds
def test_step3_block_threshold_covers_noisiest_block():
    scores = np.concatenate([np.random.default_rng(1).normal(1, 0.1, 500), np.random.default_rng(2).normal(5, 0.5, 500)])
    thr, per_block = lae.calibrate_threshold_blocks(scores, 2, "percentile", 99, "max")
    assert thr == max(per_block) and len(per_block) == 2
    assert thr > lae.calibrate_threshold(scores[:500], "percentile", 99)
    assert lae.calibrate_threshold_blocks(scores, 2, aggregate="median")[0] == pytest.approx(np.median(per_block))
    with pytest.raises(ValueError):
        lae.calibrate_threshold_blocks(scores, 2, aggregate="nope")
    with pytest.raises(ValueError):
        lae.calibrate_threshold_blocks(scores, 0)


# ---- STEP 4: smoothing + persistence
def test_step4_single_spike_is_suppressed_but_sustained_rise_alerts():
    ends = pd.date_range("2020-01-01", periods=30, freq="10s")
    s = np.ones(30)
    s[5] = 100  # one-window spike
    s[15:25] = 100  # sustained
    out = lae.temporal_scores(s, ends, smooth=2, persist=3)
    assert out[:15].max() < 100 / 2 + 1  # spike diluted and not persistent
    assert out[24] == pytest.approx(100.0) and out[18] == pytest.approx(100.0)
    assert out[17] < 100  # 3 consecutive high smoothed windows are needed first


def test_step4_runs_are_not_smoothed_across_gaps():
    ends = pd.DatetimeIndex(list(pd.date_range("2020-01-01", periods=5, freq="10s"))
                            + list(pd.date_range("2020-01-02", periods=5, freq="10s")))
    s = np.array([1.0] * 5 + [9.0] * 5)
    out = lae.temporal_scores(s, ends, smooth=3, persist=1)
    assert out[5] == 9.0  # new run starts fresh, nothing leaks from the 1.0s


def test_step4_noop_and_score_windows_pipeline():
    ends = pd.date_range("2020", periods=4, freq="10s")
    s = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(lae.temporal_scores(s, ends), s)
    fe = np.tile(s[:, None], (1, 3))
    spec = {"method": "mean_mse", "smooth_windows": 2, "persist_windows": 2}
    np.testing.assert_allclose(lae.score_windows(fe, ends, spec), [1.0, 1.0, 1.5, 2.5])


# ---- experiments / STEP 5
def test_v3_experiments_are_registered_and_v1_v2_unchanged(tmp_path):
    for base in lae.BASE_EXPERIMENTS:
        v2, v3 = lae.get_experiment(f"{base}_v2", tmp_path), lae.get_experiment(f"{base}_v3", tmp_path)
        assert v2.config_overrides() == {} and v2.clip_sigma is None and v2.score_topk is None
        assert v2.score_settings() == {"method": "normalized_clipped_mean", "cap": 100.0, "eps": 1e-8}
        assert v3.version == "v3" and v3.clip_sigma == 5.0 and v3.score_topk == 5
        assert v3.score_settings()["smooth_windows"] == 6 and v3.score_settings()["persist_windows"] == 3
        o = v3.config_overrides()
        assert o["dropout"] > 0.1 and o["weight_decay"] > 0 and o["input_noise"] > 0
        assert o["threshold_blocks"] > 1 and o["binary_actuators"] is True
        assert v3.artifact_dir.name == f"{base}_v3"


def test_step1_quantile_scale_keeps_flat_alarm_sensors_from_saturating():
    rng = np.random.default_rng(3)
    val_err = np.abs(rng.normal(0.01, 0.003, size=(2000, 4)))
    val_err[:, 3] = 1e-9  # an alarm flag that essentially never errs on normal data
    settings = {"method": "topk_normalized", "cap": 100.0, "eps": 1e-8, "topk": 2,
                "norm_quantile": 0.99, "norm_floor": 1e-3}
    spec = lae.fit_score_spec(settings, val_err)
    normal = lae.aggregate_scores(val_err, spec)
    assert np.percentile(normal, 99) < 10           # normal windows sit near 1, not at the cap
    old = lae.fit_score_spec({k: v for k, v in settings.items() if k != "norm_quantile"}, val_err)
    assert np.median(lae.aggregate_scores(val_err + 1e-6, old)) > 50  # the failure mode being fixed
    flip = val_err.copy(); flip[:, 3] = 1.0          # alarm sensor flips: Brier error ~1
    assert lae.aggregate_scores(flip, spec).min() > 40
    np.testing.assert_allclose(lae.feature_contributions(val_err, spec).mean(axis=1), normal)
    assert "p99" in lae.describe_score(spec)
