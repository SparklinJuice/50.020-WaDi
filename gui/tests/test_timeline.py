"""Tests for the GUI's pure timeline builders (no Tk event loop, MPLBACKEND=Agg, offline).

These assert the graph-building contract both panes rely on: each model's figure has a score line, a
threshold line and shaded attack spans, and both panes can be driven onto the SAME x-axis range. The
committed aligned-timeline artifact is used when present (real data), with a small in-memory fixture
as a fallback so the suite never needs the 600MB dataset or any network.
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display

import pandas as pd
import pytest
from matplotlib.figure import Figure

GUI_DIR = Path(__file__).resolve().parents[1]


def _load_timeline_module():
    spec = importlib.util.spec_from_file_location("timeline", GUI_DIR / "timeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


timeline = _load_timeline_module()


def _fixture_frame():
    # Small aligned timeline with two contiguous attack runs so span-shading is exercised.
    ts = pd.date_range("2017-10-09 18:00:00", periods=10, freq="10s")
    labels = [0, 0, 1, 1, 0, 0, 1, 0, 0, 0]
    return pd.DataFrame(
        {
            "label": labels,
            "iforest_score": [0.1, 0.2, 0.9, 0.8, 0.3, 0.2, 0.95, 0.1, 0.2, 0.15],
            "lstmae_score": [1.0, 1.1, 20.0, 18.0, 2.0, 1.5, 25.0, 1.2, 1.3, 1.1],
        },
        index=pd.DatetimeIndex(ts, name="timestamp"),
    )


def _real_or_fixture_frame():
    try:
        return timeline.load_aligned_timeline()
    except FileNotFoundError:
        return _fixture_frame()


def _four_model_fixture():
    # Flat Isolation Forest (never crosses), one rising edge each on the others at staggered indices.
    ts = pd.date_range("2017-10-09 18:00:00", periods=6, freq="10s")
    return pd.DataFrame(
        {
            "label": [0, 0, 1, 1, 0, 0],
            "iforest_score": [0.1, 0.1, 0.2, 0.1, 0.1, 0.1],
            "lstmae_score": [1.0, 1.0, 20.0, 18.0, 1.0, 1.0],
            "lstmfc_score": [1.0, 1.0, 1.0, 15.0, 1.0, 1.0],
            "sensorreg_score": [0.5, 4.0, 0.5, 0.5, 5.0, 0.5],
        },
        index=pd.DatetimeIndex(ts, name="timestamp"),
    )


def test_load_aligned_timeline_shape_if_present():
    csv = timeline.TIMELINE_CSV
    if not csv.is_file():
        pytest.skip("committed aligned timeline not present")
    frame = timeline.load_aligned_timeline()
    assert frame.index.name == "timestamp"
    assert {"label", "iforest_score", "lstmae_score", "lstmfc_score", "sensorreg_score",
            "ensemble_score"} <= set(frame.columns)
    assert frame.index.is_monotonic_increasing
    assert len(frame) > 0


def test_committed_artifact_has_ensemble_column_and_threshold():
    """Task 2: the ensemble is a selectable detector with a score column and a threshold line."""
    if not timeline.TIMELINE_CSV.is_file() or not timeline.THRESHOLDS_JSON.is_file():
        pytest.skip("committed aligned artifact not present")
    frame = timeline.load_aligned_timeline()
    thresholds = timeline.load_thresholds()
    assert "ensemble_score" in frame.columns
    assert "Ensemble" in thresholds
    assert "Ensemble" in timeline.available_models(thresholds)
    mask = timeline.attack_mask_from_labels(frame)
    fig = timeline.build_timeline_figure(
        "Ensemble", frame, float(thresholds["Ensemble"]), mask)
    # A score line + a threshold line.
    assert len(fig.axes[0].lines) == 2


def test_top_sensors_companion_populates_attribution_for_err_models():
    """Task 1: a replay crossing context for LSTM-AE/Forecaster/Ridge carries real top sensors;
    Isolation Forest and the Ensemble stay empty (honest no-attribution)."""
    if not timeline.TOP_SENSORS_JSON.is_file() or not timeline.TIMELINE_CSV.is_file():
        pytest.skip("committed companion / timeline not present")
    frame = timeline.load_aligned_timeline()
    thresholds = timeline.load_thresholds()
    top_sensors = timeline.load_top_sensors()
    assert top_sensors  # committed companion is non-empty

    for model in ("LSTM-Autoencoder", "Forecaster", "Ridge"):
        crossings = timeline.detect_threshold_crossings(
            frame, model, float(thresholds[model]))
        assert crossings, f"expected at least one {model} crossing in the real timeline"
        # Find a crossing whose window has a companion entry (most do; attack windows certainly).
        ctx = None
        for c in crossings:
            built = timeline.build_alert_context(frame, c, model, top_sensors)
            if built["top_sensors"]:
                ctx = built
                break
        assert ctx is not None, f"no {model} crossing had top-sensor attribution"
        assert all(isinstance(s["tag"], str) and s["tag"] for s in ctx["top_sensors"])
        assert all("err_share" in s for s in ctx["top_sensors"])

    # Isolation Forest has no per-sensor error -> empty even with the companion loaded.
    iforest_crossings = timeline.detect_threshold_crossings(
        frame, "Isolation Forest", float(thresholds["Isolation Forest"]))
    if iforest_crossings:
        ctx = timeline.build_alert_context(
            frame, iforest_crossings[0], "Isolation Forest", top_sensors)
        assert ctx["top_sensors"] == []


def test_committed_artifact_has_every_selectable_model():
    """Each selectable model must have a real score column AND a frozen threshold in the artifact."""
    if not timeline.TIMELINE_CSV.is_file() or not timeline.THRESHOLDS_JSON.is_file():
        pytest.skip("committed aligned artifact not present")
    frame = timeline.load_aligned_timeline()
    thresholds = timeline.load_thresholds()
    models = timeline.available_models(thresholds)
    # The dropdown's model list must match the thresholds keys (ignoring the _meta entry).
    assert set(models) == {k for k in thresholds if not k.startswith("_")}
    for model in models:
        column = timeline.MODEL_COLUMNS[model]
        assert column in frame.columns, f"{model} missing its score column {column}"
        assert frame[column].notna().all(), f"{model} score column has gaps"
        assert isinstance(thresholds[model], (int, float))
    # Report the window count and available models for the verification log.
    print(f"ARTIFACT windows={len(frame)} models={models}")


def test_detect_threshold_crossings_rising_edges():
    frame = _four_model_fixture()
    # LSTM-AE crosses once (index 2, stays above through 3, so a single rising edge).
    ae = timeline.detect_threshold_crossings(frame, "LSTM-Autoencoder", threshold=13.0)
    assert [c["index"] for c in ae] == [2]
    assert ae[0]["model"] == "LSTM-Autoencoder"
    assert ae[0]["severity"] == pytest.approx(20.0 / 13.0)
    # Ridge crosses twice (index 1 and index 4, each a separate rising edge).
    ridge = timeline.detect_threshold_crossings(frame, "Ridge", threshold=3.3415044283999262)
    assert [c["index"] for c in ridge] == [1, 4]


def test_detect_threshold_crossings_flat_series_has_none():
    frame = _four_model_fixture()
    # Isolation Forest stays well below threshold -> no crossings.
    assert timeline.detect_threshold_crossings(frame, "Isolation Forest", threshold=0.6) == []


def test_switching_detector_changes_column_and_threshold():
    frame = _four_model_fixture()
    assert timeline.model_column("Forecaster") == "lstmfc_score"
    assert timeline.model_column("Ridge") == "sensorreg_score"
    # The Forecaster crosses only at index 3; the Ridge at 1 and 4 — switching model changes which
    # column (and so which crossings) feed the detector.
    fc = timeline.detect_threshold_crossings(frame, "Forecaster", threshold=12.0)
    assert [c["index"] for c in fc] == [3]
    sr = timeline.detect_threshold_crossings(frame, "Ridge", threshold=3.0)
    assert [c["index"] for c in sr] == [1, 4]


def test_build_alert_context_shape():
    frame = _four_model_fixture()
    crossing = timeline.detect_threshold_crossings(frame, "LSTM-Autoencoder", threshold=13.0)[0]
    ctx = timeline.build_alert_context(frame, crossing, "LSTM-Autoencoder")
    assert ctx["detector"] == "lstm_ae_unsupervised_v3"
    assert ctx["model"] == "LSTM-Autoencoder"
    assert ctx["peak_severity"] == pytest.approx(20.0 / 13.0)
    assert ctx["top_sensors"] == []  # no companion passed -> honest empty
    assert "peak_timestamp" in ctx


def test_build_alert_context_populates_from_companion():
    frame = _four_model_fixture()
    crossing = timeline.detect_threshold_crossings(frame, "LSTM-Autoencoder", threshold=13.0)[0]
    ts = str(crossing["timestamp"])
    companion = {ts: {"lstmae": [{"tag": "1_LT_001_PV", "err_share": 0.42}]}}
    ctx = timeline.build_alert_context(frame, crossing, "LSTM-Autoencoder", companion)
    assert ctx["top_sensors"] == [{"tag": "1_LT_001_PV", "err_share": 0.42}]
    # Isolation Forest never carries attribution even with a companion present.
    iforest_crossing = {"index": 0, "timestamp": frame.index[0], "model": "Isolation Forest",
                        "score": 0.9, "threshold": 0.5, "severity": 1.8, "label": 0}
    iforest_ctx = timeline.build_alert_context(
        frame, iforest_crossing, "Isolation Forest",
        {str(frame.index[0]): {"lstmae": [{"tag": "x", "err_share": 1.0}]}})
    assert iforest_ctx["top_sensors"] == []


def test_build_figure_with_playhead_draws_vline():
    frame = _four_model_fixture()
    mask = timeline.attack_mask_from_labels(frame)
    playhead = frame.index[3]
    fig = timeline.build_timeline_figure(
        "LSTM-Autoencoder", frame, threshold=13.0, attack_mask=mask, playhead_x=playhead)
    # score + threshold + playhead = 3 lines.
    assert len(fig.axes[0].lines) == 3


def test_attack_mask_matches_labels():
    frame = _fixture_frame()
    mask = timeline.attack_mask_from_labels(frame)
    assert mask.tolist() == [bool(v) for v in frame["label"]]


@pytest.mark.parametrize("model_name", ["Isolation Forest", "LSTM-Autoencoder"])
def test_build_figure_has_score_threshold_and_attack_shading(model_name):
    frame = _fixture_frame()
    mask = timeline.attack_mask_from_labels(frame)
    fig = timeline.build_timeline_figure(model_name, frame, threshold=0.5, attack_mask=mask)
    assert isinstance(fig, Figure)
    ax = fig.axes[0]

    # Exactly one score line, drawn without per-point markers (responsive for ~17k windows).
    assert len(ax.lines) == 2  # score line + threshold line
    score_line = ax.lines[0]
    assert score_line.get_marker() in ("", "None", None)
    assert len(score_line.get_xdata()) == len(frame)

    # A horizontal threshold line at the given level.
    threshold_line = ax.lines[1]
    ydata = threshold_line.get_ydata()
    assert all(abs(y - 0.5) < 1e-9 for y in ydata)

    # Two shaded attack spans (the two contiguous label==1 runs in the fixture).
    spans = [p for p in ax.patches]
    assert len(spans) == 2


def test_both_panes_share_the_same_x_axis():
    frame = _real_or_fixture_frame()
    if "lstmfc_score" not in frame.columns:
        frame = _four_model_fixture()
    mask = timeline.attack_mask_from_labels(frame)
    x_min, x_max = timeline.shared_time_range(frame)

    figs = {}
    for model_name in ("Isolation Forest", "LSTM-Autoencoder", "Forecaster", "Ridge"):
        fig = timeline.build_timeline_figure(model_name, frame, threshold=0.5, attack_mask=mask)
        fig.axes[0].set_xlim(x_min, x_max)
        figs[model_name] = fig.axes[0].get_xlim()

    # Any pair of panes uses the identical x-axis range, so all four curves line up for comparison.
    assert len(set(figs.values())) == 1


def test_unknown_model_raises():
    frame = _fixture_frame()
    mask = timeline.attack_mask_from_labels(frame)
    with pytest.raises(KeyError):
        timeline.build_timeline_figure("Nope", frame, threshold=0.5, attack_mask=mask)
