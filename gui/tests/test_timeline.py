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
    # A score line + a threshold line are always present; red dotted attack lines add more lines.
    labels = [ln.get_label() for ln in fig.axes[0].lines]
    assert "score" in labels and "threshold" in labels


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
    no_ph = timeline.build_timeline_figure(
        "LSTM-Autoencoder", frame, threshold=13.0, attack_mask=mask)
    fig = timeline.build_timeline_figure(
        "LSTM-Autoencoder", frame, threshold=13.0, attack_mask=mask, playhead_x=playhead)
    labels = [ln.get_label() for ln in fig.axes[0].lines]
    # The playhead still draws an extra vertical line (one more line than without it)...
    assert len(fig.axes[0].lines) == len(no_ph.axes[0].lines) + 1
    # ...but it is NOT in the legend; the legend keeps only score/threshold (+ amber/attack).
    assert "playhead" not in labels
    assert "score" in labels and "threshold" in labels
    legend = fig.axes[0].get_legend()
    legend_labels = {t.get_text() for t in legend.get_texts()} if legend else set()
    assert "playhead" not in legend_labels


def test_attack_mask_matches_labels():
    frame = _fixture_frame()
    mask = timeline.attack_mask_from_labels(frame)
    assert mask.tolist() == [bool(v) for v in frame["label"]]


@pytest.mark.parametrize("model_name", ["Isolation Forest", "LSTM-Autoencoder"])
def test_build_figure_marks_model_alerts_amber_and_attacks_dotted(model_name):
    # New marker semantics: amber shaded bands mark THIS model's alert regions (score >= threshold),
    # and ground-truth attacks are RED DOTTED vertical lines (not a shaded fill).
    frame = _fixture_frame()
    mask = timeline.attack_mask_from_labels(frame)
    fig = timeline.build_timeline_figure(model_name, frame, threshold=0.5, attack_mask=mask)
    assert isinstance(fig, Figure)
    ax = fig.axes[0]

    # The score line carries no per-point markers and spans every window.
    lines_by_label = {ln.get_label(): ln for ln in ax.lines}
    score_line = lines_by_label["score"]
    assert score_line.get_marker() in ("", "None", None)
    assert len(score_line.get_xdata()) == len(frame)

    # A horizontal threshold line at the given level.
    threshold_line = lines_by_label["threshold"]
    assert all(abs(y - 0.5) < 1e-9 for y in threshold_line.get_ydata())

    # Amber model-alert bands: the patches are the model's own alert regions (score >= threshold),
    # not the ground-truth label runs. The fixture scores are all above 0.5 here, so one band.
    alert_mask = timeline.alert_mask_for_model(frame, model_name, 0.5)
    expected_bands = len(timeline._contiguous_runs(alert_mask.to_numpy().astype(bool)))
    spans = ax.patches
    assert len(spans) == expected_bands >= 1
    from matplotlib.colors import to_rgb
    assert to_rgb(spans[0].get_facecolor()) == to_rgb(timeline.MODEL_ALERT_COLOR)

    # Red dotted attack lines: one per ground-truth attack onset (two runs in the fixture).
    attack_lines = [ln for ln in ax.lines if ln.get_linestyle() == ":"]
    assert len(attack_lines) == 2
    for ln in attack_lines:
        from matplotlib.colors import to_rgba
        assert to_rgba(ln.get_color())[:3] == to_rgba(timeline.ATTACK_LINE_COLOR)[:3]


def test_build_figure_amber_bands_reveal_up_to_playhead():
    # The amber alert bands come from the REVEALED view's scores, so a truncated view (replay sweep)
    # shows fewer/narrower bands than the full frame — the bands reveal with the playhead.
    frame = _four_model_fixture()  # LSTM-AE score 20 at idx2, 18 at idx3 -> one alert run [2,3]
    full_mask = timeline.attack_mask_from_labels(frame)
    full = timeline.build_timeline_figure(
        "LSTM-Autoencoder", frame, threshold=13.0, attack_mask=full_mask)
    assert len(full.axes[0].patches) == 1  # the [2,3] alert run

    # Reveal only up to index 2: the alert run is just starting, still one (narrower) band.
    view = frame.iloc[:3]
    view_mask = timeline.attack_mask_from_labels(view)
    revealed = timeline.build_timeline_figure(
        "LSTM-Autoencoder", view, threshold=13.0, attack_mask=view_mask,
        playhead_x=view.index[-1], full_attack_mask=full_mask)
    assert len(revealed.axes[0].patches) == 1
    # Reveal only up to index 1 (before the alert): no amber band yet.
    pre = frame.iloc[:2]
    pre_fig = timeline.build_timeline_figure(
        "LSTM-Autoencoder", pre, threshold=13.0,
        attack_mask=timeline.attack_mask_from_labels(pre),
        playhead_x=pre.index[-1], full_attack_mask=full_mask)
    assert len(pre_fig.axes[0].patches) == 0
    # The red dotted attack lines still mark the FULL ground truth even in the truncated view.
    assert len([ln for ln in pre_fig.axes[0].lines if ln.get_linestyle() == ":"]) == 1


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


# --- Task B: pure click -> nearest-event classification ---

def _click_fixture():
    # LSTM-AE alerts at idx2 (score 20 >= 13), which is inside the attack run [2,3]: a detection.
    # The attack run [6,6] (idx6, score 25 also alerts) is a second detection. Indices 10..13 are a
    # genuinely quiet tail (no attack onset, no alert) so a click there snaps to nothing.
    ts = pd.date_range("2017-10-09 18:00:00", periods=14, freq="10s")
    return pd.DataFrame(
        {
            "label": [0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            "lstmae_score": [1.0, 1.1, 20.0, 18.0, 2.0, 1.5, 25.0, 1.2, 1.3, 1.1,
                             1.0, 1.0, 1.0, 1.0],
            # Ridge never crosses 3.3 so it has NO alerts; used for the "missed attack" case.
            "sensorreg_score": [0.5] * 14,
        },
        index=pd.DatetimeIndex(ts, name="timestamp"),
    )


def test_classify_click_near_model_alert_returns_that_alert():
    frame = _click_fixture()
    # Click right on the LSTM-AE alert at index 2.
    result = timeline.classify_click(frame, "LSTM-Autoencoder", 13.0, frame.index[2])
    assert result["kind"] == "alert"
    assert result["crossing"]["index"] == 2
    assert result["alert_index"] == 0
    assert result["in_attack"] is True  # the crossing window is a ground-truth attack (correct)


def test_classify_click_near_missed_attack_returns_missed():
    frame = _click_fixture()
    # Ridge never alerts, so clicking near the attack onset at index 2 is a missed attack.
    result = timeline.classify_click(frame, "Ridge", 3.3415044283999262, frame.index[2])
    assert result["kind"] == "missed_attack"
    assert pd.Timestamp(result["timestamp"]) == frame.index[2]
    assert result["model"] == "Ridge"


def test_classify_click_quiet_region_returns_none():
    frame = _click_fixture()
    # The quiet tail (index 13) is >50s from the nearest attack onset (idx6) -> nothing to snap to.
    result = timeline.classify_click(frame, "Ridge", 3.3415044283999262, frame.index[13])
    assert result["kind"] == "none"


def test_classify_click_in_attack_region_with_detection_selects_alert():
    frame = _click_fixture()
    # LSTM-AE DID alert inside the attack run, so even a click on the attack onset selects the
    # detecting alert (correct detection), not a missed-attack message.
    result = timeline.classify_click(frame, "LSTM-Autoencoder", 13.0, frame.index[6])
    assert result["kind"] == "alert"
    assert result["in_attack"] is True
    assert result["crossing"]["index"] == 6


def test_alert_mask_for_model_marks_all_alert_windows():
    frame = _click_fixture()
    mask = timeline.alert_mask_for_model(frame, "LSTM-Autoencoder", 13.0)
    # Windows 2, 3 and 6 are at/above threshold; the rest are below.
    assert [i for i, v in enumerate(mask.tolist()) if v] == [2, 3, 6]
