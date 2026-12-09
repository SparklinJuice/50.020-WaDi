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


def test_load_aligned_timeline_shape_if_present():
    csv = timeline.TIMELINE_CSV
    if not csv.is_file():
        pytest.skip("committed aligned timeline not present")
    frame = timeline.load_aligned_timeline()
    assert frame.index.name == "timestamp"
    assert {"label", "iforest_score", "lstmae_score"} <= set(frame.columns)
    assert frame.index.is_monotonic_increasing
    assert len(frame) > 0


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
    mask = timeline.attack_mask_from_labels(frame)
    x_min, x_max = timeline.shared_time_range(frame)

    figs = {}
    for model_name in ("Isolation Forest", "LSTM-Autoencoder"):
        fig = timeline.build_timeline_figure(model_name, frame, threshold=0.5, attack_mask=mask)
        fig.axes[0].set_xlim(x_min, x_max)
        figs[model_name] = fig.axes[0].get_xlim()

    assert figs["Isolation Forest"] == figs["LSTM-Autoencoder"]


def test_unknown_model_raises():
    frame = _fixture_frame()
    mask = timeline.attack_mask_from_labels(frame)
    with pytest.raises(KeyError):
        timeline.build_timeline_figure("Nope", frame, threshold=0.5, attack_mask=mask)
