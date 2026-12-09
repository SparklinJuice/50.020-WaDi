"""Tests for the pure, Tk-free replay controller and mode selection (headless, no network).

These cover the time-driven Mode B logic without any Tk loop: stepping reveals windows and surfaces
threshold crossings, the proactive-chat debounce returns at most one peak alert per cooldown, and
`choose_replay_mode` falls back to animated whenever the live backend is unavailable.
"""

import importlib.util
from pathlib import Path

import pandas as pd

GUI_DIR = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, GUI_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str(GUI_DIR))  # so replay.py's `import timeline` resolves
    spec.loader.exec_module(mod)
    return mod


replay = _load("replay")


def _frame():
    ts = pd.date_range("2017-10-09 18:00:00", periods=6, freq="10s")
    return pd.DataFrame(
        {
            "label": [0, 0, 1, 1, 0, 0],
            "iforest_score": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            "lstmae_score": [1.0, 1.0, 20.0, 18.0, 1.0, 1.0],
            "lstmfc_score": [1.0, 1.0, 1.0, 15.0, 1.0, 1.0],
            "sensorreg_score": [0.5, 4.0, 0.5, 0.5, 5.0, 0.5],
        },
        index=pd.DatetimeIndex(ts, name="timestamp"),
    )


THRESHOLDS = {
    "Isolation Forest": 0.6,
    "LSTM-Autoencoder": 13.0,
    "Forecaster": 12.0,
    "Ridge": 3.0,
}


def test_choose_replay_mode():
    assert replay.choose_replay_mode(None) == "animated"
    assert replay.choose_replay_mode({"detector_available": False}) == "animated"
    assert replay.choose_replay_mode({"detector_available": True}) == "live"


def test_step_reveals_windows_and_surfaces_crossings():
    ctrl = replay.ReplayController(_frame(), ["LSTM-Autoencoder"], THRESHOLDS)
    seen = []
    for _ in range(6):
        result = ctrl.step()
        seen.append(result)
    # The playhead advances one index per step and clamps at the last window.
    assert [r["index"] for r in seen] == [0, 1, 2, 3, 4, 5]
    # The LSTM-AE rising edge is at index 2.
    crossing_steps = [r["index"] for r in seen if r["crossings"]]
    assert crossing_steps == [2]
    assert seen[-1]["finished"] is True


def test_step_clamps_past_the_end():
    ctrl = replay.ReplayController(_frame(), ["Ridge"], THRESHOLDS)
    for _ in range(10):
        result = ctrl.step()
    assert result["index"] == 5
    assert result["finished"] is True


def test_due_explanation_returns_peak_and_respects_cooldown():
    # Ridge crosses at index 1 (sev 4/3) and index 4 (sev 5/3). With a large cooldown, the second
    # crossing must NOT produce a second explanation until the cooldown elapses.
    ctrl = replay.ReplayController(_frame(), ["Ridge"], THRESHOLDS, cooldown_steps=100)
    picked = []
    for _ in range(6):
        ctrl.step()
        due = ctrl.due_explanation()
        if due is not None:
            picked.append(due)
    assert len(picked) == 1  # debounced: only one explanation within the cooldown window
    assert picked[0]["index"] == 1


def test_due_explanation_picks_highest_severity_in_a_burst():
    # Two models cross on the same step; the debounce explains the higher-severity one.
    frame = _frame()
    frame.loc[frame.index[1], "lstmae_score"] = 40.0  # LSTM-AE crosses at index 1, sev ~3.08x
    ctrl = replay.ReplayController(frame, ["LSTM-Autoencoder", "Ridge"], THRESHOLDS,
                                   cooldown_steps=100)
    picked = None
    for _ in range(6):
        ctrl.step()
        due = ctrl.due_explanation()
        if due is not None and picked is None:
            picked = due
    assert picked is not None
    assert picked["model"] == "LSTM-Autoencoder"  # 40/13 > 4/3


def test_pause_resets_and_speed():
    ctrl = replay.ReplayController(_frame(), ["Ridge"], THRESHOLDS)
    ctrl.pause()
    assert ctrl.playing is False
    ctrl.resume()
    assert ctrl.playing is True
    ctrl.set_speed(10.0)
    assert ctrl.speed == 10.0
    ctrl.set_speed(0.0)  # clamped to a floor so the Tk timer never divides by zero
    assert ctrl.speed >= 0.1
    ctrl.step()
    ctrl.reset()
    assert ctrl.index == -1
