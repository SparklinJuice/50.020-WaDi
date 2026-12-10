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
timeline = _load("timeline")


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


def test_choose_replay_mode_defaults_to_animated_regardless_of_detector():
    # Start ALWAYS uses the fast animated Mode B by default, even when the backend reports its
    # detector available — the previously-broken live mode is no longer auto-selected.
    assert replay.choose_replay_mode(None) == "animated"
    assert replay.choose_replay_mode({"detector_available": False}) == "animated"
    assert replay.choose_replay_mode({"detector_available": True}) == "animated"


def test_choose_replay_mode_live_only_behind_explicit_opt_in():
    # Live Mode A is reachable only with the explicit opt-in AND a detector-available backend.
    assert replay.choose_replay_mode({"detector_available": True}, allow_live=True) == "live"
    assert replay.choose_replay_mode({"detector_available": False}, allow_live=True) == "animated"
    assert replay.choose_replay_mode(None, allow_live=True) == "animated"
    assert replay.choose_replay_mode({"detector_available": True}, allow_live=False) == "animated"


def test_choose_replay_mode_opt_in_via_env(monkeypatch):
    monkeypatch.setenv("GUI_ENABLE_LIVE_REPLAY", "1")
    assert replay.choose_replay_mode({"detector_available": True}) == "live"
    monkeypatch.setenv("GUI_ENABLE_LIVE_REPLAY", "0")
    assert replay.choose_replay_mode({"detector_available": True}) == "animated"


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


def test_step_many_advances_n_and_surfaces_all_crossings_in_order():
    # Ridge crosses at index 1 (sev 4/3) and index 4 (sev 5/3). One chunk of 5 windows from the
    # start must advance to index 4 and surface BOTH crossings, in time order.
    ctrl = replay.ReplayController(_frame(), ["Ridge"], THRESHOLDS)
    result = ctrl.step_many(5)
    assert result["index"] == 4
    assert [c["index"] for c in result["crossings"]] == [1, 4]
    assert result["finished"] is False
    # A second chunk reaches and clamps at the last window and reports finished.
    result = ctrl.step_many(5)
    assert result["index"] == 5
    assert result["finished"] is True


def test_step_many_clamps_and_surfaces_every_crossing_exactly_once():
    # One giant chunk from the start reveals the whole 6-window frame in a single tick; the two
    # Ridge crossings must appear exactly once each (so the alert list is fully populated).
    ctrl = replay.ReplayController(_frame(), ["Ridge"], THRESHOLDS)
    result = ctrl.step_many(10_000)
    assert result["index"] == 5
    assert result["finished"] is True
    assert [c["index"] for c in result["crossings"]] == [1, 4]


def test_step_many_over_whole_timeline_surfaces_every_crossing():
    # Across many ticks of a modest chunk, EVERY crossing for the displayed models appears exactly
    # once and in time order — i.e. the swept alert list equals the precomputed crossing set.
    frame = _frame()
    models = ["LSTM-Autoencoder", "Ridge"]
    expected = []
    for model in models:
        expected.extend(timeline.detect_threshold_crossings(frame, model, THRESHOLDS[model]))
    expected_order = [(c["index"], c["model"]) for c in sorted(expected, key=lambda c: c["index"])]

    ctrl = replay.ReplayController(frame, models, THRESHOLDS)
    seen = []
    while True:
        result = ctrl.step_many(2)
        seen.extend((c["index"], c["model"]) for c in result["crossings"])
        if result["finished"]:
            break
    assert seen == expected_order


def test_animated_sweep_reveals_progressively_and_surfaces_every_crossing():
    """Task 5: driving the animated controller to completion reveals progressively (the playhead
    index is non-decreasing and covers the whole frame, so the GUI redraws reveal_upto each tick)
    and surfaces EVERY threshold crossing exactly once — identical whether the backend is up or down.
    """
    frame = _frame()
    models = ["LSTM-Autoencoder", "Ridge"]
    thresholds = THRESHOLDS
    # The sweep logic is backend-independent: choose_replay_mode is 'animated' in both cases.
    assert replay.choose_replay_mode({"detector_available": True}) == "animated"
    assert replay.choose_replay_mode(None) == "animated"

    expected = []
    for model in models:
        expected.extend(timeline.detect_threshold_crossings(frame, model, thresholds[model]))
    expected_indices = sorted(c["index"] for c in expected)

    ctrl = replay.ReplayController(frame, models, thresholds)
    ctrl.set_speed(2.0)  # small chunk so multiple ticks exercise progressive reveal
    revealed = []
    surfaced = []
    guard = 0
    while True:
        guard += 1
        assert guard < 1000, "sweep did not terminate"
        result = ctrl.step_many(replay.chunk_for_speed(ctrl.speed))
        revealed.append(result["index"])
        surfaced.extend(c["index"] for c in result["crossings"])
        if result["finished"]:
            break
    # Progressive reveal: the index is non-decreasing and ends at the last window (the GUI draws
    # reveal_upto=result["index"] each tick, so the curve is shown up to a steadily advancing point).
    assert revealed == sorted(revealed)
    assert revealed[-1] == len(frame) - 1
    assert len(revealed) >= 2  # more than one tick -> the sweep visibly progresses, not one jump
    # Every crossing surfaced exactly once, so every alert pops as its threshold is crossed.
    assert sorted(surfaced) == expected_indices


def test_chunk_for_speed_mapping():
    assert replay.chunk_for_speed(1.0) == 1
    assert replay.chunk_for_speed(10.0) == 10
    assert replay.chunk_for_speed(40.0) == 40
    assert replay.chunk_for_speed(100.0) == 100
    assert replay.chunk_for_speed(400.0) == 400
    assert replay.chunk_for_speed(2000.0) == 2000
    assert replay.chunk_for_speed(float("inf")) >= 17_261


def test_speed_to_tick_count_for_full_sweep_is_small():
    import math
    n_windows = 17_261
    # At the top animated speed and the default, a full sweep takes few enough ticks that at a
    # ~30ms Tk delay the whole timeline replays in seconds, not minutes.
    for speed, max_ticks in [(400.0, 60), (100.0, 200), (2000.0, 10)]:
        chunk = replay.chunk_for_speed(speed)
        ticks = math.ceil(n_windows / chunk)
        assert ticks <= max_ticks, (speed, chunk, ticks)
    # "Instant" is a single tick.
    assert math.ceil(n_windows / replay.chunk_for_speed(float("inf"))) == 1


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
