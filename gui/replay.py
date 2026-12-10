"""Pure, Tk-free replay controller for the desktop GUI's animated Mode B (and mode selection).

The GUI's Start button sweeps a playhead left-to-right across the aligned timeline over (sped-up)
time. All of that time-driven logic lives here as plain Python so it is unit-testable headless, with
no Tk, no matplotlib display and no network: the Tk layer only owns the `root.after` timer and the
canvas draw, and calls `step()` each tick.

Two pieces:
  - `ReplayController`: holds the current index / play state / speed and, on each `step()`, reports
    the newly revealed window index and any threshold crossings that just opened on the selected
    pane models. It also debounces proactive-chat so a burst of alerts explains at most one (the
    highest-severity) alert per cooldown window.
  - `choose_replay_mode`: decide LIVE vs ANIMATED from a `/api/meta`-shaped dict (or None when the
    backend is unreachable).
"""

from __future__ import annotations

import timeline


def chunk_for_speed(speed: float) -> int:
    """How many windows to advance per animation tick for a given speed multiplier.

    The Tk `after` delay is held at a small fixed floor (so the UI loop never starves); throughput
    is scaled by stepping a whole chunk of windows per tick instead of one. Chunk size tracks the
    speed multiplier (1x -> 1 window/tick, 100x -> 100, 400x -> 400, "Max"/Instant -> a very large
    chunk that sweeps the whole timeline in a handful of ticks). Always at least one window; an
    infinite speed ("Instant") maps to a chunk large enough to cover any timeline in one tick.
    """
    s = float(speed)
    if s == float("inf"):
        return 1_000_000_000
    return max(1, int(round(s)))


import os


def choose_replay_mode(meta: dict | None, *, allow_live: bool | None = None) -> str:
    """Return the replay mode for Start. Defaults to the fast animated Mode B sweep.

    Mode B (the chunked playhead sweep over the committed aligned timeline) is the working,
    always-offline path: the playhead moves left->right, the curve is revealed up to it, alerts pop
    as thresholds are crossed and the peak alert gets a proactive explanation. It is now the DEFAULT
    for Start regardless of whether the backend detector is available, because the live WebSocket
    mode did not progressively redraw the panes and depended on an optional ``websocket-client``
    package. Pressing Start therefore animates identically whether the backend is up or down.

    Live Mode A is kept behind an explicit opt-in only: set the environment variable
    ``GUI_ENABLE_LIVE_REPLAY=1`` (or pass ``allow_live=True``) AND have the backend report its
    detector available. Without the opt-in this never returns "live", so Start is never broken by an
    available backend. The ``meta`` argument is accepted for that opt-in check and for API
    compatibility.
    """
    if allow_live is None:
        allow_live = os.getenv("GUI_ENABLE_LIVE_REPLAY", "").strip().lower() in {"1", "true", "yes"}
    if allow_live and meta and meta.get("detector_available"):
        return "live"
    return "animated"


class ReplayController:
    """Drives the animated Mode B sweep over an aligned timeline frame.

    Parameters
    ----------
    frame : the aligned timeline DataFrame (timestamp index, label + per-model score columns).
    models : the pane labels whose threshold crossings should fire alerts, e.g. ["Ridge",
        "LSTM-Autoencoder"].
    thresholds : pane label -> frozen threshold.
    cooldown_steps : minimum number of steps between two proactive explanations (debounce window).
    """

    def __init__(self, frame, models, thresholds, *, cooldown_steps: int = 8):
        self.frame = frame
        self.models = list(models)
        self.thresholds = dict(thresholds)
        self.cooldown_steps = max(1, int(cooldown_steps))
        self.total = len(frame)
        self.index = -1  # nothing revealed yet; first step() reveals index 0
        self.playing = True
        self.speed = 1.0
        # Precompute every crossing once (pure), then surface them as the playhead passes each one.
        self._crossings_by_index: dict[int, list[dict]] = {}
        for model in self.models:
            thr = self.thresholds.get(model)
            if thr is None:
                continue
            for crossing in timeline.detect_threshold_crossings(frame, model, float(thr)):
                self._crossings_by_index.setdefault(crossing["index"], []).append(crossing)
        # Proactive-chat debounce state.
        self._queue: list[dict] = []
        self._last_explained_step: int | None = None

    # ---- transport
    def pause(self) -> None:
        self.playing = False

    def resume(self) -> None:
        self.playing = True

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.1, float(speed))

    def reset(self) -> None:
        self.index = -1
        self.playing = True
        self._queue.clear()
        self._last_explained_step = None

    @property
    def finished(self) -> bool:
        return self.index >= self.total - 1

    def progress(self) -> float:
        if self.total <= 0:
            return 1.0
        return (self.index + 1) / self.total

    # ---- stepping
    def step(self) -> dict:
        """Advance the playhead one window and report what was revealed.

        Returns a dict with:
          - ``index``     : the new current index (clamped at the last window)
          - ``timestamp`` : the playhead timestamp, or None before the first step
          - ``crossings`` : threshold crossings that opened at this index (possibly empty)
          - ``finished``  : True once the last window has been revealed
        Any crossings are also queued for the proactive-chat debounce.
        """
        if self.total <= 0:
            return {"index": 0, "timestamp": None, "crossings": [], "finished": True}
        if self.index < self.total - 1:
            self.index += 1
        new = self._crossings_by_index.get(self.index, [])
        if new:
            self._queue.extend(new)
        ts = self.frame.index[self.index] if self.index >= 0 else None
        return {
            "index": self.index,
            "timestamp": ts,
            "crossings": list(new),
            "finished": self.finished,
        }

    def step_many(self, n: int) -> dict:
        """Advance the playhead up to ``n`` windows in one tick and report the whole chunk.

        This is the chunked stepper the animated sweep uses so a full 17k-window timeline replays in
        a few seconds at high speed: one `after` tick covers ``n`` windows and one canvas redraw,
        instead of one window per tick. It surfaces EVERY rising-edge crossing passed in the chunk,
        in time order, so no alert is skipped however large the chunk.

        Returns a dict with:
          - ``index``     : the final current index after the chunk (clamped at the last window)
          - ``timestamp`` : the final playhead timestamp, or None before the first step
          - ``crossings`` : all crossings opened across the chunk, in time order (possibly empty)
          - ``finished``  : True once the last window has been revealed
        All crossings in the chunk are queued for the proactive-chat debounce.
        """
        n = max(1, int(n))
        if self.total <= 0:
            return {"index": 0, "timestamp": None, "crossings": [], "finished": True}
        start = self.index + 1
        end = min(self.index + n, self.total - 1)
        crossings: list[dict] = []
        for i in range(start, end + 1):
            crossings.extend(self._crossings_by_index.get(i, []))
        self.index = end
        if crossings:
            self._queue.extend(crossings)
        ts = self.frame.index[self.index] if self.index >= 0 else None
        return {
            "index": self.index,
            "timestamp": ts,
            "crossings": crossings,
            "finished": self.finished,
        }

    def due_explanation(self) -> dict | None:
        """Return at most one queued crossing to explain now, respecting the cooldown; else None.

        Chooses the highest-severity queued crossing (so a burst explains the peak, not the first),
        clears the whole queue, and records the step so the next explanation waits one cooldown
        window. This is the rate-limit that keeps a flurry of alerts from spamming the LLM.
        """
        if not self._queue:
            return None
        if (self._last_explained_step is not None
                and self.index - self._last_explained_step < self.cooldown_steps):
            return None
        peak = max(self._queue, key=lambda c: c["severity"])
        self._queue.clear()
        self._last_explained_step = self.index
        return peak
