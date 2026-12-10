"""Shared time-indexed anomaly-score timelines for the desktop GUI's two graph panes.

Four detectors (Isolation Forest, LSTM-Autoencoder, Forecaster, Ridge) are plotted over the SAME,
timestamp-aligned test timeline so any pair of curves is directly comparable. The data is held as
one time-indexed DataFrame with one score column per model plus the ground-truth label, which is the
shape the "running replay" / time-scrubbing demo reveals incrementally (slice the frame up to the
current timestamp and redraw with a playhead). This module builds the static and up-to-playhead
figures and the pure, Tk-free helpers the replay/animation controller and tests drive.

Offline by design: `load_aligned_timeline` reads the committed compact artifact
(`gui/data/aligned_timeline.csv` + `gui/data/thresholds.json`), so the GUI and the tests run on a
fresh checkout with no raw dataset, no model checkpoints and no network. `build_aligned_timeline.py`
regenerates that artifact from the real pipelines when it is absent or needs refreshing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

# gui/timeline.py -> repo root is the parent of gui/.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
TIMELINE_CSV = DATA_DIR / "aligned_timeline.csv"
THRESHOLDS_JSON = DATA_DIR / "thresholds.json"

# Pane label -> the score column it plots in the aligned frame. The labels are shown as-is in the
# detector dropdowns and pane titles; do not relabel. Order is the dropdown order.
MODEL_COLUMNS = {
    "Isolation Forest": "iforest_score",
    "LSTM-Autoencoder": "lstmae_score",
    "Forecaster": "lstmfc_score",
    "Ridge": "sensorreg_score",
    "Ensemble": "ensemble_score",
}

# Pane label -> the detector experiment id, so a Mode B alert context names the model that fired it
# the same way the live backend's llm_context does.
MODEL_EXPERIMENTS = {
    "Isolation Forest": "iforest_unsupervised",
    "LSTM-Autoencoder": "lstm_ae_unsupervised_v3",
    "Forecaster": "lstm_fc_unsupervised_v3",
    "Ridge": "sensorreg_unsupervised_v1",
    "Ensemble": "ensemble_or_vote",
}

# GUI pane label -> the attribution key used in top_sensors.json. Only models with per-sensor
# err_<tag> columns carry attribution; Isolation Forest (no per-sensor error) and the Ensemble (a
# vote over member scores) have none, so their alert contexts keep an empty top_sensors list.
MODEL_ATTRIBUTION_KEYS = {
    "LSTM-Autoencoder": "lstmae",
    "Forecaster": "lstmfc",
    "Ridge": "sensorreg",
}

TOP_SENSORS_JSON = DATA_DIR / "top_sensors.json"


def available_models(thresholds: dict | None = None) -> list[str]:
    """Pane labels selectable in the detector dropdowns.

    These are the models that have BOTH a score column in the aligned frame and a frozen threshold.
    When ``thresholds`` is given, only labels present there are returned (so the dropdown never
    offers a model with no threshold line); otherwise the full known set is returned.
    """
    if thresholds is None:
        return list(MODEL_COLUMNS)
    return [label for label in MODEL_COLUMNS if label in thresholds]


def model_column(model_name: str) -> str:
    """The aligned-frame score column for a pane label; raises KeyError on an unknown label."""
    column = MODEL_COLUMNS.get(model_name)
    if column is None:
        raise KeyError(f"Unknown model {model_name!r}; expected one of {list(MODEL_COLUMNS)}")
    return column


def load_aligned_timeline(csv_path: Path = TIMELINE_CSV) -> pd.DataFrame:
    """Read the committed aligned timeline into a timestamp-indexed frame.

    Columns: a DatetimeIndex named ``timestamp`` plus ``label`` (int ground truth) and one score
    column per model (``iforest_score``, ``lstmae_score``, ``lstmfc_score``, ``sensorreg_score``).
    All four models share this one time index, which is exactly what lets any two panes use an
    identical x-axis.
    """
    if not Path(csv_path).is_file():
        raise FileNotFoundError(
            f"aligned timeline not found: {csv_path}. Regenerate it with "
            f"`python gui/build_aligned_timeline.py`."
        )
    frame = pd.read_csv(csv_path, parse_dates=["timestamp"])
    frame = frame.set_index("timestamp").sort_index()
    return frame


def load_thresholds(path: Path = THRESHOLDS_JSON) -> dict:
    """Read each model's frozen threshold (keyed by pane label) from the committed artifact."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"thresholds file not found: {path}. Regenerate it with "
            f"`python gui/build_aligned_timeline.py`."
        )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_top_sensors(path: Path = TOP_SENSORS_JSON) -> dict:
    """Read the committed per-window top-sensor attribution companion, or {} when absent.

    Shape: ``{timestamp(str) -> {model_key -> [{tag, err_share}, ...]}}``. The file is optional: the
    GUI/tests default to an empty attribution (every alert's ``top_sensors`` is ``[]``) when it is
    not present, so a fresh checkout without the companion still runs. Only the models that expose
    per-sensor error carry entries (see ``MODEL_ATTRIBUTION_KEYS``).
    """
    if not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def attack_mask_from_labels(timeline_df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the ground-truth ATTACK windows (label == 1), indexed like the timeline."""
    return timeline_df["label"].astype(int) == 1


# Amber/orange shade used for a pane's OWN model-alert bands. Deliberately distinct from the red
# used for ground-truth attacks, with a modest alpha so the score line stays readable on top.
MODEL_ALERT_COLOR = "#f0a000"
MODEL_ALERT_ALPHA = 0.30
# Ground-truth attacks are drawn as red dotted vertical reference lines (not a shaded fill).
ATTACK_LINE_COLOR = "red"


def _contiguous_runs(mask) -> list[tuple[int, int]]:
    """Return (start, end) index pairs for each contiguous run of True in a boolean sequence."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def alert_mask_for_model(timeline_df: pd.DataFrame, model_name: str, threshold: float) -> pd.Series:
    """Boolean mask of windows where a model scored at/above its own threshold (its alert regions).

    Unlike ``detect_threshold_crossings`` (rising edges only), this marks EVERY window that is in an
    alert state, so contiguous runs can be shaded as the model's detection bands.
    """
    column = model_column(model_name)
    if column not in timeline_df.columns:
        raise KeyError(f"Timeline is missing the {column!r} column for {model_name!r}")
    return timeline_df[column].astype(float) >= float(threshold)


def _shade_model_alert_spans(ax, index: pd.DatetimeIndex, alert_mask: pd.Series) -> int:
    """Shade each contiguous run of this pane's model-alert windows in amber. Returns span count."""
    mask = alert_mask.to_numpy().astype(bool)
    runs = _contiguous_runs(mask)
    for k, (i, j) in enumerate(runs):
        ax.axvspan(index[i], index[j], color=MODEL_ALERT_COLOR, alpha=MODEL_ALERT_ALPHA, zorder=0,
                   label="model alert" if k == 0 else None)
    return len(runs)


def _draw_attack_lines(ax, full_index: pd.DatetimeIndex, attack_mask: pd.Series) -> int:
    """Draw a red dotted vertical line at the ONSET of each ground-truth attack run on ``ax``.

    Ground truth is model-independent, so this is drawn from the FULL attack mask over the full
    axis (a reference overlay) rather than only up to a replay playhead. Returns the number of lines
    drawn (one per attack region onset)."""
    mask = attack_mask.to_numpy().astype(bool)
    runs = _contiguous_runs(mask)
    for k, (i, _j) in enumerate(runs):
        ax.axvline(full_index[i], color=ATTACK_LINE_COLOR, linewidth=1.0, linestyle=":",
                   zorder=1, label="actual attack" if k == 0 else None)
    return len(runs)


def build_timeline_figure(
    model_name: str,
    timeline_df: pd.DataFrame,
    threshold: float,
    attack_mask: pd.Series,
    *,
    figure: Figure | None = None,
    playhead_x=None,
    full_attack_mask: pd.Series | None = None,
) -> Figure:
    """Build the full-test-set score timeline for one model as a matplotlib Figure.

    Pure and Tk-free so both the GUI canvas and the unit tests can call it. Marker semantics:
      - exactly one score line (no per-point markers, to stay responsive for ~17k windows);
      - the model's own frozen threshold as a dashed horizontal line;
      - this pane's MODEL-ALERT regions shaded in AMBER (every contiguous run of windows where this
        model scored at/above its own threshold) — the prominent detection marker, per pane;
      - the ground-truth ACTUAL ATTACK regions drawn as RED DOTTED vertical reference lines (at each
        attack onset), model-independent and the same on every pane.

    ``attack_mask`` is the mask over the (possibly playhead-truncated) ``timeline_df`` view and is
    kept for API compatibility; the amber alert bands are computed from the view's scores so they
    reveal along with the playhead. ``full_attack_mask`` (optional) is the ground-truth mask over
    the FULL timeline, used to draw the red dotted attack lines across the whole axis as a static
    reference; when omitted it falls back to ``attack_mask`` (the revealed portion).

    When ``playhead_x`` is given (a timestamp), a vertical playhead line is drawn there so the replay
    sweep is visible; the caller still fixes the x-axis to the full range so the playhead advances
    across a stable axis. The caller is responsible for giving every pane the SAME x-axis range (see
    `shared_time_range`) so the two panes line up for side-by-side comparison and replay.
    """
    column = model_column(model_name)
    if column not in timeline_df.columns:
        raise KeyError(f"Timeline is missing the {column!r} column for {model_name!r}")

    fig = figure if figure is not None else Figure(figsize=(5, 1.4), dpi=100)
    ax = fig.add_subplot(111)

    index = timeline_df.index
    # Amber model-alert bands: shade this pane's own detection regions from the revealed scores.
    alert_mask = pd.Series(timeline_df[column].astype(float) >= float(threshold), index=index)
    _shade_model_alert_spans(ax, index, alert_mask)
    # Red dotted actual-attack lines: ground truth over the full axis (reference overlay).
    gt_mask = full_attack_mask if full_attack_mask is not None else attack_mask
    gt_index = gt_mask.index if hasattr(gt_mask, "index") else index
    _draw_attack_lines(ax, gt_index, gt_mask)

    ax.plot(index, timeline_df[column].to_numpy(), linewidth=0.6, color="#1f3b8c",
            label="score")
    ax.axhline(threshold, color="#d1491c", linewidth=1.0, linestyle="--", label="threshold")
    if playhead_x is not None:
        # Draw the playhead line but keep it OUT of the legend (label="_nolegend_"), so the legend
        # stays: score, threshold, model alert, actual attack. The sweeping line itself is unchanged.
        ax.axvline(playhead_x, color="#2a2a2a", linewidth=1.0, label="_nolegend_")

    ax.set_title(model_name, fontsize=9)
    ax.set_ylabel("score", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.margins(x=0)
    # Compact legend so amber=model alerts and red dotted=actual attacks are clearly labelled.
    ax.legend(loc="upper right", fontsize=5, framealpha=0.6, ncol=2)
    fig.tight_layout()
    return fig


def shared_time_range(timeline_df: pd.DataFrame) -> tuple:
    """The (min, max) timestamp of the shared index; apply to both panes' x-axis to align them."""
    index = timeline_df.index
    return index.min(), index.max()


def detect_threshold_crossings(
    timeline_df: pd.DataFrame,
    model_name: str,
    threshold: float,
) -> list[dict]:
    """Rising-edge threshold crossings for one model over the aligned frame (pure, Tk-free).

    A crossing is a window where the model's score first reaches/exceeds ``threshold`` after being
    below it (a rising edge). The very first window counts as a crossing if it is already at/above
    the threshold. This is exactly the "an alert just opened" moment the animated Mode B surfaces.

    Returns a list of records, in time order, each with:
      - ``index``     : integer position in the frame (for the replay stepper)
      - ``timestamp`` : the crossing window's timestamp
      - ``model``     : the pane label that fired
      - ``score``     : the score at the crossing
      - ``threshold`` : the frozen threshold used
      - ``severity``  : score / threshold (the same scale the backend's peak_severity uses)
      - ``label``     : the ground-truth label at that window (for the eval overlay; never sent to
                        the LLM)
    """
    column = model_column(model_name)
    if column not in timeline_df.columns:
        raise KeyError(f"Timeline is missing the {column!r} column for {model_name!r}")

    scores = timeline_df[column].to_numpy()
    index = timeline_df.index
    labels = timeline_df["label"].to_numpy() if "label" in timeline_df.columns else None
    thr = float(threshold)

    crossings: list[dict] = []
    prev_above = False
    for i, score in enumerate(scores):
        above = bool(score >= thr)
        if above and not prev_above:
            crossings.append({
                "index": i,
                "timestamp": index[i],
                "model": model_name,
                "score": float(score),
                "threshold": thr,
                "severity": (float(score) / thr) if thr else 0.0,
                "label": int(labels[i]) if labels is not None else None,
            })
        prev_above = above
    return crossings


def classify_click(
    timeline_df: pd.DataFrame,
    model_name: str,
    threshold: float,
    click_timestamp,
    *,
    tolerance=None,
) -> dict:
    """Map a graph click (a timestamp) to the nearest EVENT on this pane and classify it.

    Pure and Tk-free: given the aligned frame, the pane's model + frozen threshold and the click's
    x-position as a timestamp, decide what the user clicked. Returns a dict with a ``kind`` of:

      - ``"alert"``       : the click is on/near one of this model's threshold crossings (an amber
                            alert region). Carries ``crossing`` (the crossing record), its 0-based
                            ``alert_index`` among this model's crossings, and ``in_attack`` (True
                            when the crossing window is a ground-truth attack — a correct detection).
      - ``"missed_attack"``: the click is on/near a ground-truth attack ONSET where this model did
                            NOT alert anywhere in that attack region (a missed attack). Carries
                            ``timestamp`` (the attack onset) and ``model``.
      - ``"none"``        : no alert or attack is within ``tolerance`` of the click.

    When the click is near BOTH an alert and an attack onset, the nearer one wins; ties prefer the
    alert (actionable selection). ``tolerance`` is a ``pd.Timedelta`` (or anything
    ``pd.Timedelta`` accepts) bounding how far an event may be from the click to snap to it; it
    defaults to five median sampling steps of the frame's index (a reasonable snap window for the
    10-second WaDi cadence), or is unbounded when the index has fewer than two rows.
    """
    column = model_column(model_name)
    if column not in timeline_df.columns:
        raise KeyError(f"Timeline is missing the {column!r} column for {model_name!r}")

    index = timeline_df.index
    click_ts = pd.Timestamp(click_timestamp)
    if tolerance is None:
        if len(index) >= 2:
            step = pd.Series(index).diff().dropna().median()
            tol = step * 5
        else:
            tol = None
    else:
        tol = pd.Timedelta(tolerance)

    # Nearest model crossing (amber alert) to the click.
    crossings = detect_threshold_crossings(timeline_df, model_name, float(threshold))
    nearest_alert = None
    nearest_alert_gap = None
    for k, crossing in enumerate(crossings):
        gap = abs(pd.Timestamp(crossing["timestamp"]) - click_ts)
        if nearest_alert_gap is None or gap < nearest_alert_gap:
            nearest_alert_gap = gap
            nearest_alert = (k, crossing)

    # Nearest ground-truth attack-region onset to the click.
    attack_mask = attack_mask_from_labels(timeline_df).to_numpy().astype(bool)
    runs = _contiguous_runs(attack_mask)
    nearest_attack = None
    nearest_attack_gap = None
    for (i, j) in runs:
        gap = abs(pd.Timestamp(index[i]) - click_ts)
        if nearest_attack_gap is None or gap < nearest_attack_gap:
            nearest_attack_gap = gap
            nearest_attack = (i, j)

    within = lambda gap: gap is not None and (tol is None or gap <= tol)
    alert_ok = nearest_alert is not None and within(nearest_alert_gap)
    attack_ok = nearest_attack is not None and within(nearest_attack_gap)

    # Prefer the alert when it is at least as near as the attack (actionable selection; ties->alert).
    if alert_ok and (not attack_ok or nearest_alert_gap <= nearest_attack_gap):
        k, crossing = nearest_alert
        return {
            "kind": "alert",
            "alert_index": k,
            "crossing": crossing,
            "model": model_name,
            "in_attack": int(crossing.get("label") or 0) == 1,
        }
    if attack_ok:
        i, j = nearest_attack
        # Did this model alert anywhere inside this attack region? If so, select that crossing as a
        # correct detection; otherwise report an honest missed attack.
        run_start, run_end = index[i], index[j]
        for k, crossing in enumerate(crossings):
            cts = pd.Timestamp(crossing["timestamp"])
            if run_start <= cts <= run_end:
                return {
                    "kind": "alert",
                    "alert_index": k,
                    "crossing": crossing,
                    "model": model_name,
                    "in_attack": True,
                }
        return {"kind": "missed_attack", "timestamp": index[i], "model": model_name}
    return {"kind": "none"}


def _lookup_top_sensors(top_sensors: dict | None, timestamp, model_name: str) -> list[dict]:
    """Real per-window top sensors for a crossing, or [] when unavailable (honest empty).

    Returns [] for Isolation Forest and the Ensemble (no per-sensor attribution), and [] when the
    companion lookup is absent or has no entry for this timestamp/model. Each entry is
    ``{tag, err_share}`` as written by ``build_aligned_timeline.top_sensors_for_model``.
    """
    key = MODEL_ATTRIBUTION_KEYS.get(model_name)
    if key is None or not top_sensors:
        return []
    entry = top_sensors.get(str(timestamp))
    if not entry:
        return []
    return list(entry.get(key, []))


def build_alert_context(
    timeline_df: pd.DataFrame,
    crossing: dict,
    model_name: str,
    top_sensors: dict | None = None,
) -> dict:
    """Shape a Mode B crossing into an ``llm_context``-like dict for the proactive /api/chat call.

    Mode B works off the committed aligned scores plus the committed top-sensor companion
    (``top_sensors.json``). When ``top_sensors`` is supplied and the model exposes per-sensor error
    (LSTM-AE, Forecaster, Ridge), the context carries the window's real top contributing sensors so
    the detail pane and proactive chat get genuine attribution. Isolation Forest and the Ensemble
    carry an empty ``top_sensors`` list honestly (they have no per-sensor error), which the LLM
    anti-hallucination guard turns into a "no per-sensor attribution available" explanation. The
    context always carries the detector identity and peak timing/score/severity for the triage
    banding.
    """
    return {
        "detector": MODEL_EXPERIMENTS.get(model_name, model_name),
        "model": model_name,
        "mode": "animated-replay",
        "start_timestamp": str(crossing["timestamp"]),
        "peak_timestamp": str(crossing["timestamp"]),
        "peak_score": float(crossing["score"]),
        "threshold": float(crossing["threshold"]),
        "peak_severity": float(crossing["severity"]),
        "top_sensors": _lookup_top_sensors(top_sensors, crossing["timestamp"], model_name),
    }


def playhead_index(total: int, step: int) -> int:
    """Clamp a replay step to a valid 0-based frame index (last index once the sweep finishes)."""
    if total <= 0:
        return 0
    return max(0, min(step, total - 1))
