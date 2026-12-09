"""Shared time-indexed anomaly-score timelines for the desktop GUI's two graph panes.

Both the Isolation Forest and the LSTM-AE are plotted over the SAME, timestamp-aligned test
timeline so the curves are directly comparable. The data is held as one time-indexed DataFrame with
one score column per model plus the ground-truth label, which is the shape a future "running replay"
/ time-scrubbing demo would reveal incrementally (slice the frame up to the current timestamp and
redraw). This module only builds the static full-test figures today; the animation is intentionally
not built here, but the frame layout and the pure `build_timeline_figure` function are structured so
it can be added later without reshaping the data.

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

# Pane label -> the score column it plots in the aligned frame. The labels are the ones the user
# wants shown as-is ("Isolation Forest" and "LSTM-Autoencoder"); do not relabel.
MODEL_COLUMNS = {
    "Isolation Forest": "iforest_score",
    "LSTM-Autoencoder": "lstmae_score",
}


def load_aligned_timeline(csv_path: Path = TIMELINE_CSV) -> pd.DataFrame:
    """Read the committed aligned timeline into a timestamp-indexed frame.

    Columns: a DatetimeIndex named ``timestamp`` plus ``label`` (int ground truth) and one score
    column per model (``iforest_score``, ``lstmae_score``). Both models share this one time index,
    which is exactly what lets the two panes use an identical x-axis.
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


def attack_mask_from_labels(timeline_df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the ground-truth ATTACK windows (label == 1), indexed like the timeline."""
    return timeline_df["label"].astype(int) == 1


def _shade_attack_spans(ax, index: pd.DatetimeIndex, attack_mask: pd.Series) -> int:
    """Shade each contiguous run of attack windows on ``ax``. Returns the number of spans shaded."""
    mask = attack_mask.to_numpy().astype(bool)
    spans = 0
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            ax.axvspan(index[i], index[j], color="red", alpha=0.15, zorder=0,
                       label="attack" if spans == 0 else None)
            spans += 1
            i = j + 1
        else:
            i += 1
    return spans


def build_timeline_figure(
    model_name: str,
    timeline_df: pd.DataFrame,
    threshold: float,
    attack_mask: pd.Series,
    *,
    figure: Figure | None = None,
) -> Figure:
    """Build the full-test-set score timeline for one model as a matplotlib Figure.

    Pure and Tk-free so both the GUI canvas and the unit tests can call it. Draws exactly one score
    line (no per-point markers, to stay responsive for ~17k windows), the model's own frozen
    threshold as a horizontal line, and the ground-truth attack regions shaded from the label column.

    The caller is responsible for giving every pane the SAME x-axis range (see
    `shared_time_range`) so the two panes line up for side-by-side comparison and future replay.
    """
    column = MODEL_COLUMNS.get(model_name)
    if column is None:
        raise KeyError(f"Unknown model {model_name!r}; expected one of {list(MODEL_COLUMNS)}")
    if column not in timeline_df.columns:
        raise KeyError(f"Timeline is missing the {column!r} column for {model_name!r}")

    fig = figure if figure is not None else Figure(figsize=(5, 1.4), dpi=100)
    ax = fig.add_subplot(111)

    index = timeline_df.index
    ax.plot(index, timeline_df[column].to_numpy(), linewidth=0.6, color="#1f3b8c",
            label="score")
    ax.axhline(threshold, color="#d1491c", linewidth=1.0, linestyle="--", label="threshold")
    _shade_attack_spans(ax, index, attack_mask)

    ax.set_title(model_name, fontsize=9)
    ax.set_ylabel("score", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.margins(x=0)
    fig.tight_layout()
    return fig


def shared_time_range(timeline_df: pd.DataFrame) -> tuple:
    """The (min, max) timestamp of the shared index; apply to both panes' x-axis to align them."""
    index = timeline_df.index
    return index.min(), index.max()
