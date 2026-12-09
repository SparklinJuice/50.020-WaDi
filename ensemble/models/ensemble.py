"""Combine three frozen WaDi detectors into one ensemble.

Members (the project's three strong detectors; the Isolation Forest baseline is excluded):
  - sensorreg : per-sensor Ridge regressor  (sensorreg/artifacts/sensorreg_unsupervised_v1/)
  - lstmae    : LSTM autoencoder v3          (committed scores in ../inputs/lstmae_v3_seed42/)
  - lstmfc    : LSTM forecaster v3           (lstmfc/artifacts/lstm_fc_unsupervised_v3/)

Nothing here retrains a member. Each member has already been trained and frozen, and writes a
per-window score CSV (`timestamp,label,score,err_*`) for the normal-validation split and the test
split. This module reads those frozen CSVs, aligns them on timestamp (inner join, because the
forecaster's window is one step longer and so drops a few edge windows), and offers two combination
strategies:

  OR-vote          : a window is flagged if ANY member flags it at its own frozen threshold.
  weighted-average : standardise each member's score with z-score stats fit on the NORMAL validation
                     rows only (no test leakage), combine with weights into one continuous ensemble
                     score, then freeze a single ensemble threshold on the normal validation score.

Metric / threshold / episode math is reused from lstmae via `shared.lae` -- never reimplemented.

Split-comparability (verified, inner-join is valid): sensorreg and lstmfc both build their
experiment from `lae.get_experiment("lstm_ae_unsupervised_v3")` and replace only the name/artifact
dir, so all three members share the same preprocessed splits, the same normal val_threshold freeze
sub-split and the same test window. The only difference is window size (lstmfc = 21 vs 20), which
shifts the forecaster's first window-end per segment by one step; the timestamp inner join drops
exactly those few edge windows so every member is compared on identical windows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from shared import ROOT, lae


@dataclass(frozen=True)
class Member:
    """One frozen member detector: where its val/test score CSVs and threshold.json live."""

    key: str
    val_csv: Path
    test_csv: Path
    threshold_json: Path

    def scores_path(self, split: str) -> Path:
        if split == "val":
            return self.val_csv
        if split == "test":
            return self.test_csv
        raise ValueError(f"Unknown split {split!r}; expected 'val' or 'test'")

    def frozen_threshold(self) -> float:
        return float(json.loads(self.threshold_json.read_text())["threshold"])


def members(root: Path | None = None) -> dict[str, Member]:
    """The three members and the frozen artifacts the ensemble reads for each.

    sensorreg + lstmfc read their score CSVs in place from their own artifacts dir. lstmae reads the
    committed, reproducible copy under ensemble/inputs/lstmae_v3_seed42/ (single seed 42) because the
    live lstmae CSVs are gitignored; its threshold.json is copied alongside them.
    """
    root = (root or ROOT).resolve()
    ensemble = root / "ensemble"
    ae_inputs = ensemble / "inputs" / "lstmae_v3_seed42"
    sensorreg = root / "sensorreg" / "artifacts" / "sensorreg_unsupervised_v1"
    lstmfc = root / "lstmfc" / "artifacts" / "lstm_fc_unsupervised_v3"
    return {
        "sensorreg": Member(
            "sensorreg", sensorreg / "val_scores.csv", sensorreg / "test_scores.csv",
            sensorreg / "threshold.json"),
        "lstmae": Member(
            "lstmae", ae_inputs / "val_scores.csv", ae_inputs / "test_scores.csv",
            ae_inputs / "threshold.json"),
        "lstmfc": Member(
            "lstmfc", lstmfc / "val_scores.csv", lstmfc / "test_scores.csv",
            lstmfc / "threshold.json"),
    }


def load_member_scores(member: Member, split: str) -> pd.DataFrame:
    """Read one member's frozen `{split}_scores.csv` -> columns timestamp, label, score.

    Only the three shared columns are kept (the per-feature err_* columns are dropped; the ensemble
    combines the single window score). timestamp is parsed; the frame is left timestamp-ordered.
    """
    frame = pd.read_csv(member.scores_path(split), usecols=["timestamp", "label", "score"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{member.key} {split} scores are not timestamp-ordered")
    return frame


#: Members whose window labelling is the canonical size-20 ground truth. A member with a longer
#: window (lstmfc, size 21) legitimately labels an attack's trailing-edge window as attack while
#: these do not; the ensemble uses the size-20 convention as the shared ground truth so its numbers
#: are directly comparable to the project's single-model rows (all reported on size-20 labels).
CANONICAL_LABEL_MEMBERS = ("sensorreg", "lstmae")


def align_by_timestamp(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Inner-join every member on timestamp so all are compared on identical windows.

    Returns (aligned, info). `aligned` has columns timestamp, label, score_<member> per member.
    `info` reports the aligned row count and how many joined timestamps the members' own labels
    disagree on.

    The canonical shared `label` is taken from the size-20 members (see CANONICAL_LABEL_MEMBERS),
    which agree with each other on every row. The only expected disagreement is lstmfc's longer
    (size-21) window labelling an attack's trailing-edge window as attack where the size-20 members
    do not -- a benign window-size artifact, not a split mismatch. Any disagreement that is NOT this
    pattern (e.g. the size-20 members disagreeing with each other) is a real bug and raises.
    """
    if not frames:
        raise ValueError("align_by_timestamp received no member frames")
    merged: pd.DataFrame | None = None
    for key, frame in frames.items():
        part = frame.rename(columns={"score": f"score_{key}", "label": f"label_{key}"})
        merged = part if merged is None else merged.merge(part, on="timestamp", how="inner")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    label_cols = [c for c in merged.columns if c.startswith("label_")]
    canonical_cols = [f"label_{k}" for k in CANONICAL_LABEL_MEMBERS if f"label_{k}" in merged.columns]
    if not canonical_cols:
        raise ValueError("No canonical (size-20) label member present to source the shared label")

    canonical = merged[canonical_cols].to_numpy()
    if not (canonical == canonical[:, [0]]).all():
        raise ValueError("Size-20 members disagree on a label; splits are not comparable")

    shared = merged[canonical_cols[0]].to_numpy().astype(int)
    all_labels = merged[label_cols].to_numpy().astype(int)
    row_disagree = ~(all_labels == shared[:, None]).all(axis=1)
    label_disagreements = int(row_disagree.sum())

    out = pd.DataFrame({"timestamp": merged["timestamp"], "label": shared})
    for key in frames:
        out[f"score_{key}"] = merged[f"score_{key}"].astype(float)
    info = {
        "aligned_windows": int(len(out)),
        "label_disagreements": label_disagreements,
        "canonical_label_members": list(CANONICAL_LABEL_MEMBERS),
    }
    return out, info


def member_keys(aligned: pd.DataFrame) -> list[str]:
    return [c[len("score_"):] for c in aligned.columns if c.startswith("score_")]


def member_flags(aligned: pd.DataFrame, thresholds: dict[str, float]) -> np.ndarray:
    """Per-window boolean vote from each member: score_<key> >= its own frozen threshold.

    Returns an (n_windows, n_members) boolean array in `member_keys(aligned)` column order.
    """
    keys = member_keys(aligned)
    return np.column_stack([
        aligned[f"score_{key}"].to_numpy() >= float(thresholds[key]) for key in keys
    ])


def vote_count(aligned: pd.DataFrame, thresholds: dict[str, float]) -> np.ndarray:
    """Number of members flagging each window at their own frozen thresholds (0..n)."""
    return member_flags(aligned, thresholds).sum(axis=1).astype(int)


def k_of_n_vote(aligned: pd.DataFrame, thresholds: dict[str, float], k: int) -> np.ndarray:
    """A window is flagged if AT LEAST k of the n members flag it at their own frozen thresholds.

    k=1 is the OR-vote (any member), k=n is the AND-vote (unanimous). No new threshold is frozen:
    each member uses its own already-frozen per-member threshold.
    """
    keys = member_keys(aligned)
    n = len(keys)
    if not 1 <= k <= n:
        raise ValueError(f"k must be in 1..{n} for {n} members; got {k}")
    return vote_count(aligned, thresholds) >= k


def or_vote(aligned: pd.DataFrame, thresholds: dict[str, float]) -> np.ndarray:
    """A window is flagged if ANY member's score meets its own frozen threshold (k_of_n_vote, k=1)."""
    return k_of_n_vote(aligned, thresholds, 1)


def zscore_stats(aligned_val: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per-member z-score mean/std fit on the NORMAL validation rows only (label == 0).

    Fitting on normal rows only keeps the standardisation independent of attack behaviour and of the
    test split. std uses ddof=0; a degenerate zero-std member falls back to 1.0 so z-scores stay
    finite.
    """
    normal = aligned_val[aligned_val["label"] == 0]
    if normal.empty:
        raise ValueError("No normal validation rows to fit z-score stats")
    stats: dict[str, dict[str, float]] = {}
    for key in member_keys(aligned_val):
        col = normal[f"score_{key}"].to_numpy(dtype=np.float64)
        std = float(col.std(ddof=0))
        stats[key] = {"mean": float(col.mean()), "std": std if std > 0 else 1.0}
    return stats


def standardize(aligned: pd.DataFrame, stats: dict[str, dict[str, float]]) -> dict[str, np.ndarray]:
    """z = (score - mean) / std per member, using stats fit on normal validation rows."""
    return {
        key: (aligned[f"score_{key}"].to_numpy(dtype=np.float64) - stats[key]["mean"]) / stats[key]["std"]
        for key in member_keys(aligned)
    }


def weighted_average(
    aligned: pd.DataFrame, weights: dict[str, float], stats: dict[str, dict[str, float]]
) -> np.ndarray:
    """One continuous ensemble score: weighted mean of the members' standardised z-scores.

    Weights are normalised to sum to 1 so the combined score keeps the z-score scale regardless of
    the raw weight magnitudes.
    """
    z = standardize(aligned, stats)
    keys = member_keys(aligned)
    total = sum(float(weights[k]) for k in keys)
    if total <= 0:
        raise ValueError("Ensemble weights must sum to a positive number")
    combined = np.zeros(len(aligned), dtype=np.float64)
    for key in keys:
        combined += (float(weights[key]) / total) * z[key]
    return combined
