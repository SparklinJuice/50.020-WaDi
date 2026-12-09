"""Regenerate the committed aligned-timeline artifact the GUI reads.

Produces two small, tracked files under gui/data/:
  - aligned_timeline.csv : timestamp, label, iforest_score, lstmae_score, lstmfc_score,
                           sensorreg_score  (one row per aligned test window, all four models on the
                           SAME timestamp index)
  - thresholds.json      : each model's frozen threshold, keyed by the GUI pane label

All four score series are REAL, produced by the models' own frozen pipelines on the real test split:
  - Isolation Forest : re-runs iforest/baseline_iforest.py for the UNSUPERVISED experiment, which
                       writes per-window test_scores.csv (timestamp,label,score,segment_id). This is
                       a cheap scikit-learn recompute (no deep training).
  - LSTM-AE          : reuses the frozen lstm_ae_unsupervised_v3 test_scores.csv if present (a
                       no-grad forward pass already produced it); otherwise re-scores via
                       evaluate_lstm_autoencoder.py using the committed checkpoint (never retrains).
  - Forecaster       : reuses the committed lstm_fc_unsupervised_v3 test_scores.csv (no-grad forward
                       pass already produced it); otherwise re-scores via evaluate_lstm_forecaster.py.
  - Ridge            : reuses the frozen sensorreg_unsupervised_v1 test_scores.csv if present;
                       otherwise re-scores via evaluate_sensor_regressor.py (never retrains).

The series are inner-joined ON TIMESTAMP (same approach the ensemble uses) so all four are plotted
over the exact same shared time index. The forecaster's first window starts one 10-second step later
than the others, so the inner join drops that single unmatched edge row. The per-window multi-column
score dumps are gitignored; only the compact 6-column aligned CSV + the tiny thresholds file are
committed, so the demo works on a fresh checkout without any recompute, and the GUI falls back to
running this script if they are absent.

Usage (from repo root):
    .venv/bin/python gui/build_aligned_timeline.py

Headline artifacts (evaluation.json / threshold.json / ui exports) are left byte-identical: the
iforest recompute is deterministic (seed 42) and this script reads, never rewrites, those files.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"

IFOREST_EXPERIMENT = "iforest_unsupervised"
LSTMAE_EXPERIMENT = "lstm_ae_unsupervised_v3"
LSTMFC_EXPERIMENT = "lstm_fc_unsupervised_v3"
SENSORREG_EXPERIMENT = "sensorreg_unsupervised_v1"

IFOREST_ARTIFACTS = REPO_ROOT / "iforest" / "artifacts" / IFOREST_EXPERIMENT
LSTMAE_ARTIFACTS = REPO_ROOT / "lstmae" / "artifacts" / LSTMAE_EXPERIMENT
LSTMFC_ARTIFACTS = REPO_ROOT / "lstmfc" / "artifacts" / LSTMFC_EXPERIMENT
SENSORREG_ARTIFACTS = REPO_ROOT / "sensorreg" / "artifacts" / SENSORREG_EXPERIMENT


def _load_threshold(threshold_json: Path) -> float:
    return float(json.loads(threshold_json.read_text(encoding="utf-8"))["threshold"])


def _subprocess_env() -> dict:
    import os

    return dict(os.environ)


def regenerate_iforest_scores() -> Path:
    """Re-run the Isolation Forest baseline (unsupervised) and return its test_scores.csv path.

    baseline_iforest.py writes to <root>/artifacts/<experiment>/, and reads the attack catalogue from
    <root>/wadi_attack_catalogue.csv while the repo keeps it under data_exploration/. We run with a
    temporary symlink so nothing in the tree or the committed iforest artifacts is modified, then read
    the regenerated test_scores.csv from the run output directory.
    """
    iforest_dir = REPO_ROOT / "iforest"
    lstmae_dir = REPO_ROOT / "lstmae"
    catalogue_src = REPO_ROOT / "data_exploration" / "wadi_attack_catalogue.csv"
    catalogue_link = REPO_ROOT / "wadi_attack_catalogue.csv"
    # The run writes artifacts under <root>/artifacts/<exp>/ (root == repo root here).
    run_output = REPO_ROOT / "artifacts" / IFOREST_EXPERIMENT / "test_scores.csv"

    created_link = False
    if not catalogue_link.exists():
        catalogue_link.symlink_to(catalogue_src.relative_to(REPO_ROOT))
        created_link = True
    try:
        env_path = f"{iforest_dir}:{lstmae_dir}"
        subprocess.run(
            [sys.executable, "baseline_iforest.py", "--experiment", IFOREST_EXPERIMENT],
            cwd=iforest_dir,
            env={**_subprocess_env(), "PYTHONPATH": env_path},
            check=True,
        )
    finally:
        if created_link:
            catalogue_link.unlink()
    if not run_output.is_file():
        raise FileNotFoundError(f"iforest run did not produce {run_output}")
    return run_output


def locate_lstmae_scores() -> Path:
    """Return the LSTM-AE per-window test_scores.csv, re-scoring from the checkpoint if absent.

    Never retrains: if the CSV is missing it calls evaluate_lstm_autoencoder.py, a no-grad forward
    pass that requires only the committed checkpoint + frozen threshold.
    """
    scores = LSTMAE_ARTIFACTS / "test_scores.csv"
    if scores.is_file():
        return scores
    checkpoint = LSTMAE_ARTIFACTS / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"LSTM-AE test_scores.csv and checkpoint are both missing under {LSTMAE_ARTIFACTS}; "
            "cannot re-score without the frozen checkpoint (retraining is not allowed)."
        )
    lstmae_dir = REPO_ROOT / "lstmae"
    subprocess.run(
        [sys.executable, "evaluate_lstm_autoencoder.py", "--experiment", LSTMAE_EXPERIMENT],
        cwd=lstmae_dir,
        env={**_subprocess_env(), "PYTHONPATH": str(lstmae_dir)},
        check=True,
    )
    if not scores.is_file():
        raise FileNotFoundError(f"LSTM-AE re-score did not produce {scores}")
    return scores


def locate_lstmfc_scores() -> Path:
    """Return the Forecaster per-window test_scores.csv, re-scoring from the checkpoint if absent.

    The forecaster's test_scores.csv is committed; if absent it re-scores via
    evaluate_lstm_forecaster.py (a no-grad forward pass on the frozen checkpoint; never retrains).
    """
    scores = LSTMFC_ARTIFACTS / "test_scores.csv"
    if scores.is_file():
        return scores
    checkpoint = LSTMFC_ARTIFACTS / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Forecaster test_scores.csv and checkpoint are both missing under {LSTMFC_ARTIFACTS}; "
            "cannot re-score without the frozen checkpoint (retraining is not allowed)."
        )
    lstmfc_dir = REPO_ROOT / "lstmfc"
    lstmae_dir = REPO_ROOT / "lstmae"
    subprocess.run(
        [sys.executable, "evaluate_lstm_forecaster.py", "--experiment", LSTMFC_EXPERIMENT],
        cwd=lstmfc_dir,
        env={**_subprocess_env(), "PYTHONPATH": f"{lstmfc_dir}:{lstmae_dir}"},
        check=True,
    )
    if not scores.is_file():
        raise FileNotFoundError(f"Forecaster re-score did not produce {scores}")
    return scores


def locate_sensorreg_scores() -> Path:
    """Return the Ridge per-window test_scores.csv, re-scoring from the frozen model if absent.

    Never retrains: if the CSV is missing it calls evaluate_sensor_regressor.py, which scores the
    frozen per-sensor Ridge models on the real test windows.
    """
    scores = SENSORREG_ARTIFACTS / "test_scores.csv"
    if scores.is_file():
        return scores
    sensorreg_dir = REPO_ROOT / "sensorreg"
    lstmae_dir = REPO_ROOT / "lstmae"
    subprocess.run(
        [sys.executable, "evaluate_sensor_regressor.py", "--experiment", SENSORREG_EXPERIMENT],
        cwd=sensorreg_dir,
        env={**_subprocess_env(), "PYTHONPATH": f"{sensorreg_dir}:{lstmae_dir}"},
        check=True,
    )
    if not scores.is_file():
        raise FileNotFoundError(f"Ridge re-score did not produce {scores}")
    return scores


def _read_scores(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["timestamp", "label", "score"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{path} scores are not timestamp-ordered")
    return frame


def build(
    iforest_scores: Path,
    lstmae_scores: Path,
    lstmfc_scores: Path,
    sensorreg_scores: Path,
) -> pd.DataFrame:
    """Inner-join the four models' per-window test scores on timestamp into the shared timeline."""
    iforest = _read_scores(iforest_scores).rename(columns={"score": "iforest_score"})
    lstmae = _read_scores(lstmae_scores).rename(
        columns={"score": "lstmae_score", "label": "label_ae"})
    lstmfc = _read_scores(lstmfc_scores).rename(
        columns={"score": "lstmfc_score", "label": "label_fc"})
    sensorreg = _read_scores(sensorreg_scores).rename(
        columns={"score": "sensorreg_score", "label": "label_sr"})

    merged = (
        iforest.merge(lstmae, on="timestamp", how="inner")
        .merge(lstmfc, on="timestamp", how="inner")
        .merge(sensorreg, on="timestamp", how="inner")
    )
    # Every model labels the same test windows. The reconstruction models (LSTM-AE, Ridge) and the
    # iforest baseline score a window over the SAME span, so their labels must agree row-for-row; a
    # disagreement there means the splits are not comparable and is a hard error. The forecaster
    # predicts the NEXT step, so its window spans one 10-second step differently and a handful of
    # windows that straddle an attack boundary get the opposite label. That is an expected edge
    # effect of the shifted window, not a split mismatch, so it is only warned about; iforest's
    # `label` stays the canonical ground truth the GUI shades.
    for other in ("label_ae", "label_sr"):
        if (merged["label"].astype(int) != merged[other].astype(int)).any():
            raise ValueError(
                f"models disagree on a window label ({other}); splits are not comparable")
    fc_disagree = int((merged["label"].astype(int) != merged["label_fc"].astype(int)).sum())
    if fc_disagree:
        print(
            f"NOTE: Forecaster disagrees on {fc_disagree} boundary window label(s) due to its "
            "one-step-ahead window shift; keeping iforest's label as ground truth.")

    aligned = merged[
        ["timestamp", "label", "iforest_score", "lstmae_score", "lstmfc_score", "sensorreg_score"]
    ].copy()
    aligned["label"] = aligned["label"].astype(int)
    aligned = aligned.sort_values("timestamp").reset_index(drop=True)
    return aligned


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Regenerating Isolation Forest scores ({IFOREST_EXPERIMENT}) ...")
    iforest_scores = regenerate_iforest_scores()
    print(f"Locating LSTM-AE scores ({LSTMAE_EXPERIMENT}) ...")
    lstmae_scores = locate_lstmae_scores()
    print(f"Locating Forecaster scores ({LSTMFC_EXPERIMENT}) ...")
    lstmfc_scores = locate_lstmfc_scores()
    print(f"Locating Ridge scores ({SENSORREG_EXPERIMENT}) ...")
    sensorreg_scores = locate_sensorreg_scores()

    aligned = build(iforest_scores, lstmae_scores, lstmfc_scores, sensorreg_scores)
    out_csv = DATA_DIR / "aligned_timeline.csv"
    aligned.to_csv(out_csv, index=False)

    thresholds = {
        "Isolation Forest": _load_threshold(IFOREST_ARTIFACTS / "threshold.json"),
        "LSTM-Autoencoder": _load_threshold(LSTMAE_ARTIFACTS / "threshold.json"),
        "Forecaster": _load_threshold(LSTMFC_ARTIFACTS / "threshold.json"),
        "Ridge": _load_threshold(SENSORREG_ARTIFACTS / "threshold.json"),
        "_meta": {
            "iforest_experiment": IFOREST_EXPERIMENT,
            "lstmae_experiment": LSTMAE_EXPERIMENT,
            "lstmfc_experiment": LSTMFC_EXPERIMENT,
            "sensorreg_experiment": SENSORREG_EXPERIMENT,
        },
    }
    out_json = DATA_DIR / "thresholds.json"
    out_json.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    attacks = int(aligned["label"].sum())
    print(f"Wrote {out_csv} ({len(aligned):,} aligned windows, {attacks:,} attack windows)")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
