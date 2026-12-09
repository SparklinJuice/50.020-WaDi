"""Regenerate the committed aligned-timeline artifact the GUI reads.

Produces two small, tracked files under gui/data/:
  - aligned_timeline.csv : timestamp, label, iforest_score, lstmae_score  (one row per aligned
                           test window, both models on the SAME timestamp index)
  - thresholds.json      : each model's frozen threshold, keyed by the GUI pane label

Both score series are REAL, produced by the models' own frozen pipelines on the real test split:
  - Isolation Forest : re-runs iforest/baseline_iforest.py for the UNSUPERVISED experiment, which
                       writes per-window test_scores.csv (timestamp,label,score,segment_id). This is
                       a cheap scikit-learn recompute (no deep training).
  - LSTM-AE          : reuses the frozen lstm_ae_unsupervised_v3 test_scores.csv if present (a
                       no-grad forward pass already produced it); otherwise re-scores via
                       evaluate_lstm_autoencoder.py using the committed checkpoint (never retrains).

The two series are inner-joined ON TIMESTAMP (same approach the ensemble uses) so both are plotted
over the exact same shared time index. The per-window multi-column score dumps are gitignored; only
the compact 4-column aligned CSV + the tiny thresholds file are committed, so the demo works on a
fresh checkout without any recompute, and the GUI falls back to running this script if they are
absent.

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

IFOREST_ARTIFACTS = REPO_ROOT / "iforest" / "artifacts" / IFOREST_EXPERIMENT
LSTMAE_ARTIFACTS = REPO_ROOT / "lstmae" / "artifacts" / LSTMAE_EXPERIMENT


def _load_threshold(threshold_json: Path) -> float:
    return float(json.loads(threshold_json.read_text(encoding="utf-8"))["threshold"])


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


def _subprocess_env() -> dict:
    import os

    return dict(os.environ)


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


def _read_scores(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["timestamp", "label", "score"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{path} scores are not timestamp-ordered")
    return frame


def build(iforest_scores: Path, lstmae_scores: Path) -> pd.DataFrame:
    """Inner-join the two models' per-window test scores on timestamp into the shared timeline."""
    iforest = _read_scores(iforest_scores).rename(columns={"score": "iforest_score"})
    lstmae = _read_scores(lstmae_scores).rename(columns={"score": "lstmae_score", "label": "label_ae"})
    merged = iforest.merge(lstmae, on="timestamp", how="inner")
    if (merged["label"].astype(int) != merged["label_ae"].astype(int)).any():
        raise ValueError("iforest and lstmae disagree on a window label; splits are not comparable")
    aligned = merged[["timestamp", "label", "iforest_score", "lstmae_score"]].copy()
    aligned["label"] = aligned["label"].astype(int)
    aligned = aligned.sort_values("timestamp").reset_index(drop=True)
    return aligned


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Regenerating Isolation Forest scores ({IFOREST_EXPERIMENT}) ...")
    iforest_scores = regenerate_iforest_scores()
    print(f"Locating LSTM-AE scores ({LSTMAE_EXPERIMENT}) ...")
    lstmae_scores = locate_lstmae_scores()

    aligned = build(iforest_scores, lstmae_scores)
    out_csv = DATA_DIR / "aligned_timeline.csv"
    aligned.to_csv(out_csv, index=False)

    thresholds = {
        "Isolation Forest": _load_threshold(IFOREST_ARTIFACTS / "threshold.json"),
        "LSTM-Autoencoder": _load_threshold(LSTMAE_ARTIFACTS / "threshold.json"),
        "_meta": {
            "iforest_experiment": IFOREST_EXPERIMENT,
            "lstmae_experiment": LSTMAE_EXPERIMENT,
        },
    }
    out_json = DATA_DIR / "thresholds.json"
    out_json.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    attacks = int(aligned["label"].sum())
    print(f"Wrote {out_csv} ({len(aligned):,} aligned windows, {attacks:,} attack windows)")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
