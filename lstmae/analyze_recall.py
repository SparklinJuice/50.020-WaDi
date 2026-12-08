"""Why are attacks missed, and which cheap levers raise recall? (post-hoc, on saved scores)

    python analyze_recall.py --experiment lstm_ae_unsupervised_v3           # autoencoder
    python analyze_recall.py --score-dir ../lstmfc/artifacts/lstm_fc_unsupervised_v3

Works from `val_scores.csv` and `test_scores.csv` (per-window, per-sensor errors) and `threshold.json`
(frozen score definition), so it needs no model and no retraining. All thresholds below are calibrated
on VALIDATION scores only (4 chronological blocks, largest block); test labels are used only to score.

  1. per-attack breakdown   which attacks are missed, how close they came, which sensors moved
  2. per-sensor thresholds  alert when ANY sensor exceeds its own validation p99.5 (instead of a global top-k)
  3. CUSUM                  accumulate small persistent deviations of the window score

Outputs (next to the scores): recall_attacks.csv, recall_variants.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import lstm_autoencoder as lae

DRIFT_START = pd.Timestamp("2017-10-10 15:49:40")  # diagnostic label only (see artifacts/dropped_after_split.json)


def load(score_dir: Path, split: str):
    frame = pd.read_csv(score_dir / f"{split}_scores.csv")
    err_cols = [c for c in frame.columns if c.startswith("err_")]
    return (pd.DatetimeIndex(frame["timestamp"]), frame["label"].to_numpy(int),
            frame[err_cols].to_numpy(np.float64), [c[4:] for c in err_cols])


def run_ids(ends: pd.DatetimeIndex) -> np.ndarray:
    ns = ends.values.astype("datetime64[ns]").astype(np.int64)
    return np.concatenate([[0], np.cumsum(np.diff(ns) != lae.STEP_SECONDS * 1_000_000_000)])


def cusum(x: np.ndarray, ends, mu: float, allowance: float) -> np.ndarray:
    out = np.zeros_like(x)
    rid = run_ids(ends)
    c = 0.0
    for i in range(len(x)):
        if i and rid[i] != rid[i - 1]:
            c = 0.0
        c = max(0.0, c + x[i] - mu - allowance)
        out[i] = c
    return out


def evaluate(name, val_scores, test_scores, labels, test_ends) -> dict:
    threshold, _ = lae.calibrate_threshold_blocks(val_scores, 4, "percentile", 99.0, "max")
    m = lae.window_metrics(labels, test_scores, threshold)
    eps = lae.evaluate_episodes(labels, test_scores >= threshold, test_ends)
    return {"variant": name, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "precision": m["precision"],
            "recall": m["recall"], "false_alarm_rate": m["false_positive_rate"],
            "attacks_detected": f"{sum(e['detected'] for e in eps)}/{len(eps)}"}


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Recall analysis on saved scores")
    parser.add_argument("--experiment", default="lstm_ae_unsupervised_v3")
    parser.add_argument("--score-dir", type=Path, default=None, help="folder with val/test_scores.csv + threshold.json")
    args = parser.parse_args(argv)
    score_dir = (args.score_dir or lae.ROOT / "lstmae" / "artifacts" / args.experiment).resolve()

    info = json.loads((score_dir / "threshold.json").read_text())
    spec = info["score"]
    raw_spec = {k: v for k, v in spec.items() if k not in ("smooth_windows", "persist_windows")}
    smooth, persist = spec.get("smooth_windows", 1), spec.get("persist_windows", 1)
    v_ends, _, v_err, feats = load(score_dir, "val")
    t_ends, labels, t_err, _ = load(score_dir, "test")
    scales = np.asarray(spec.get("feature_scales", spec["feature_medians"]))

    # ------------------------------------------------------------------ 1. per-attack breakdown
    thr = float(info["threshold"])
    test_scores = lae.score_windows(t_err, t_ends, spec)
    norm = np.minimum(t_err / scales, spec["cap"])
    rows = []
    for k, ep in enumerate(lae.find_episodes(labels, t_ends), start=1):
        a, b = ep["first_index"], ep["last_index"]
        seg = slice(a, b + 1)
        top = np.argsort(norm[seg].mean(axis=0))[::-1][:3]
        rows.append({"episode": k, "start": str(t_ends[a]), "windows": b - a + 1,
                     "detected": bool((test_scores[seg] >= thr).any()),
                     "peak_score_over_threshold": float(test_scores[seg].max() / thr),
                     "after_drift_start": bool(t_ends[a] >= DRIFT_START),
                     "top_sensors": ", ".join(feats[i] for i in top)})
    attacks = pd.DataFrame(rows)
    attacks.to_csv(score_dir / "recall_attacks.csv", index=False)
    print(attacks.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ------------------------------------------------------------------ variants (calibrated on validation)
    results = [evaluate("baseline (frozen score, 4-block threshold)",
                        lae.score_windows(v_err, v_ends, spec), test_scores, labels, t_ends)]
    # 2. per-sensor thresholds: each sensor against its OWN validation p99.5, any sensor can alert
    v_norm, t_norm = np.minimum(v_err / scales, spec["cap"]), norm
    q = np.maximum(np.quantile(v_norm, 0.995, axis=0), 1.0)
    for persist_n, label in ((persist, f"persist {persist}"), (1, "no persistence")):
        s_val = lae.temporal_scores((v_norm / q).max(axis=1), v_ends, smooth, persist_n)
        s_test = lae.temporal_scores((t_norm / q).max(axis=1), t_ends, smooth, persist_n)
        results.append(evaluate(f"2. any sensor over its own p99.5 ({label})", s_val, s_test, labels, t_ends))
    # 3. CUSUM on the raw window score
    raw_val, raw_test = lae.aggregate_scores(v_err, raw_spec), lae.aggregate_scores(t_err, raw_spec)
    mu, sd = float(raw_val.mean()), float(raw_val.std())
    for kappa in (0.5, 1.0):
        results.append(evaluate(f"3. CUSUM of window score (allowance {kappa} sd)",
                                cusum(raw_val, v_ends, mu, kappa * sd), cusum(raw_test, t_ends, mu, kappa * sd),
                                labels, t_ends))
    table = pd.DataFrame(results)
    table.to_csv(score_dir / "recall_variants.csv", index=False)
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


if __name__ == "__main__":
    main()
