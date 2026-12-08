"""Evaluate a frozen per-sensor Ridge detector on the test split.

    python evaluate_sensor_regressor.py --experiment sensorreg_unsupervised_v1

Refuses to run unless threshold.json is paired (by SHA-256) with the current model.joblib and
feature list. Test labels are used only to compute metrics here. Outputs (artifacts/<experiment>/):
test_scores.csv, evaluation.json, episodes.csv  -- same layout as lstmae/lstmfc.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import sensor_regressor as sr
from shared import ROOT, lae


def verify_freeze(threshold_info: dict, model_path: Path, feature_names: list[str]) -> None:
    """Fail if threshold.json is not paired with this model.joblib and feature list."""
    freeze = threshold_info.get("freeze", {})
    if freeze.get("model_sha256") != lae.sha256_file(model_path):
        raise ValueError(
            "threshold.json was not produced from the current model.joblib "
            "(model SHA-256 mismatch); re-run training/calibration")
    if freeze.get("feature_list_sha256") != lae.feature_list_hash(feature_names):
        raise ValueError("threshold.json feature-list SHA-256 does not match the current feature list")


def top_features(contributions: np.ndarray, mask: np.ndarray, features: list[str], k: int = 10) -> list[dict]:
    if not mask.any():
        return []
    share = contributions[mask].sum(axis=0) / contributions[mask].sum()
    return [{"feature": features[i], "error_share": float(share[i]),
             "mean_error": float(contributions[mask][:, i].mean())} for i in np.argsort(share)[::-1][:k]]


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Evaluate a frozen per-sensor Ridge detector on WaDi test windows")
    parser.add_argument("--experiment", choices=sr.EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    exp = sr.get_experiment(args.experiment, root)
    out = exp.artifact_dir
    features = lae.load_feature_names(exp.feature_names_path)

    # ---- verify the freeze before touching test data
    info = json.loads((out / "threshold.json").read_text())
    model_path = out / "model.joblib"
    verify_freeze(info, model_path, features)
    model = sr.PerSensorRidge.load(model_path)
    threshold, spec, size = float(info["threshold"]), info["score"], int(info["window_size"])

    # ---- post-freeze: test data and labels
    test_df = lae.load_split(exp.processed_dir, "test", features, exp.clip_sigma)       # STEP 0
    w = lae.build_windows(test_df, features, size, 1, "test")
    if w.labels.all() or not w.labels.any():
        raise ValueError("Test split must contain both normal and attack windows")
    errors = sr.window_residuals(model, w.X)
    scores = lae.score_windows(errors, w.ends, spec)                                    # STEPs 1 + 4
    contributions = lae.feature_contributions(errors, spec)
    lae.scores_frame(w.ends, w.labels, scores, errors, features).to_csv(out / "test_scores.csv", index=False)

    labels = w.labels.astype(int)
    predictions = scores >= threshold
    metrics = lae.window_metrics(labels, scores, threshold)
    episodes = lae.evaluate_episodes(labels, predictions, w.ends)
    delays = [e["detection_delay_s"] for e in episodes if e["detected"]]
    catalogue = pd.read_csv(root / "data_exploration" / "wadi_attack_catalogue.csv")
    catalogue_rows = lae.match_catalogue(episodes, catalogue, pd.DatetimeIndex(test_df["timestamp"]), size)
    normal, attack = labels == 0, labels == 1
    report = {
        "experiment": exp.name, "model": "sensor_regressor", "threshold": threshold,
        "threshold_method": info["method"], "threshold_param": info["param"], "version": info.get("version"),
        "score_aggregation": lae.describe_score(spec), "freeze_verified": True, "window_metrics": metrics,
        "attack_windows": {"count": int(attack.sum()), "alerted": int(predictions[attack].sum()),
                           "recall": metrics["attack_window_recall"], "score_median": float(np.median(scores[attack]))},
        "test_normal_windows": {"count": int(normal.sum()), "alerted": int(predictions[normal].sum()),
                                "false_positive_rate": metrics["false_positive_rate"],
                                "score_median": float(np.median(scores[normal]))},
        "episodes": {"labelled_episodes": len(episodes), "detected": int(sum(e["detected"] for e in episodes)),
                     "detection_rate": float(np.mean([e["detected"] for e in episodes])) if episodes else None,
                     "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
                     "median_detection_delay_s": float(np.median(delays)) if delays else None},
        "catalogue": {"catalogue_attacks": int(len(catalogue)), "labelled_episodes": len(episodes),
                      "counts_match": int(len(catalogue)) == len(episodes), "per_attack": catalogue_rows},
        "error_attribution": {"basis": "per-feature contribution to the window score",
                              "false_alarms": top_features(contributions, predictions & normal, features),
                              "detections": top_features(contributions, predictions & attack, features)},
    }
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(episodes).to_csv(out / "episodes.csv", index=False)
    m, ep = metrics, report["episodes"]
    print(f"{exp.name}: threshold={threshold:.6f}")
    print(f"  windows: ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} precision={m['precision']:.3f} "
          f"recall={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['false_positive_rate']:.3f} alerts={m['alert_count']}")
    print(f"  episodes: {ep['detected']}/{ep['labelled_episodes']} detected")
    return report


if __name__ == "__main__":
    main()
