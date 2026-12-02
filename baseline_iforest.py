"""Train, freeze, and evaluate Isolation Forest WaDi baselines.

    python baseline_iforest.py --experiment iforest_unsupervised
    python baseline_iforest.py --experiment iforest_attack_informed
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import preprocess
from models import lstm_autoencoder as lae

EXPERIMENTS = ("iforest_unsupervised", "iforest_attack_informed")
FOREST_CONFIG = {
    "n_estimators": 300,
    "random_state": 42,
    "n_jobs": -1,
    "max_samples": "auto",
    "contamination": "auto",
}
WINDOW_SIZE = 20
WINDOW_STRIDE = 1
THRESHOLD_METHOD = "percentile"
THRESHOLD_PARAM = 99.0
SHIFT_CUTOFF = pd.Timestamp("2017-10-10 15:49:40")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def resolve_experiment(name: str, root: Path) -> tuple[lae.Experiment, Path]:
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; expected one of {EXPERIMENTS}")
    lstm_name = (
        "lstm_ae_unsupervised"
        if name == "iforest_unsupervised"
        else "lstm_ae_attack_informed"
    )
    experiment = lae.get_experiment(lstm_name, root)
    return experiment, root / "artifacts" / name


def score_windows(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    summary = preprocess.flatten_window_summary(X)
    scores = -model.score_samples(summary)
    if not np.isfinite(scores).all():
        raise ValueError("Isolation Forest produced non-finite anomaly scores")
    return scores


def _segment_ids_for_ends(df: pd.DataFrame, ends: pd.DatetimeIndex) -> np.ndarray:
    timestamps = pd.DatetimeIndex(df["timestamp"])
    if not timestamps.is_unique:
        raise ValueError("Split contains duplicate timestamps")
    return pd.Series(df["segment_id"].to_numpy(), index=timestamps).loc[ends].to_numpy()


def _scores_frame(
    df: pd.DataFrame,
    ends: pd.DatetimeIndex,
    labels: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp": ends,
            "label": np.asarray(labels, dtype=np.int8),
            "score": np.asarray(scores, dtype=np.float64),
            "segment_id": _segment_ids_for_ends(df, ends),
        }
    )
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("Score export is not timestamp-ordered")
    if not np.isfinite(frame[["label", "score", "segment_id"]].to_numpy(dtype=np.float64)).all():
        raise ValueError("Score export contains NaN or infinity")
    return frame


def fit_and_freeze(
    experiment: lae.Experiment,
    output_dir: Path,
    feature_names: Sequence[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> dict:
    """Fit on train and persist the model and validation-only threshold.

    This function intentionally takes no test frame and cannot access test labels.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("threshold.json", "val_scores.csv", "test_scores.csv", "evaluation.json"):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    set_seeds(FOREST_CONFIG["random_state"])
    early_df, threshold_df, split_info = lae.split_validation(
        val_df, size=WINDOW_SIZE, early_stop_fraction=0.7
    )
    train_w = lae.build_windows(
        train_df, feature_names, WINDOW_SIZE, WINDOW_STRIDE, "train"
    )
    early_w = lae.build_windows(
        early_df, feature_names, WINDOW_SIZE, WINDOW_STRIDE, "val_early_stop"
    )
    threshold_w = lae.build_windows(
        threshold_df, feature_names, WINDOW_SIZE, WINDOW_STRIDE, "val_threshold"
    )
    full_val_w = lae.build_windows(
        val_df, feature_names, WINDOW_SIZE, WINDOW_STRIDE, "val"
    )
    for split_name, windows in (
        ("train", train_w),
        ("val_early_stop", early_w),
        ("val_threshold", threshold_w),
    ):
        if windows.labels.any():
            raise ValueError(f"{split_name} contains attack-labelled windows")

    split_info["val_early_stop"]["windows"] = int(len(early_w.X))
    split_info["val_threshold"]["windows"] = int(len(threshold_w.X))
    train_summary = preprocess.flatten_window_summary(train_w.X)
    model = IsolationForest(**FOREST_CONFIG)
    model.fit(train_summary)

    train_scores = -model.score_samples(train_summary)
    threshold_scores = score_windows(model, threshold_w.X)
    full_val_scores = score_windows(model, full_val_w.X)
    if not np.isfinite(train_scores).all():
        raise ValueError("Isolation Forest produced non-finite training scores")
    threshold = lae.calibrate_threshold(
        threshold_scores, method=THRESHOLD_METHOD, param=THRESHOLD_PARAM
    )
    val_stats = lae.score_statistics(threshold_scores)
    train_stats = lae.score_statistics(train_scores)
    reference_thresholds = {
        str(percentile): lae.calibrate_threshold(
            threshold_scores, method="percentile", param=percentile
        )
        for percentile in (99.5, 99.9)
    }

    model_path = output_dir / "model.joblib"
    joblib.dump(model, model_path)
    root = experiment.artifact_dir.parents[1]
    feature_hash = lae.feature_list_hash(feature_names)
    config = {
        "experiment": output_dir.name,
        "model": "IsolationForest",
        "seed": FOREST_CONFIG["random_state"],
        "window_size": WINDOW_SIZE,
        "window_stride": WINDOW_STRIDE,
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "feature_names_path": str(experiment.feature_names_path.relative_to(root)),
        "processed_dir": str(experiment.processed_dir.relative_to(root)),
        "score": "-score_samples; higher is more anomalous",
        "flattened_features": ["mean", "std", "min", "max", "last_step"],
        "forest": dict(FOREST_CONFIG),
        "threshold_method": THRESHOLD_METHOD,
        "threshold_param": THRESHOLD_PARAM,
        "validation_split": split_info,
        "train_windows": int(len(train_w.X)),
        "feature_list_sha256": feature_hash,
        "attack_informed": experiment.attack_informed,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    threshold_info = {
        "experiment": output_dir.name,
        "method": THRESHOLD_METHOD,
        "param": THRESHOLD_PARAM,
        "threshold": threshold,
        "reference_percentiles": reference_thresholds,
        "calibration_split": "val_threshold",
        "validation_scores": val_stats,
        "validation_alert_rate": float(np.mean(threshold_scores >= threshold)),
        "val_threshold_window_counts": int(len(threshold_w.X)),
        "val_threshold_time_range": {
            "start": str(threshold_w.ends[0]),
            "end": str(threshold_w.ends[-1]),
        },
        "window_size": WINDOW_SIZE,
        "window_stride": WINDOW_STRIDE,
        "feature_count": len(feature_names),
        "validation_split": split_info,
        "freeze": {
            "model_sha256": lae.sha256_file(model_path),
            "feature_list_sha256": feature_hash,
        },
    }
    _scores_frame(
        threshold_df, threshold_w.ends, threshold_w.labels, threshold_scores
    ).to_csv(output_dir / "val_scores.csv", index=False)
    (output_dir / "threshold.json").write_text(
        json.dumps(threshold_info, indent=2), encoding="utf-8"
    )

    validation_stats = lae.score_statistics(full_val_scores)
    val_false_positive_rate = float(np.mean(threshold_scores >= threshold))
    print(
        f"Frozen {output_dir.name}: {len(train_w.X):,} train windows, "
        f"{len(threshold_w.X):,} val_threshold windows, {len(feature_names)} features"
    )
    print(
        f"  threshold={threshold:.6f} (percentile 99; "
        f"99.5={reference_thresholds['99.5']:.6f}, "
        f"99.9={reference_thresholds['99.9']:.6f})"
    )
    print(
        f"  score mean/median: train={train_stats['mean']:.6f}/{train_stats['median']:.6f}, "
        f"val={validation_stats['mean']:.6f}/{validation_stats['median']:.6f}"
    )
    print(f"  val_threshold false-positive rate={val_false_positive_rate:.3%}")
    warnings = []
    if (
        validation_stats["mean"] > 3 * train_stats["mean"]
        or validation_stats["median"] > 3 * train_stats["median"]
    ):
        warnings.append("Validation scores are more than 3x the corresponding train statistic.")
        print(f"  WARNING: {warnings[-1]}")
    threshold_info["sanity_checks"] = {
        "train_score_statistics": train_stats,
        "validation_score_statistics": validation_stats,
        "val_threshold_false_positive_rate": val_false_positive_rate,
        "validation_shift_warning_ratio": 3.0,
        "warnings": warnings,
    }
    (output_dir / "threshold.json").write_text(
        json.dumps(threshold_info, indent=2), encoding="utf-8"
    )
    return threshold_info


def _verify_frozen_model(
    threshold_info: dict, model_path: Path, feature_names: Sequence[str]
) -> None:
    freeze = threshold_info.get("freeze", {})
    if freeze.get("model_sha256") != lae.sha256_file(model_path):
        raise ValueError("threshold.json does not match the frozen model.joblib")
    if freeze.get("feature_list_sha256") != lae.feature_list_hash(feature_names):
        raise ValueError("threshold.json does not match the frozen feature list")


def evaluate_frozen(
    experiment: lae.Experiment,
    output_dir: Path,
    feature_names: Sequence[str],
    threshold_info: dict,
    test_df: pd.DataFrame,
    root: Path,
) -> dict:
    """Evaluate an already-frozen forest; this is the first test-data consumer."""
    model_path = output_dir / "model.joblib"
    _verify_frozen_model(threshold_info, model_path, feature_names)
    model = joblib.load(model_path)
    windows = lae.build_windows(
        test_df, feature_names, threshold_info["window_size"],
        threshold_info["window_stride"], "test"
    )
    if windows.labels.all() or not windows.labels.any():
        raise ValueError("Test split must contain both normal and attack windows")
    scores = score_windows(model, windows.X)
    threshold = float(threshold_info["threshold"])
    predictions = scores >= threshold
    labels = windows.labels.astype(int)
    metrics = lae.window_metrics(labels, scores, threshold)
    episodes = lae.evaluate_episodes(labels, predictions, windows.ends)
    catalogue = pd.read_csv(root / "wadi_attack_catalogue.csv")
    catalogue_rows = lae.match_catalogue(
        episodes, catalogue, pd.DatetimeIndex(test_df["timestamp"]), WINDOW_SIZE
    )
    test_stats = lae.score_statistics(scores)
    _scores_frame(test_df, windows.ends, labels, scores).to_csv(
        output_dir / "test_scores.csv", index=False
    )

    before_shift = windows.ends < SHIFT_CUTOFF
    before_episodes = lae.evaluate_episodes(
        labels[before_shift], predictions[before_shift], windows.ends[before_shift]
    )
    before_metrics = lae.window_metrics(
        labels[before_shift], scores[before_shift], threshold
    )
    report = {
        "experiment": output_dir.name,
        "attack_informed": experiment.attack_informed,
        "threshold": threshold,
        "threshold_method": threshold_info["method"],
        "threshold_param": threshold_info["param"],
        "freeze_verified": True,
        "window_metrics": metrics,
        "score_statistics": test_stats,
        "episodes": {
            "labelled_episodes": len(episodes),
            "detected": int(sum(ep["detected"] for ep in episodes)),
            "detection_rate": float(np.mean([ep["detected"] for ep in episodes])),
            "mean_detection_delay_s": (
                float(np.mean([ep["detection_delay_s"] for ep in episodes if ep["detected"]]))
                if any(ep["detected"] for ep in episodes) else None
            ),
            "per_episode": episodes,
        },
        "catalogue": {
            "catalogue_attacks": int(len(catalogue)),
            "labelled_episodes": len(episodes),
            "counts_match": int(len(catalogue)) == len(episodes),
            "per_attack": catalogue_rows,
        },
        "before_shift_diagnostic": {
            "cut_point": str(SHIFT_CUTOFF),
            "cut_point_source": (
                "2017-10-10 15:49:40 comes from inspecting the attack file; "
                "this is diagnostic only and does not change model or threshold."
            ),
            "windows": int(before_shift.sum()),
            "window_metrics": before_metrics,
            "episodes_detected": int(sum(ep["detected"] for ep in before_episodes)),
            "labelled_episodes": len(before_episodes),
            "per_attack": lae.match_catalogue(
                before_episodes,
                catalogue,
                pd.DatetimeIndex(test_df.loc[test_df["timestamp"] < SHIFT_CUTOFF, "timestamp"]),
                WINDOW_SIZE,
            ),
        },
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    print(f"\n{output_dir.name} evaluation")
    print(
        "  windows={windows} ROC-AUC={roc_auc:.3f} PR-AUC={pr_auc:.3f} "
        "precision={precision:.3f} recall={recall:.3f} F1={f1:.3f} "
        "FPR={false_positive_rate:.3f} alerts={alert_count}".format(**metrics)
    )
    print(
        f"  test score mean/median={test_stats['mean']:.6f}/{test_stats['median']:.6f}; "
        f"episodes={report['episodes']['detected']}/{report['episodes']['labelled_episodes']}"
    )
    print(
        "  before shift: windows={windows} ROC-AUC={roc_auc} PR-AUC={pr_auc} "
        "precision={precision:.3f} recall={recall:.3f} F1={f1:.3f} "
        "FPR={false_positive_rate:.3f} alerts={alert_count} episodes={episodes_detected}/{labelled_episodes}".format(
            **before_metrics,
            episodes_detected=report["before_shift_diagnostic"]["episodes_detected"],
            labelled_episodes=report["before_shift_diagnostic"]["labelled_episodes"],
        )
    )
    print("  per-attack catalogue results (caught / delay):")
    for row in catalogue_rows:
        delay = f"{row['detection_delay_s']:.0f}s" if row["detection_delay_s"] is not None else "missing"
        print(
            f"    {row['attack'] or '(unmatched)'}: "
            f"{'caught' if row['detected'] else 'missed'} / {delay}"
        )
    return report


def run_experiment(name: str, root: Path) -> dict:
    experiment, output_dir = resolve_experiment(name, root)
    feature_names = lae.load_feature_names(experiment.feature_names_path)
    train_df = lae.load_split(experiment.processed_dir, "train", feature_names)
    val_df = lae.load_split(experiment.processed_dir, "val", feature_names)

    # Complete the freeze before loading the test split, including its labels.
    threshold_info = fit_and_freeze(
        experiment, output_dir, feature_names, train_df, val_df
    )
    threshold_path = output_dir / "threshold.json"
    model_path = output_dir / "model.joblib"
    persisted_threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    _verify_frozen_model(persisted_threshold, model_path, feature_names)
    del train_df, val_df, threshold_info

    test_df = lae.load_split(experiment.processed_dir, "test", feature_names)
    report = evaluate_frozen(
        experiment, output_dir, feature_names, persisted_threshold, test_df, root
    )
    print("\nResults table")
    print(
        f"{name:28} {report['window_metrics']['roc_auc']!s:>8} "
        f"{report['window_metrics']['pr_auc']!s:>8} "
        f"{report['window_metrics']['f1']:.3f} "
        f"{report['window_metrics']['false_positive_rate']:.3f} "
        f"{report['window_metrics']['alert_count']:>7} "
        f"{report['episodes']['detected']}/{report['episodes']['labelled_episodes']}"
    )
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Isolation Forest baseline for WaDi")
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--root", type=Path, default=lae.ROOT)
    args = parser.parse_args(argv)
    return run_experiment(args.experiment, args.root.resolve())


if __name__ == "__main__":
    main()
