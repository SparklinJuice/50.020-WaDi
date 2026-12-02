"""Fit and evaluate the pre-declared WaDi stagewise Isolation Forest variant.

    python iforest_stagewise.py --experiment iforest_unsupervised
    python iforest_stagewise.py --experiment iforest_attack_informed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import baseline_iforest as baseline

GROUP_NAMES = ("S1", "S2", "S2AB", "S3", "PLANT")
COHORT_ATTACKS = {
    "DEV": tuple(f"A{i}" for i in range(1, 8)),
    "HELD-OUT": tuple(f"A{i}" for i in range(8, 15)),
    "ALL": tuple(f"A{i}" for i in range(1, 15)),
}
TRADEOFF_PERCENTILES = (90.0, 95.0, 97.0, 98.0, 99.0, 99.5, 99.9)
FALSE_ALARM_BUDGET_PERCENTILE = 95.0
GROUP_FOREST_CONFIG = dict(baseline.FOREST_CONFIG)
lae = baseline.lae
preprocess = baseline.preprocess


def feature_groups(feature_names: Sequence[str]) -> tuple[dict[str, list[str]], list[str]]:
    groups = {name: [] for name in GROUP_NAMES}
    for feature in feature_names:
        if feature.startswith("1_"):
            group = "S1"
        elif feature.startswith("2_"):
            group = "S2"
        elif feature.startswith(("2A_", "2B_")):
            group = "S2AB"
        elif feature.startswith("3_"):
            group = "S3"
        else:
            group = "PLANT"
        groups[group].append(feature)

    assigned = [feature for group in GROUP_NAMES for feature in groups[group]]
    if len(assigned) != len(feature_names) or set(assigned) != set(feature_names):
        raise ValueError("Stage groups do not cover the feature list exactly once")
    if any(not groups[group] for group in GROUP_NAMES):
        empty = [group for group in GROUP_NAMES if not groups[group]]
        raise ValueError(f"Cannot fit an empty stage group: {empty}")
    non_stage = list(groups["PLANT"])
    return groups, non_stage


def attack_cohort(attack: str) -> str:
    for cohort, attacks in COHORT_ATTACKS.items():
        if attack in attacks:
            return cohort
    raise ValueError(f"Unknown attack {attack!r}; expected A1 through A14")


def cohort_attacks() -> dict[str, tuple[str, ...]]:
    return {name: tuple(attacks) for name, attacks in COHORT_ATTACKS.items()}


def combine_normalized_scores(
    group_scores: Mapping[str, np.ndarray],
    normalizers: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    if tuple(group_scores) != GROUP_NAMES:
        raise ValueError(f"group_scores must be ordered as {GROUP_NAMES}")
    if set(normalizers) != set(GROUP_NAMES):
        raise ValueError(f"normalizers must contain exactly {GROUP_NAMES}")
    lengths = {len(np.asarray(group_scores[name])) for name in GROUP_NAMES}
    if len(lengths) != 1:
        raise ValueError("Group score arrays must have equal lengths")
    normalized = {}
    for name in GROUP_NAMES:
        scores = np.asarray(group_scores[name], dtype=np.float64)
        scale = float(normalizers[name])
        if not np.isfinite(scores).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid scores or normalization value for {name}")
        normalized[name] = scores / scale
    stacked = np.column_stack([normalized[name] for name in GROUP_NAMES])
    combined = stacked.max(axis=1)
    winners = stacked.argmax(axis=1)
    return combined, normalized, winners


def threshold_from_val_threshold(scores: np.ndarray) -> float:
    return lae.calibrate_threshold(
        np.asarray(scores, dtype=np.float64), method="percentile", param=99.0
    )


def _subset_for_group(
    df: pd.DataFrame, features: Sequence[str]
) -> pd.DataFrame:
    return df[["timestamp", "label", "segment_id", *features]]


def _windows_for_group(
    df: pd.DataFrame,
    features: Sequence[str],
    split: str,
) -> lae.Windows:
    return lae.build_windows(
        _subset_for_group(df, features),
        features,
        baseline.WINDOW_SIZE,
        baseline.WINDOW_STRIDE,
        split,
    )


def _check_aligned_windows(
    reference: lae.Windows | None, candidate: lae.Windows, group: str
) -> lae.Windows:
    if reference is None:
        return candidate
    if not reference.ends.equals(candidate.ends) or not np.array_equal(
        reference.labels, candidate.labels
    ):
        raise ValueError(f"{group}: group windows are not aligned")
    return reference


def _group_scores(
    models: Mapping[str, IsolationForest],
    windows_by_group: Mapping[str, lae.Windows],
) -> dict[str, np.ndarray]:
    return {
        group: baseline.score_windows(models[group], windows_by_group[group].X)
        for group in GROUP_NAMES
    }


def _scores_frame(
    df: pd.DataFrame,
    windows: lae.Windows,
    combined: np.ndarray,
    normalized: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    frame = baseline._scores_frame(
        df, windows.ends, windows.labels, combined
    )
    for group in GROUP_NAMES:
        frame[f"u_{group}"] = normalized[group]
    return frame


def _model_paths(output_dir: Path) -> dict[str, Path]:
    return {
        group: output_dir / f"forest_{group}.joblib"
        for group in GROUP_NAMES
    }


def fit_and_freeze(
    experiment: lae.Experiment,
    output_dir: Path,
    feature_names: Sequence[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> dict:
    """Fit the group forests and persist all validation-only freeze artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "config.json",
        "threshold.json",
        "val_scores.csv",
        "test_scores.csv",
        "evaluation.json",
    ):
        stale = output_dir / stale_name
        if stale.exists():
            stale.unlink()

    baseline.set_seeds(GROUP_FOREST_CONFIG["random_state"])
    groups, non_stage_features = feature_groups(feature_names)
    early_df, threshold_df, split_info = lae.split_validation(
        val_df,
        size=baseline.WINDOW_SIZE,
        early_stop_fraction=0.7,
    )
    model_paths = _model_paths(output_dir)
    models: dict[str, IsolationForest] = {}
    train_group_scores: dict[str, np.ndarray] = {}
    threshold_group_scores: dict[str, np.ndarray] = {}
    reference_train: lae.Windows | None = None
    reference_threshold: lae.Windows | None = None
    reference_early: lae.Windows | None = None
    for group in GROUP_NAMES:
        train_w = _windows_for_group(train_df, groups[group], "train")
        threshold_w = _windows_for_group(
            threshold_df, groups[group], "val_threshold"
        )
        reference_train = _check_aligned_windows(reference_train, train_w, group)
        reference_threshold = _check_aligned_windows(
            reference_threshold, threshold_w, group
        )
        if train_w.labels.any():
            raise ValueError("Train windows contain attack labels")
        if threshold_w.labels.any():
            raise ValueError("val_threshold windows contain attack labels")

        model = IsolationForest(**GROUP_FOREST_CONFIG)
        train_summary = preprocess.flatten_window_summary(train_w.X)
        model.fit(train_summary)
        train_group_scores[group] = -model.score_samples(train_summary)
        if not np.isfinite(train_group_scores[group]).all():
            raise ValueError(f"{group}: training scores are non-finite")
        val_group_scores = baseline.score_windows(model, threshold_w.X)
        threshold_group_scores[group] = val_group_scores
        joblib.dump(model, model_paths[group])
        models[group] = model
        del train_w, threshold_w, train_summary

    for group in GROUP_NAMES:
        early_w = _windows_for_group(
            early_df, groups[group], "val_early_stop"
        )
        reference_early = _check_aligned_windows(reference_early, early_w, group)
        if early_w.labels.any():
            raise ValueError("val_early_stop windows contain attack labels")
        del early_w
    if reference_train is None or reference_threshold is None or reference_early is None:
        raise RuntimeError("Stagewise window construction produced no windows")

    split_info["val_early_stop"]["windows"] = int(len(reference_early.X))
    split_info["val_threshold"]["windows"] = int(len(reference_threshold.X))
    group_normalizers = {
        group: threshold_from_val_threshold(threshold_group_scores[group])
        for group in GROUP_NAMES
    }
    val_combined, val_normalized, _ = combine_normalized_scores(
        threshold_group_scores, group_normalizers
    )
    train_combined, _, _ = combine_normalized_scores(
        train_group_scores, group_normalizers
    )
    threshold = threshold_from_val_threshold(val_combined)
    train_stats = lae.score_statistics(train_combined)
    val_stats = lae.score_statistics(val_combined)
    group_validation_stats = {
        group: lae.score_statistics(threshold_group_scores[group])
        for group in GROUP_NAMES
    }

    for group in GROUP_NAMES:
        print(f"  {group}: {len(groups[group])} features")
    print(f"  PLANT / non-stage tags: {non_stage_features}")

    for group in GROUP_NAMES:
        models[group] = joblib.load(model_paths[group])
    model_hashes = {
        group: lae.sha256_file(model_paths[group])
        for group in GROUP_NAMES
    }
    feature_hash = lae.feature_list_hash(feature_names)
    root = experiment.artifact_dir.parents[1]
    config = {
        "experiment": output_dir.name,
        "variant": "one IsolationForest per frozen plant-stage group",
        "base_experiment": experiment.name.replace("lstm_ae_", "iforest_"),
        "seed": GROUP_FOREST_CONFIG["random_state"],
        "window_size": baseline.WINDOW_SIZE,
        "window_stride": baseline.WINDOW_STRIDE,
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "feature_names_path": str(experiment.feature_names_path.relative_to(root)),
        "processed_dir": str(experiment.processed_dir.relative_to(root)),
        "group_features": groups,
        "group_feature_counts": {
            group: len(groups[group]) for group in GROUP_NAMES
        },
        "non_stage_features_in_plant": non_stage_features,
        "forest": dict(GROUP_FOREST_CONFIG),
        "group_normalization": "group score divided by its val_threshold 99th percentile",
        "combination": "maximum normalized group score",
        "threshold_method": "percentile",
        "threshold_param": 99.0,
        "validation_split": split_info,
        "train_windows": int(len(reference_train.X)),
        "model_files": {
            group: model_paths[group].name for group in GROUP_NAMES
        },
        "feature_list_sha256": feature_hash,
        "attack_informed": experiment.attack_informed,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    threshold_info = {
        "experiment": output_dir.name,
        "method": "percentile",
        "param": 99.0,
        "threshold": threshold,
        "calibration_split": "val_threshold",
        "combined_validation_scores": val_stats,
        "group_validation_scores": group_validation_stats,
        "group_normalizers_val_p99": group_normalizers,
        "validation_alert_rate": float(np.mean(val_combined >= threshold)),
        "val_threshold_window_counts": int(len(reference_threshold.X)),
        "val_threshold_time_range": {
            "start": str(reference_threshold.ends[0]),
            "end": str(reference_threshold.ends[-1]),
        },
        "window_size": baseline.WINDOW_SIZE,
        "window_stride": baseline.WINDOW_STRIDE,
        "feature_count": len(feature_names),
        "validation_split": split_info,
        "sanity_checks": {
            "train_score_statistics": train_stats,
            "val_threshold_score_statistics": val_stats,
            "val_threshold_false_positive_rate": float(
                np.mean(val_combined >= threshold)
            ),
        },
        "freeze": {
            "model_sha256": model_hashes,
            "feature_list_sha256": feature_hash,
        },
    }
    _scores_frame(
        threshold_df,
        reference_threshold,
        val_combined,
        val_normalized,
    ).to_csv(output_dir / "val_scores.csv", index=False)
    (output_dir / "threshold.json").write_text(
        json.dumps(threshold_info, indent=2), encoding="utf-8"
    )
    print(
        f"Frozen {output_dir.name}: {len(reference_train.X):,} train windows, "
        f"{len(reference_threshold.X):,} val_threshold windows"
    )
    print(
        f"  threshold={threshold:.6f}; val_threshold false-positive rate="
        f"{threshold_info['validation_alert_rate']:.3%}"
    )
    print(
        f"  combined score mean: train={train_stats['mean']:.6f}, "
        f"val={val_stats['mean']:.6f}"
    )
    return threshold_info


def _verify_freeze(
    threshold_info: dict,
    model_paths: Mapping[str, Path],
    feature_names: Sequence[str],
) -> None:
    freeze = threshold_info.get("freeze", {})
    if freeze.get("feature_list_sha256") != lae.feature_list_hash(feature_names):
        raise ValueError("Stagewise threshold does not match the frozen feature list")
    saved_hashes = freeze.get("model_sha256", {})
    for group in GROUP_NAMES:
        path = model_paths[group]
        if saved_hashes.get(group) != lae.sha256_file(path):
            raise ValueError(f"Stagewise threshold does not match {path.name}")


def _cohort_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    ends: pd.DatetimeIndex,
    threshold: float,
    catalogue_rows: Sequence[dict],
    cohort: str,
) -> dict:
    selected_attacks = COHORT_ATTACKS[cohort]
    all_episodes = lae.find_episodes(labels, ends)
    episode_by_number = {episode["episode"]: episode for episode in all_episodes}
    selected_mask = np.zeros(len(labels), dtype=bool)
    selected_rows = [
        row for row in catalogue_rows if row.get("attack") in selected_attacks
    ]
    for row in selected_rows:
        for episode_id in row.get("matched_episodes", []):
            episode = episode_by_number.get(episode_id)
            if episode is not None:
                selected_mask[
                    episode["first_index"]:episode["last_index"] + 1
                ] = True

    mask = np.ones(len(labels), dtype=bool) if cohort == "ALL" else (
        (labels == 0) | selected_mask
    )
    metrics = lae.window_metrics(labels[mask], scores[mask], threshold)
    detected_rows = [row for row in selected_rows if row.get("detected")]
    delays = [
        row["detection_delay_s"]
        for row in detected_rows
        if row.get("detection_delay_s") is not None
    ]
    return {
        "cohort": cohort,
        "attacks": list(selected_attacks),
        "window_metrics": metrics,
        "episodes_detected": int(len(detected_rows)),
        "labelled_episodes": int(len(selected_attacks)),
        "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
    }


def _baseline_threshold_tradeoff(
    root: Path,
    experiment_name: str,
    feature_names: Sequence[str],
) -> list[dict]:
    baseline_dir = root / "artifacts" / experiment_name
    baseline_threshold = json.loads(
        (baseline_dir / "threshold.json").read_text(encoding="utf-8")
    )
    baseline._verify_frozen_model(
        baseline_threshold, baseline_dir / "model.joblib", feature_names
    )
    val = pd.read_csv(baseline_dir / "val_scores.csv", parse_dates=["timestamp"])
    test = pd.read_csv(baseline_dir / "test_scores.csv", parse_dates=["timestamp"])
    val_scores = val["score"].to_numpy(dtype=np.float64)
    test_scores = test["score"].to_numpy(dtype=np.float64)
    labels = test["label"].to_numpy(dtype=np.int8)
    ends = pd.DatetimeIndex(test["timestamp"])
    rows = []
    for percentile in TRADEOFF_PERCENTILES:
        threshold = lae.calibrate_threshold(
            val_scores, method="percentile", param=percentile
        )
        metrics = lae.window_metrics(labels, test_scores, threshold)
        episodes = lae.evaluate_episodes(
            labels, test_scores >= threshold, ends
        )
        rows.append(
            {
                "percentile": percentile,
                "threshold": threshold,
                "validation_false_positive_rate": float(
                    np.mean(val_scores >= threshold)
                ),
                "window_metrics": metrics,
                "episodes_caught": int(sum(ep["detected"] for ep in episodes)),
                "episodes_total": int(len(episodes)),
            }
        )
    return rows


def _baseline_comparison(
    root: Path,
    experiment_name: str,
    feature_names: Sequence[str],
    stage_labels: np.ndarray,
    stage_scores: np.ndarray,
    stage_ends: pd.DatetimeIndex,
    stage_threshold: float,
    stage_catalogue_rows: Sequence[dict],
    catalogue: pd.DataFrame,
    test_timestamps: pd.DatetimeIndex,
) -> tuple[dict, list[dict], pd.DataFrame]:
    baseline_dir = root / "artifacts" / experiment_name
    baseline_threshold_info = json.loads(
        (baseline_dir / "threshold.json").read_text(encoding="utf-8")
    )
    baseline._verify_frozen_model(
        baseline_threshold_info, baseline_dir / "model.joblib", feature_names
    )
    baseline_scores_frame = pd.read_csv(
        baseline_dir / "test_scores.csv", parse_dates=["timestamp"]
    )
    if not pd.DatetimeIndex(baseline_scores_frame["timestamp"]).equals(stage_ends):
        raise ValueError("Baseline and stagewise test windows do not align")
    baseline_labels = baseline_scores_frame["label"].to_numpy(dtype=np.int8)
    if not np.array_equal(baseline_labels, stage_labels):
        raise ValueError("Baseline and stagewise test window labels differ")
    baseline_scores = baseline_scores_frame["score"].to_numpy(dtype=np.float64)
    baseline_episodes = lae.evaluate_episodes(
        baseline_labels,
        baseline_scores >= float(baseline_threshold_info["threshold"]),
        stage_ends,
    )
    baseline_catalogue_rows = lae.match_catalogue(
        baseline_episodes, catalogue, test_timestamps, baseline.WINDOW_SIZE
    )
    stage_comparison = {}
    for cohort in ("DEV", "HELD-OUT", "ALL"):
        stage_comparison[cohort] = {
            "baseline": _cohort_metrics(
                baseline_labels,
                baseline_scores,
                stage_ends,
                float(baseline_threshold_info["threshold"]),
                baseline_catalogue_rows,
                cohort,
            ),
            "stagewise": _cohort_metrics(
                stage_labels,
                stage_scores,
                stage_ends,
                stage_threshold,
                stage_catalogue_rows,
                cohort,
            ),
        }
    return stage_comparison, baseline_catalogue_rows, baseline_scores_frame


def evaluate_frozen(
    experiment: lae.Experiment,
    output_dir: Path,
    feature_names: Sequence[str],
    groups: Mapping[str, Sequence[str]],
    threshold_info: dict,
    test_df: pd.DataFrame,
    root: Path,
) -> dict:
    model_paths = _model_paths(output_dir)
    _verify_freeze(threshold_info, model_paths, feature_names)
    models = {
        group: joblib.load(model_paths[group])
        for group in GROUP_NAMES
    }
    reference_test: lae.Windows | None = None
    test_group_scores: dict[str, np.ndarray] = {}
    for group in GROUP_NAMES:
        windows = _windows_for_group(test_df, groups[group], "test")
        reference_test = _check_aligned_windows(reference_test, windows, group)
        test_group_scores[group] = baseline.score_windows(
            models[group], windows.X
        )
        del windows
    if reference_test is None:
        raise RuntimeError("Test window construction produced no windows")

    combined, normalized, winners = combine_normalized_scores(
        test_group_scores, threshold_info["group_normalizers_val_p99"]
    )
    labels = reference_test.labels.astype(int)
    if labels.all() or not labels.any():
        raise ValueError("Test split must contain both normal and attack windows")
    ends = reference_test.ends
    threshold = float(threshold_info["threshold"])
    predictions = combined >= threshold
    metrics = lae.window_metrics(labels, combined, threshold)
    episodes = lae.evaluate_episodes(labels, predictions, ends)
    catalogue = pd.read_csv(root / "wadi_attack_catalogue.csv")
    test_timestamps = pd.DatetimeIndex(test_df["timestamp"])
    catalogue_rows = lae.match_catalogue(
        episodes, catalogue, test_timestamps, baseline.WINDOW_SIZE
    )
    group_names_by_index = np.asarray(GROUP_NAMES, dtype=object)
    winning_groups = group_names_by_index[winners]
    group_alert_counts = {
        group: int(np.sum(predictions & (winning_groups == group)))
        for group in GROUP_NAMES
    }
    alert_rows = [
        {
            "timestamp": str(ends[index]),
            "group": str(winning_groups[index]),
            "score": float(combined[index]),
            "group_scores": {
                group: float(normalized[group][index])
                for group in GROUP_NAMES
            },
        }
        for index in np.flatnonzero(predictions)
    ]
    test_stats = lae.score_statistics(combined)
    _scores_frame(
        test_df, reference_test, combined, normalized
    ).to_csv(output_dir / "test_scores.csv", index=False)

    before_shift = ends < baseline.SHIFT_CUTOFF
    before_episodes = lae.evaluate_episodes(
        labels[before_shift], predictions[before_shift], ends[before_shift]
    )
    before_metrics = lae.window_metrics(
        labels[before_shift], combined[before_shift], threshold
    )
    before_catalogue_rows = lae.match_catalogue(
        before_episodes,
        catalogue,
        pd.DatetimeIndex(
            test_df.loc[test_df["timestamp"] < baseline.SHIFT_CUTOFF, "timestamp"]
        ),
        baseline.WINDOW_SIZE,
    )

    baseline_comparison, baseline_catalogue_rows, baseline_scores_frame = (
        _baseline_comparison(
            root,
            experiment.name.replace("lstm_ae_", "iforest_"),
            feature_names,
            labels,
            combined,
            ends,
            threshold,
            catalogue_rows,
            catalogue,
            test_timestamps,
        )
    )
    tradeoff = _baseline_threshold_tradeoff(
        root,
        experiment.name.replace("lstm_ae_", "iforest_"),
        feature_names,
    )
    normal_mask = labels == 0
    test_fpr_normal = float(np.mean(predictions[normal_mask]))
    fpr_warning = test_fpr_normal > 0.05
    report = {
        "experiment": output_dir.name,
        "base_experiment": experiment.name.replace("lstm_ae_", "iforest_"),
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
            "mean_detection_delay_s": (
                float(np.mean([
                    ep["detection_delay_s"] for ep in episodes if ep["detected"]
                ]))
                if any(ep["detected"] for ep in episodes)
                else None
            ),
            "per_episode": episodes,
        },
        "catalogue": {
            "catalogue_attacks": int(len(catalogue)),
            "labelled_episodes": len(episodes),
            "counts_match": int(len(catalogue)) == len(episodes),
            "per_attack": catalogue_rows,
        },
        "alert_group_counts": group_alert_counts,
        "alert_group_rule": "group with the largest u_g for each predicted alert",
        "alert_group_by_window": alert_rows,
        "sanity_checks": {
            "test_normal_false_positive_rate": test_fpr_normal,
            "test_normal_false_positive_rate_warning_threshold": 0.05,
            "warning": (
                "Stagewise test FPR on normal windows exceeds 5%."
                if fpr_warning else None
            ),
        },
        "before_shift_diagnostic": {
            "cut_point": str(baseline.SHIFT_CUTOFF),
            "cut_point_source": (
                "2017-10-10 15:49:40 comes from inspecting the attack file; "
                "diagnostic only."
            ),
            "windows": int(before_shift.sum()),
            "window_metrics": before_metrics,
            "episodes_detected": int(sum(ep["detected"] for ep in before_episodes)),
            "labelled_episodes": len(before_episodes),
            "per_attack": before_catalogue_rows,
        },
        "cohort_comparison": baseline_comparison,
        "cohort_definition": (
            "DEV and HELD-OUT window metrics each include all normal test windows "
            "plus only the catalogue-matched attack windows in that cohort."
        ),
        "baseline_threshold_tradeoff": tradeoff,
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
        f"  mean score: train={threshold_info['sanity_checks']['train_score_statistics']['mean']:.6f}, "
        f"val={threshold_info['sanity_checks']['val_threshold_score_statistics']['mean']:.6f}, "
        f"test={test_stats['mean']:.6f}"
    )
    print(
        f"  test normal-window FPR={test_fpr_normal:.3%}"
        + (" WARNING: exceeds 5%" if fpr_warning else "")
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
    print("  per-group alert counts:")
    for group in GROUP_NAMES:
        print(f"    {group}: {group_alert_counts[group]}")
    print("  baseline vs stagewise cohorts (all normal windows plus cohort attacks):")
    for cohort in ("DEV", "HELD-OUT", "ALL"):
        row = baseline_comparison[cohort]
        for model_name in ("baseline", "stagewise"):
            result = row[model_name]
            cohort_metrics = result["window_metrics"]
            print(
                f"    {cohort} {model_name}: ROC-AUC={cohort_metrics['roc_auc']:.3f} "
                f"PR-AUC={cohort_metrics['pr_auc']:.3f} "
                f"precision={cohort_metrics['precision']:.3f} "
                f"recall={cohort_metrics['recall']:.3f} "
                f"F1={cohort_metrics['f1']:.3f} "
                f"FPR={cohort_metrics['false_positive_rate']:.3f} "
                f"alerts={cohort_metrics['alert_count']} "
                f"episodes={result['episodes_detected']}/{result['labelled_episodes']}"
            )
    print("  baseline threshold trade-off (95th percentile is the predeclared 5% validation budget):")
    print("    pct  threshold  val_FPR  precision  recall  F1     test_FPR  alerts  episodes")
    for row in tradeoff:
        metric = row["window_metrics"]
        print(
            f"    {row['percentile']:>4.1f} {row['threshold']:>10.6f} "
            f"{row['validation_false_positive_rate']:>7.3%} "
            f"{metric['precision']:>10.3f} {metric['recall']:>7.3f} "
            f"{metric['f1']:>6.3f} {metric['false_positive_rate']:>9.3f} "
            f"{metric['alert_count']:>7} "
            f"{row['episodes_caught']}/{row['episodes_total']}"
        )
    print("  per-attack baseline / stagewise (caught and delay):")
    baseline_by_attack = {
        row["attack"]: row for row in baseline_catalogue_rows
        if row.get("attack") is not None
    }
    stage_by_attack = {
        row["attack"]: row for row in catalogue_rows
        if row.get("attack") is not None
    }
    for attack in COHORT_ATTACKS["ALL"]:
        before = baseline_by_attack[attack]
        after = stage_by_attack[attack]
        before_delay = (
            f"{before['detection_delay_s']:.0f}s"
            if before["detection_delay_s"] is not None else "missing"
        )
        after_delay = (
            f"{after['detection_delay_s']:.0f}s"
            if after["detection_delay_s"] is not None else "missing"
        )
        print(
            f"    {attack}: baseline={'caught' if before['detected'] else 'missed'}/{before_delay}; "
            f"stagewise={'caught' if after['detected'] else 'missed'}/{after_delay}"
        )
    dev_before = baseline_comparison["DEV"]["baseline"]["episodes_detected"]
    dev_after = baseline_comparison["DEV"]["stagewise"]["episodes_detected"]
    verdict = "improves" if dev_after > dev_before else (
        "ties" if dev_after == dev_before else "reduces"
    )
    print(
        f"  DEV-only judgement: stagewise {verdict} episode catches "
        f"({dev_before}/7 -> {dev_after}/7); HELD-OUT is reported separately."
    )
    return report


def run_experiment(experiment_name: str, root: Path) -> dict:
    experiment, baseline_dir = baseline.resolve_experiment(experiment_name, root)
    output_dir = root / "artifacts" / f"iforest_stagewise_{experiment_name}"
    feature_names = lae.load_feature_names(experiment.feature_names_path)
    groups, _ = feature_groups(feature_names)
    train_df = lae.load_split(experiment.processed_dir, "train", feature_names)
    val_df = lae.load_split(experiment.processed_dir, "val", feature_names)
    threshold_info = fit_and_freeze(
        experiment, output_dir, feature_names, train_df, val_df
    )
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    persisted_threshold = json.loads(
        (output_dir / "threshold.json").read_text(encoding="utf-8")
    )
    _verify_freeze(
        persisted_threshold, _model_paths(output_dir), feature_names
    )
    if config["feature_list_sha256"] != lae.feature_list_hash(feature_names):
        raise ValueError("Stagewise config does not match the frozen feature list")
    del train_df, val_df, threshold_info

    test_df = lae.load_split(experiment.processed_dir, "test", feature_names)
    report = evaluate_frozen(
        experiment,
        output_dir,
        feature_names,
        groups,
        persisted_threshold,
        test_df,
        root,
    )
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description="Fit stagewise Isolation Forests for WaDi"
    )
    parser.add_argument("--experiment", choices=baseline.EXPERIMENTS, required=True)
    parser.add_argument("--root", type=Path, default=lae.ROOT)
    args = parser.parse_args(argv)
    return run_experiment(args.experiment, args.root.resolve())


if __name__ == "__main__":
    main()
