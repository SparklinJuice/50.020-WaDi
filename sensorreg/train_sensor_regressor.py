"""Train the per-sensor Ridge detector on normal WaDi rows and freeze its threshold (no test data).

    python train_sensor_regressor.py --experiment sensorreg_unsupervised_v1

Outputs (artifacts/<experiment>/): config.json, model.joblib, threshold.json, val_scores.csv
-- the same files, with the same meaning, as lstmae/lstmfc (model.joblib replaces checkpoint.pt).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from models import sensor_regressor as sr
from shared import ROOT, lae

FREEZE_DEPENDENT_FILES = ("threshold.json", "val_scores.csv", "test_scores.csv", "evaluation.json", "episodes.csv")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train a per-sensor Ridge detector on normal WaDi rows")
    parser.add_argument("--experiment", choices=sr.EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    exp = sr.get_experiment(args.experiment, root)
    out = exp.artifact_dir
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.joblib"
    for name in FREEZE_DEPENDENT_FILES:
        (out / name).unlink(missing_ok=True)

    clip_sigma = exp.clip_sigma
    size = sr.WINDOW_SIZE

    # ---- data: train + validation only (never test)
    features = lae.load_feature_names(exp.feature_names_path)
    train_df = lae.load_split(exp.processed_dir, "train", features, clip_sigma)       # STEP 0
    val_df = lae.load_split(exp.processed_dir, "val", features, clip_sigma)
    if (train_df["label"] != 0).any():
        raise ValueError("Train split contains attack-labelled rows")
    early_df, thresh_df, split_info = lae.split_validation(
        val_df, size=size, early_stop_fraction=exp.val_early_stop_fraction)
    train_w = lae.build_windows(train_df, features, size, 1, "train")
    early_w = lae.build_windows(early_df, features, size, 1, "val_early_stop")
    thresh_w = lae.build_windows(thresh_df, features, size, 1, "val_threshold")
    split_info["val_early_stop"]["windows"] = len(early_w.X)
    split_info["val_threshold"]["windows"] = len(thresh_w.X)

    # ---- fit one Ridge per sensor on train rows; pick alpha per sensor on val_early_stop rows
    train_rows = train_df[features].to_numpy(dtype=np.float64)
    early_rows = early_df[features].to_numpy(dtype=np.float64)
    print(f"Training {exp.name}: {len(train_rows):,} train rows, {len(early_rows):,} val_early_stop rows, "
          f"{len(features)} features; one Ridge per sensor, alpha grid {sr.ALPHA_GRID}")
    t0 = time.perf_counter()
    model = sr.PerSensorRidge(len(features), sr.ALPHA_GRID).fit(train_rows, early_rows)
    fit_seconds = time.perf_counter() - t0
    print(f"Fitted {len(features)} Ridge regressors in {fit_seconds:.1f}s")
    model.save(model_path)
    del train_df, val_df, train_rows, early_rows

    # ---- freeze the per-sensor score normalisers on val_early_stop (STEP 1)
    early_err = sr.window_residuals(model, early_w.X)
    spec = lae.fit_score_spec(exp.score_settings(), early_err)

    # ---- calibrate the threshold on val_threshold only (STEP 3), then freeze
    thresh_err = sr.window_residuals(model, thresh_w.X)
    scores = lae.score_windows(thresh_err, thresh_w.ends, spec)                        # STEPs 1 + 4
    if exp.threshold_blocks > 1:
        threshold, block_thresholds = lae.calibrate_threshold_blocks(
            scores, exp.threshold_blocks, "percentile", sr.THRESHOLD_PARAM, exp.threshold_block_agg)
    else:
        threshold, block_thresholds = lae.calibrate_threshold(scores, "percentile", sr.THRESHOLD_PARAM), None

    cfg = {
        "framework": "scikit-learn", "model": "sensor_regressor", "experiment": exp.name,
        "version": exp.version, "window_size": size, "window_stride": 1, "clip_sigma": clip_sigma,
        "alpha_grid": list(sr.ALPHA_GRID), "alpha_default": 1.0,
        "per_sensor_alpha": {features[i]: float(model.alphas_[i]) for i in range(len(features))},
        "threshold_method": "percentile", "threshold_param": sr.THRESHOLD_PARAM,
        "threshold_blocks": exp.threshold_blocks, "threshold_block_agg": exp.threshold_block_agg,
        "val_early_stop_fraction": exp.val_early_stop_fraction,
        "score": spec, "feature_count": len(features), "feature_names": features,
        "feature_names_path": str(exp.feature_names_path.relative_to(root)),
        "processed_dir": str(exp.processed_dir.relative_to(root)),
        "train_windows": int(len(train_w.X)), "train_rows": int(len(train_w.X) + size - 1),
        "validation_split": split_info, "fit_seconds": fit_seconds,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    info = {"experiment": exp.name, "method": "percentile", "param": sr.THRESHOLD_PARAM,
            "threshold": threshold, "calibration_split": "val_threshold",
            "validation_scores": lae.score_statistics(scores),
            "validation_alert_rate": float(np.mean(scores >= threshold)),
            "window_size": size, "window_stride": 1, "feature_count": len(features),
            "version": exp.version, "score_aggregation": lae.describe_score(spec), "score": spec,
            "reference_mean_mse": None, "validation_split": split_info,
            "threshold_blocks": ({"n_blocks": exp.threshold_blocks, "aggregate": exp.threshold_block_agg,
                                  "block_thresholds": block_thresholds} if block_thresholds else None),
            "freeze": {"model_sha256": lae.sha256_file(model_path),
                       "feature_list_sha256": lae.feature_list_hash(features)}}
    (out / "threshold.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    lae.scores_frame(thresh_w.ends, thresh_w.labels, scores, thresh_err, features).to_csv(
        out / "val_scores.csv", index=False)
    print(f"Threshold (percentile {sr.THRESHOLD_PARAM}, {exp.threshold_blocks} blocks) = {threshold:.6f}; "
          f"frozen in {out / 'threshold.json'}")
    return info


if __name__ == "__main__":
    main()
