"""Scoring-side ablation on a FROZEN checkpoint (no retraining).

    python ablation.py --experiment lstm_ae_unsupervised_v3

The model weights are fixed; only the way errors become alerts changes, one switch at a time:
  - STEP 1  top-k sensor score        vs. mean over all sensors
  - STEP 3  4-block threshold         vs. one-slice threshold
  - STEP 4  smoothing + persistence   vs. none / smoothing only
  - extras  other k for top-k, and the subsystem (per-stage) score
The training-side steps (0 clip, 2 binary heads, 5 regularisation) are ablated by retraining:
`lstm_ae_unsupervised_v3_no_clip`, `..._no_binary`, `..._no_reg` (see models/lstm_autoencoder.py: ABLATIONS).

Calibration uses validation data only; test labels are used only to score each variant.
Outputs: artifacts/<experiment>/ablation_scoring.csv and ablation_scoring.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import lstm_autoencoder as lae


def variants(settings: dict, n_features: int, groups: list, stage_names: list) -> list[tuple[str, dict, int]]:
    """(label, score settings, number of threshold blocks). Blocks = 4 unless the variant says otherwise."""
    def with_(**kw) -> dict:
        out = {**settings, **kw}
        return {k: v for k, v in out.items() if v is not None}
    no_temporal = {k: v for k, v in settings.items() if k not in ("smooth_windows", "persist_windows")}
    smooth_only = {k: v for k, v in settings.items() if k != "persist_windows"}
    stage = dict(method="stage_topk_max", groups=groups, stage_names=stage_names)
    return [
        ("v3: all steps (top-5, 4 blocks, smooth 6 + persist 3)", dict(settings), 4),
        ("- STEP 1: mean over ALL sensors instead of top-5", with_(topk=n_features), 4),
        ("- STEP 3: one-slice threshold instead of 4 blocks", dict(settings), 1),
        ("- STEP 4: no smoothing, no persistence", no_temporal, 4),
        ("- STEP 4 (persistence only): smoothing kept", smooth_only, 4),
        ("sensitivity: top-1 sensor", with_(topk=1), 4),
        ("sensitivity: top-3 sensors", with_(topk=3), 4),
        ("sensitivity: top-10 sensors", with_(topk=10), 4),
        ("+ SUBSYSTEM score: worst plant stage, top-3 per stage", with_(**stage, stage_topk=3), 4),
        ("+ SUBSYSTEM score: worst plant stage, top-1 per stage", with_(**stage, stage_topk=1), 4),
        ("+ SUBSYSTEM score, no persistence", {k: v for k, v in with_(**stage, stage_topk=3).items()
                                              if k != "persist_windows"}, 4),
    ]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Scoring ablation on a frozen LSTM autoencoder")
    parser.add_argument("--experiment", choices=lae.EXPERIMENT_NAMES, default="lstm_ae_unsupervised_v3")
    parser.add_argument("--root", type=Path, default=lae.ROOT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    exp = lae.get_experiment(args.experiment, root)
    out = exp.artifact_dir
    features = lae.load_feature_names(exp.feature_names_path)
    info = json.loads((out / "threshold.json").read_text())
    lae.verify_freeze(info, out / "checkpoint.pt", features)
    device = lae.resolve_device(args.device)
    model = lae.model_from_checkpoint(lae.load_checkpoint(out / "checkpoint.pt", features, exp.name)).to(device)
    size = int(info["window_size"])

    # ---- validation: same split as training (early-stop part sets scales, threshold part calibrates)
    val = lae.load_split(exp.processed_dir, "val", features, exp.clip_sigma)
    early_df, thresh_df, _ = lae.split_validation(val, size=size, early_stop_fraction=exp.val_early_stop_fraction)
    early_w = lae.build_windows(early_df, features, size, 1, "val_early_stop")
    thresh_w = lae.build_windows(thresh_df, features, size, 1, "val_threshold")
    early_err = lae.reconstruction_errors(model, early_w.X, device=device)["feature_errors"]
    thresh_err = lae.reconstruction_errors(model, thresh_w.X, device=device)["feature_errors"]
    # ---- test (labels used only for the metrics below)
    test = lae.load_split(exp.processed_dir, "test", features, exp.clip_sigma)
    test_w = lae.build_windows(test, features, size, 1, "test")
    test_err = lae.reconstruction_errors(model, test_w.X, device=device)["feature_errors"]
    labels = test_w.labels.astype(int)

    stage_names, groups = lae.stage_groups(features)
    rows = []
    for label, settings, n_blocks in variants(exp.score_settings(), len(features), groups, stage_names):
        spec = lae.fit_score_spec(settings, early_err)
        val_scores = lae.score_windows(thresh_err, thresh_w.ends, spec)
        if n_blocks > 1:
            threshold, _ = lae.calibrate_threshold_blocks(val_scores, n_blocks, "percentile", 99.0, "max")
        else:
            threshold = lae.calibrate_threshold(val_scores, "percentile", 99.0)
        scores = lae.score_windows(test_err, test_w.ends, spec)
        m = lae.window_metrics(labels, scores, threshold)
        eps = lae.evaluate_episodes(labels, scores >= threshold, test_w.ends)
        rows.append({
            "variant": label, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "precision": m["precision"],
            "recall": m["recall"], "f1": m["f1"], "false_alarm_rate": m["false_positive_rate"],
            "alerts": m["alert_count"], "attacks_detected": f"{sum(e['detected'] for e in eps)}/{len(eps)}",
            "threshold": threshold,
        })
        print(f"{label[:62]:62s} AUC {m['roc_auc']:.3f} PR {m['pr_auc']:.3f} P {m['precision']:.3f} "
              f"R {m['recall']:.3f} FPR {m['false_positive_rate']:.3f} det {rows[-1]['attacks_detected']}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "ablation_scoring.csv", index=False)
    (out / "ablation_scoring.md").write_text(table.round(3).to_markdown(index=False)
                                             if hasattr(table, "to_markdown") else table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
