"""Evaluate a frozen LSTM autoencoder on the test split.

    python evaluate_lstm_autoencoder.py --experiment lstm_ae_unsupervised

Refuses to run unless threshold.json is paired (by SHA-256) with the current
checkpoint and feature list. Test labels are used only to compute metrics here;
nothing is written back to the model, threshold or feature list.

Outputs (artifacts/<experiment>/): test_scores.csv, evaluation.json, episodes.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import lstm_autoencoder as lae


def top_features(feature_errors: np.ndarray, mask: np.ndarray, feature_names: list[str], k: int = 10) -> list[dict]:
    """Mean per-feature error share over the selected windows (report only)."""
    if not mask.any():
        return []
    fe = feature_errors[mask]
    share = fe.sum(axis=0) / fe.sum()
    order = np.argsort(share)[::-1][:k]
    return [
        {"feature": feature_names[i], "error_share": float(share[i]), "mean_error": float(fe[:, i].mean())}
        for i in order
    ]


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Evaluate a frozen LSTM autoencoder on WaDi test windows")
    parser.add_argument("--experiment", choices=lae.EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=lae.ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None, help="evaluate the run trained with this seed")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    experiment = lae.get_experiment(args.experiment, root, args.seed)
    out = experiment.artifact_dir
    feature_names = lae.load_feature_names(experiment.feature_names_path)

    # ---- verify the freeze before touching test data
    threshold_path = out / "threshold.json"
    if not threshold_path.exists():
        raise FileNotFoundError(f"{threshold_path} not found; run train_lstm_autoencoder.py first")
    threshold_info = json.loads(threshold_path.read_text())
    checkpoint_path = out / "checkpoint.pt"
    lae.verify_freeze(threshold_info, checkpoint_path, feature_names)
    checkpoint = lae.load_checkpoint(checkpoint_path, feature_names, experiment.name)
    threshold = float(threshold_info["threshold"])
    size, stride = threshold_info["window_size"], threshold_info["window_stride"]
    device = lae.resolve_device(args.device)
    model = lae.model_from_checkpoint(checkpoint).to(device)

    # ---- post-freeze: test data and labels
    # STEP 0: the same clipping rule as in training (limits come from train statistics only)
    test_df = lae.load_split(experiment.processed_dir, "test", feature_names, experiment.clip_sigma)
    windows = lae.build_windows(test_df, feature_names, size, stride, "test")
    if windows.labels.all() or not windows.labels.any():
        raise ValueError("Test split must contain both normal and attack windows")
    errors = lae.reconstruction_errors(model, windows.X, device=device)
    score_spec = threshold_info.get("score", {"method": "mean_mse"})
    scores = lae.score_windows(errors["feature_errors"], windows.ends, score_spec)  # STEPs 1 + 4
    contributions = lae.feature_contributions(errors["feature_errors"], score_spec)
    lae.scores_frame(windows.ends, windows.labels, scores, errors["feature_errors"], feature_names).to_csv(
        out / "test_scores.csv", index=False
    )

    labels = windows.labels.astype(int)
    predictions = scores >= threshold
    metrics = lae.window_metrics(labels, scores, threshold)
    normal_mask = labels == 0
    attack_mask = labels == 1

    episodes = lae.evaluate_episodes(labels, predictions, windows.ends)
    delays = [e["detection_delay_s"] for e in episodes if e["detected"]]
    catalogue = pd.read_csv(root / "data_exploration" / "wadi_attack_catalogue.csv")  # post-freeze reporting only
    catalogue_rows = lae.match_catalogue(episodes, catalogue, pd.DatetimeIndex(test_df["timestamp"]), size)

    report = {
        "experiment": experiment.name,
        "attack_informed": experiment.attack_informed,
        "threshold": threshold,
        "threshold_method": threshold_info["method"],
        "threshold_param": threshold_info["param"],
        "version": threshold_info.get("version", "v1"),
        "score_aggregation": lae.describe_score(score_spec),
        "freeze_verified": True,
        "window_metrics": metrics,
        "attack_windows": {
            "count": int(attack_mask.sum()),
            "alerted": int(predictions[attack_mask].sum()),
            "recall": metrics["attack_window_recall"],
            "score_median": float(np.median(scores[attack_mask])),
        },
        "test_normal_windows": {
            "count": int(normal_mask.sum()),
            "alerted": int(predictions[normal_mask].sum()),
            "false_positive_rate": metrics["false_positive_rate"],
            "score_median": float(np.median(scores[normal_mask])),
        },
        "episodes": {
            "labelled_episodes": len(episodes),
            "detected": int(sum(e["detected"] for e in episodes)),
            "detection_rate": float(np.mean([e["detected"] for e in episodes])) if episodes else None,
            "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
            "median_detection_delay_s": float(np.median(delays)) if delays else None,
        },
        "catalogue": {
            "catalogue_attacks": int(len(catalogue)),
            "labelled_episodes": len(episodes),
            "counts_match": int(len(catalogue)) == len(episodes),
            "per_attack": catalogue_rows,
        },
        "error_attribution": {
            "basis": "per-feature contribution to the window score",
            "false_alarms": top_features(contributions, predictions & normal_mask, feature_names),
            "detections": top_features(contributions, predictions & attack_mask, feature_names),
        },
    }
    reference = threshold_info.get("reference_mean_mse")
    if reference:
        ref_scores = lae.aggregate_scores(errors["feature_errors"], {"method": "mean_mse"})
        ref_eps = lae.evaluate_episodes(labels, ref_scores >= reference["threshold"], windows.ends)
        report["reference_mean_mse"] = {
            "purpose": reference["purpose"],
            "threshold": reference["threshold"],
            "window_metrics": lae.window_metrics(labels, ref_scores, reference["threshold"]),
            "episodes_detected": int(sum(e["detected"] for e in ref_eps)),
            "detected_episodes": [e["episode"] for e in ref_eps if e["detected"]],
            "labelled_episodes": len(ref_eps),
        }
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(
        [{k: v for k, v in e.items()} for e in episodes]
    ).to_csv(out / "episodes.csv", index=False)

    m = metrics
    print(f"{experiment.name}: threshold={threshold:.6f}")
    print(
        f"  windows: ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} precision={m['precision']:.3f} "
        f"recall={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['false_positive_rate']:.3f} alerts={m['alert_count']}"
    )
    if reference:
        r = report["reference_mean_mse"]["window_metrics"]
        print(
            f"  reference mean-MSE on same checkpoint: ROC-AUC={r['roc_auc']:.3f} PR-AUC={r['pr_auc']:.3f} "
            f"recall={r['recall']:.3f} FPR={r['false_positive_rate']:.3f} "
            f"episodes={report['reference_mean_mse']['episodes_detected']}/{report['reference_mean_mse']['labelled_episodes']}"
        )
    ep = report["episodes"]
    print(
        f"  episodes: {ep['detected']}/{ep['labelled_episodes']} detected"
        + (f", median delay {ep['median_detection_delay_s']:.0f}s" if delays else "")
    )
    print("  catalogue:")
    for row in catalogue_rows:
        delay = f"{row['detection_delay_s']:.0f}s" if row["detection_delay_s"] is not None else "-"
        print(
            f"    {row['attack'] or '(unmatched)':>11}  episodes={row['matched_episodes']}  "
            f"detected={row['detected']}  delay={delay}  {row['note']}"
        )
    for name, rows in report["error_attribution"].items():
        if name != "basis" and rows:
            top = ", ".join(f"{r['feature']} {r['error_share']:.0%}" for r in rows[:3])
            print(f"  top error share in {name}: {top}")
    return report


if __name__ == "__main__":
    main()
