"""Build and evaluate the 3-member WaDi ensemble (no retraining).

    python build_ensemble.py --experiment ensemble_or_vote
    python build_ensemble.py --experiment ensemble_weighted_avg

Reads the three members' frozen val/test score CSVs, inner-joins them on timestamp so every member
is scored on identical windows, then applies one of two combination strategies:

  ensemble_or_vote      : flag a window if ANY member flags it at its own frozen threshold. No single
                          continuous score exists, so roc_auc / pr_auc are null (with a note) rather
                          than fabricated.
  ensemble_weighted_avg : standardise each member's score (z-score stats fit on the NORMAL validation
                          rows only), combine with weights (equal default + a light val-F1-only grid)
                          into one continuous score, then freeze a single ensemble threshold on the
                          normal validation combined score (95th percentile, 4-block block-max, the
                          project operating point; 99th recorded for reference).

Every threshold is frozen on validation only; test labels are used only to score metrics. Output
(artifacts/<experiment>/): evaluation.json, episodes.csv -- same schema as the member models.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from models import ensemble as ens
from shared import ROOT, lae

EXPERIMENT_NAMES = ("ensemble_or_vote", "ensemble_weighted_avg")
FREEZE_METHOD = "percentile"
FREEZE_PARAM = 95.0            # project operating point (matches sensorreg@95); 99th recorded too.
REFERENCE_PARAM = 99.0
FREEZE_BLOCKS = 4
FREEZE_AGGREGATE = "max"


def load_aligned(root: Path, split: str) -> tuple[pd.DataFrame, dict[str, ens.Member], dict]:
    mem = ens.members(root)
    frames = {key: ens.load_member_scores(member, split) for key, member in mem.items()}
    aligned, info = ens.align_by_timestamp(frames)
    return aligned, mem, info


def _episode_block(labels: np.ndarray, predictions: np.ndarray, ends: pd.DatetimeIndex) -> tuple[dict, list[dict]]:
    episodes = lae.evaluate_episodes(labels, predictions, ends)
    delays = [e["detection_delay_s"] for e in episodes if e["detected"]]
    block = {
        "labelled_episodes": len(episodes),
        "detected": int(sum(e["detected"] for e in episodes)),
        "detection_rate": float(np.mean([e["detected"] for e in episodes])) if episodes else None,
        "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
        "median_detection_delay_s": float(np.median(delays)) if delays else None,
    }
    return block, episodes


def _manual_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """window_metrics without roc_auc/pr_auc (OR-vote has no continuous score)."""
    labels = np.asarray(labels).astype(int)
    predictions = np.asarray(predictions).astype(bool)
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    fn = int(np.sum(~predictions & (labels == 1)))
    tn = int(np.sum(~predictions & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "windows": int(len(labels)),
        "attack_windows": int(labels.sum()),
        "normal_windows": int((labels == 0).sum()),
        "roc_auc": None,
        "pr_auc": None,
        "precision": precision,
        "recall": recall,
        "attack_window_recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "alert_count": int(predictions.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "point_adjust": False,
    }


def build_or_vote(root: Path, exp_name: str) -> dict:
    val, mem, val_info = load_aligned(root, "val")   # aligned val only used to report aligned count
    test, _, test_info = load_aligned(root, "test")
    thresholds = {key: member.frozen_threshold() for key, member in mem.items()}

    labels = test["label"].to_numpy().astype(int)
    ends = pd.DatetimeIndex(test["timestamp"])
    predictions = ens.or_vote(test, thresholds)
    metrics = _manual_metrics(labels, predictions)
    episodes_block, episodes = _episode_block(labels, predictions, ends)

    normal, attack = labels == 0, labels == 1
    report = {
        "experiment": exp_name,
        "model": "ensemble_or_vote",
        "members": list(mem.keys()),
        "member_thresholds": thresholds,
        "threshold": None,
        "threshold_method": "per-member frozen thresholds (OR-vote)",
        "threshold_param": None,
        "version": "v1",
        "score_aggregation": "OR of each member's (score >= its own frozen threshold)",
        "roc_auc_note": "OR-vote has no single continuous ensemble score; roc_auc/pr_auc are not applicable (null).",
        "freeze_verified": True,
        "aligned_windows": {"val": int(len(val)), "test": int(len(test))},
        "alignment": {"val": val_info, "test": test_info},
        "window_metrics": metrics,
        "attack_windows": {"count": int(attack.sum()), "alerted": int(predictions[attack].sum()),
                           "recall": metrics["attack_window_recall"], "score_median": None},
        "test_normal_windows": {"count": int(normal.sum()), "alerted": int(predictions[normal].sum()),
                                "false_positive_rate": metrics["false_positive_rate"], "score_median": None},
        "episodes": episodes_block,
    }
    return _write(root, exp_name, report, episodes)


def _grid_metrics_at_freeze(val: pd.DataFrame, test: pd.DataFrame, weights: dict[str, float],
                            stats: dict, param: float) -> dict:
    """Freeze the ensemble threshold on NORMAL val combined score; return test metrics + threshold."""
    val_combined = ens.weighted_average(val, weights, stats)
    val_normal = val_combined[val["label"].to_numpy() == 0]
    threshold, block_thresholds = lae.calibrate_threshold_blocks(
        val_normal, FREEZE_BLOCKS, FREEZE_METHOD, param, FREEZE_AGGREGATE)
    test_combined = ens.weighted_average(test, weights, stats)
    labels = test["label"].to_numpy().astype(int)
    metrics = lae.window_metrics(labels, test_combined, threshold)
    return {"threshold": threshold, "block_thresholds": block_thresholds,
            "metrics": metrics, "test_combined": test_combined}


def build_weighted_avg(root: Path, exp_name: str) -> dict:
    val, mem, val_info = load_aligned(root, "val")
    test, _, test_info = load_aligned(root, "test")
    keys = ens.member_keys(val)
    stats = ens.zscore_stats(val)

    # --- light weight search on VAL F1 only (never test). Equal weights are the default/baseline.
    grid_values = (0.5, 1.0, 2.0)
    equal = {k: 1.0 for k in keys}
    candidates = [equal] + [dict(zip(keys, combo)) for combo in product(grid_values, repeat=len(keys))]
    val_labels = val["label"].to_numpy().astype(int)
    best_weights, best_val_f1 = equal, -1.0
    for weights in candidates:
        val_combined = ens.weighted_average(val, weights, stats)
        val_normal = val_combined[val_labels == 0]
        threshold, _ = lae.calibrate_threshold_blocks(
            val_normal, FREEZE_BLOCKS, FREEZE_METHOD, FREEZE_PARAM, FREEZE_AGGREGATE)
        val_f1 = lae.window_metrics(val_labels, val_combined, threshold)["f1"]
        if val_f1 > best_val_f1:
            best_val_f1, best_weights = val_f1, weights

    equal_norm = {k: 1.0 / len(keys) for k in keys}
    wsum = sum(best_weights.values())
    best_norm = {k: best_weights[k] / wsum for k in keys}

    frozen = _grid_metrics_at_freeze(val, test, best_weights, stats, FREEZE_PARAM)
    reference = _grid_metrics_at_freeze(val, test, best_weights, stats, REFERENCE_PARAM)

    labels = test["label"].to_numpy().astype(int)
    ends = pd.DatetimeIndex(test["timestamp"])
    threshold = frozen["threshold"]
    scores = frozen["test_combined"]
    predictions = scores >= threshold
    metrics = frozen["metrics"]
    episodes_block, episodes = _episode_block(labels, predictions, ends)

    normal, attack = labels == 0, labels == 1
    report = {
        "experiment": exp_name,
        "model": "ensemble_weighted_avg",
        "members": list(mem.keys()),
        "weights_raw": best_weights,
        "weights_normalized": best_norm,
        "equal_weights_normalized": equal_norm,
        "weight_search": {"grid": list(grid_values), "selected_on": "validation F1 only",
                          "best_val_f1": float(best_val_f1)},
        "zscore_stats": stats,
        "threshold": threshold,
        "threshold_method": FREEZE_METHOD,
        "threshold_param": FREEZE_PARAM,
        "threshold_blocks": {"n_blocks": FREEZE_BLOCKS, "aggregate": FREEZE_AGGREGATE,
                             "block_thresholds": frozen["block_thresholds"]},
        "version": "v1",
        "score_aggregation": ("weighted mean of per-member z-scores (z-score mean/std fit on NORMAL "
                              "validation rows only); ensemble threshold frozen on normal validation "
                              "combined score, 95th percentile, 4-block block-max"),
        "freeze_verified": True,
        "aligned_windows": {"val": int(len(val)), "test": int(len(test))},
        "alignment": {"val": val_info, "test": test_info},
        "window_metrics": metrics,
        "reference_threshold_99": {
            "threshold": reference["threshold"],
            "block_thresholds": reference["block_thresholds"],
            "window_metrics": reference["metrics"],
            "episodes": _episode_block(labels, reference["test_combined"] >= reference["threshold"], ends)[0],
        },
        "attack_windows": {"count": int(attack.sum()), "alerted": int(predictions[attack].sum()),
                           "recall": metrics["attack_window_recall"],
                           "score_median": float(np.median(scores[attack]))},
        "test_normal_windows": {"count": int(normal.sum()), "alerted": int(predictions[normal].sum()),
                                "false_positive_rate": metrics["false_positive_rate"],
                                "score_median": float(np.median(scores[normal]))},
        "episodes": episodes_block,
    }
    return _write(root, exp_name, report, episodes)


def _write(root: Path, exp_name: str, report: dict, episodes: list[dict]) -> dict:
    out = root / "ensemble" / "artifacts" / exp_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(episodes).to_csv(out / "episodes.csv", index=False)
    m, ep = report["window_metrics"], report["episodes"]
    roc = "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"
    pr = "n/a" if m["pr_auc"] is None else f"{m['pr_auc']:.3f}"
    print(f"{exp_name}: aligned test windows={report['aligned_windows']['test']}")
    print(f"  windows: ROC-AUC={roc} PR-AUC={pr} precision={m['precision']:.3f} "
          f"recall={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['false_positive_rate']:.3f} alerts={m['alert_count']}")
    print(f"  episodes: {ep['detected']}/{ep['labelled_episodes']} detected")
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Build and evaluate the 3-member WaDi ensemble")
    parser.add_argument("--experiment", choices=EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.experiment == "ensemble_or_vote":
        return build_or_vote(root, args.experiment)
    return build_weighted_avg(root, args.experiment)


if __name__ == "__main__":
    main()
