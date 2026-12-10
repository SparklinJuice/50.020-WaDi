"""Build and evaluate the 3-member WaDi ensemble (no retraining).

    python build_ensemble.py --experiment ensemble_or_vote      # k-of-n vote, k=1 (OR)
    python build_ensemble.py --experiment ensemble_vote_k2      # k-of-n vote, k=2 (majority)
    python build_ensemble.py --experiment ensemble_vote_k3      # k-of-n vote, k=3 (AND / unanimous)
    python build_ensemble.py --experiment ensemble_weighted_avg

Reads the three members' frozen val/test score CSVs, inner-joins them on timestamp so every member
is scored on identical windows, then applies one of the combination strategies:

  ensemble_or_vote /    : k-of-n vote -- flag a window if AT LEAST k of the n=3 members flag it at
  ensemble_vote_k2 /      their OWN frozen thresholds (k=1 OR, k=2 majority, k=3 unanimous). No new
  ensemble_vote_k3        threshold is frozen; each member uses its already-frozen per-member
                          threshold. A pure vote has no single continuous score, so roc_auc / pr_auc
                          are null (with a note) rather than fabricated. Each vote eval also records
                          a per-member summary and the full k=1..3 sweep so the trade-off is explicit.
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

EXPERIMENT_NAMES = (
    "ensemble_or_vote",
    "ensemble_weighted_avg",
    "ensemble_vote_k2",
    "ensemble_vote_k3",
)
# k-of-n vote experiments -> required number of agreeing members (n = 3 members).
VOTE_K_BY_EXPERIMENT = {"ensemble_or_vote": 1, "ensemble_vote_k2": 2, "ensemble_vote_k3": 3}
VOTE_K_LABEL = {1: "OR-vote (any member)", 2: "majority (>=2 of 3)", 3: "AND-vote (unanimous, 3 of 3)"}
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


def _member_threshold_param(member: ens.Member) -> dict:
    """Read a member's frozen threshold.json -> {method, param, threshold} for documentation."""
    meta = json.loads(member.threshold_json.read_text())
    return {"method": meta.get("method"), "param": meta.get("param"),
            "threshold": float(meta["threshold"])}


def _per_member_summary(test: pd.DataFrame, mem: dict[str, ens.Member],
                        thresholds: dict[str, float]) -> dict:
    """Standalone episodes + F1 for each member at its own frozen threshold (on the aligned test set).

    Reported for completeness so the k-of-n trade-off is explicit; computed on the SAME aligned
    windows the vote uses, so a member's number here can differ slightly from its own standalone eval
    (which runs on its full, un-joined window set).
    """
    labels = test["label"].to_numpy().astype(int)
    ends = pd.DatetimeIndex(test["timestamp"])
    out: dict[str, dict] = {}
    for key in ens.member_keys(test):
        preds = test[f"score_{key}"].to_numpy() >= float(thresholds[key])
        m = _manual_metrics(labels, preds)
        ep, _ = _episode_block(labels, preds, ends)
        out[key] = {
            "threshold": _member_threshold_param(mem[key]),
            "episodes_detected": ep["detected"],
            "labelled_episodes": ep["labelled_episodes"],
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "false_positive_rate": m["false_positive_rate"], "alert_count": m["alert_count"],
        }
    return out


def _k_sweep(test: pd.DataFrame, thresholds: dict[str, float], n: int) -> list[dict]:
    """k=1..n window/episode metrics on the aligned test set (the full trade-off table)."""
    labels = test["label"].to_numpy().astype(int)
    ends = pd.DatetimeIndex(test["timestamp"])
    rows = []
    for k in range(1, n + 1):
        preds = ens.k_of_n_vote(test, thresholds, k)
        m = _manual_metrics(labels, preds)
        ep, _ = _episode_block(labels, preds, ends)
        rows.append({
            "k": k, "rule": VOTE_K_LABEL[k],
            "episodes_detected": ep["detected"], "labelled_episodes": ep["labelled_episodes"],
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "false_positive_rate": m["false_positive_rate"], "alert_count": m["alert_count"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
        })
    return rows


def build_vote(root: Path, exp_name: str, k: int) -> dict:
    val, mem, val_info = load_aligned(root, "val")   # aligned val only used to report aligned count
    test, _, test_info = load_aligned(root, "test")
    thresholds = {key: member.frozen_threshold() for key, member in mem.items()}
    threshold_params = {key: _member_threshold_param(member) for key, member in mem.items()}
    n = len(mem)

    labels = test["label"].to_numpy().astype(int)
    ends = pd.DatetimeIndex(test["timestamp"])
    predictions = ens.k_of_n_vote(test, thresholds, k)
    metrics = _manual_metrics(labels, predictions)
    episodes_block, episodes = _episode_block(labels, predictions, ends)

    normal, attack = labels == 0, labels == 1
    report = {
        "experiment": exp_name,
        "model": "ensemble_or_vote" if k == 1 else f"ensemble_vote_k{k}",
        "members": list(mem.keys()),
        "k_of_n": {"k": k, "n": n, "rule": VOTE_K_LABEL[k]},
        "member_thresholds": thresholds,
        "member_threshold_params": threshold_params,
        "threshold": None,
        "threshold_method": f"per-member frozen thresholds (k-of-n vote, k={k} of n={n})",
        "threshold_param": None,
        "version": "v1",
        "score_aggregation": (f"flag a window if at least k={k} of n={n} members have "
                              "(score >= its own frozen threshold)"),
        "roc_auc_note": ("A pure k-of-n vote has no single continuous ensemble score; roc_auc/pr_auc "
                         "are not applicable (null) rather than fabricated."),
        "freeze_verified": True,
        "aligned_windows": {"val": int(len(val)), "test": int(len(test))},
        "alignment": {"val": val_info, "test": test_info},
        "window_metrics": metrics,
        "per_member_summary": _per_member_summary(test, mem, thresholds),
        "k_sweep": _k_sweep(test, thresholds, n),
        "attack_windows": {"count": int(attack.sum()), "alerted": int(predictions[attack].sum()),
                           "recall": metrics["attack_window_recall"], "score_median": None},
        "test_normal_windows": {"count": int(normal.sum()), "alerted": int(predictions[normal].sum()),
                                "false_positive_rate": metrics["false_positive_rate"], "score_median": None},
        "episodes": episodes_block,
    }
    # Per-window series for the GUI: the vote count (0..n) with its vote threshold k. A window alerts
    # when vote_count >= k, so k is the threshold line plotted for this discrete series.
    _write_window_scores(root, exp_name, test, ens.vote_count(test, thresholds),
                         threshold=float(k), kind="vote_count")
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
    # Per-window series for the GUI: the continuous weighted-average z-score with its frozen
    # ensemble threshold.
    _write_window_scores(root, exp_name, test, scores, threshold=float(threshold),
                         kind="weighted_avg")
    return _write(root, exp_name, report, episodes)


def _write_window_scores(root: Path, exp_name: str, test: pd.DataFrame,
                         series: np.ndarray, threshold: float, kind: str) -> Path:
    """Write a committed per-window ensemble score series for GUI plotting (timestamp,ensemble_score).

    `kind` is "vote_count" (discrete 0..n for k-of-n votes; plotted with its vote threshold) or
    "weighted_avg" (continuous z-score). The series is aligned on the same test timestamps the
    ensemble was evaluated on, so the GUI can inner-join it into the aligned timeline. The threshold
    row stored here mirrors the GUI's thresholds.json entry (k for votes, frozen z for weighted-avg).
    """
    out = root / "ensemble" / "artifacts" / exp_name
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "timestamp": pd.DatetimeIndex(test["timestamp"]).astype(str),
        "ensemble_score": np.asarray(series, dtype=float),
    })
    frame.to_csv(out / "window_scores.csv", index=False)
    (out / "window_scores_meta.json").write_text(
        json.dumps({"kind": kind, "threshold": float(threshold),
                    "n_windows": int(len(frame))}, indent=2), encoding="utf-8")
    return out / "window_scores.csv"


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
    if args.experiment in VOTE_K_BY_EXPERIMENT:
        return build_vote(root, args.experiment, VOTE_K_BY_EXPERIMENT[args.experiment])
    return build_weighted_avg(root, args.experiment)


if __name__ == "__main__":
    main()
