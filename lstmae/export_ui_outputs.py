"""Export UI / LLM-ready outputs for a frozen LSTM autoencoder.

    python export_ui_outputs.py --experiment lstm_ae_attack_informed

Writes artifacts/<experiment>/ui/: alerts.json, timeseries.parquet,
sensor_metadata.json, model_summary.json. See specs/ui-interface.md.

Each alert has two top-level keys: `llm_context` (detector outputs only, safe to
send to the LLM) and `ground_truth_overlay` (labels and attack catalogue, for
the UI's evaluation view only; never send it to the LLM).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from models import lstm_autoencoder as lae

TOP_K = 5
MERGE_GAP_WINDOWS = 2          # alerted windows separated by <= 2 quiet windows merge
ACTUATOR_EXTRA_LOOKBACK_S = 30  # beyond the window span, when scanning actuator changes
FAULT_DOMINANCE = 0.9          # share of raw error from one sensor
FAULT_RANGE_WIDTHS = 10.0      # how far outside the typical range (in range widths)
EPS = 1e-8

INSTRUMENTS = {
    "AIT": "analyser (water quality)",
    "DPIT": "differential pressure transmitter",
    "FIC": "flow indicator controller",
    "FIT": "flow transmitter",
    "FQ": "flow totaliser",
    "LS": "level switch",
    "LT": "level transmitter",
    "MCV": "modulating control valve",
    "MV": "motorised valve",
    "P": "pump",
    "PIC": "pressure indicator controller",
    "PIT": "pressure transmitter",
}
SIGNALS = {
    "PV": "process value",
    "CO": "controller output",
    "STATUS": "state",
    "AH": "high-level alarm",
    "AL": "low-level alarm",
    "SPEED": "speed",
}
# iTrust SWaT/WaDi convention (assumed; not documented in table_WADI.pdf).
STATE_LABELS = {
    "MV": {0: "MOVING", 1: "CLOSED", 2: "OPEN"},
    "P": {1: "OFF", 2: "ON"},
    "LS": {0: "NORMAL", 1: "ALARM"},
}
TAG_RE = re.compile(r"^(\w+?)_([A-Z]+)_(\d+)_([A-Z]+)$")


def decode_tag(tag: str, discrete: set[str]) -> dict:
    m = TAG_RE.match(tag)
    if m:
        stage, instrument, number, signal = m.groups()
    else:
        stage, instrument, number, signal = "plant", "unknown", "", "unknown"
    return {
        "tag": tag,
        "stage": stage,
        "instrument": instrument,
        "instrument_name": INSTRUMENTS.get(instrument, "unknown"),
        "id": number,
        "signal": signal,
        "signal_name": SIGNALS.get(signal, "unknown"),
        "kind": "discrete" if tag in discrete else "continuous",
        "is_actuator_state": instrument in ("MV", "P") and signal == "STATUS",
    }


def state_label(meta: dict, value: float) -> str | None:
    labels = STATE_LABELS.get(meta["instrument"])
    if meta["kind"] != "discrete" or labels is None:
        return None
    return labels.get(int(round(value)), f"CODE_{int(round(value))}")


def snap_discrete(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Round expected discrete values to the nearest code seen in training."""
    idx = np.abs(values[:, None] - codes[None, :]).argmin(axis=1)
    return codes[idx]


def merge_alerts(alerted: np.ndarray, ends: pd.DatetimeIndex) -> list[tuple[int, int]]:
    """Merge alerted windows into events, bridging gaps of <= MERGE_GAP_WINDOWS.

    A timestamp discontinuity (segment gap) always splits an event.
    """
    idx = np.flatnonzero(alerted)
    if not len(idx):
        return []
    events, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        contiguous = (ends[i] - ends[prev]) == pd.Timedelta(seconds=lae.STEP_SECONDS * (i - prev))
        if i - prev - 1 <= MERGE_GAP_WINDOWS and contiguous:
            prev = i
            continue
        events.append((start, prev))
        start = prev = i
    events.append((start, prev))
    return events


def _f(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 6)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Export UI/LLM outputs for a frozen LSTM-AE")
    parser.add_argument("--experiment", choices=lae.EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=lae.ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    exp = lae.get_experiment(args.experiment, root, args.seed)
    out = exp.artifact_dir / "ui"
    out.mkdir(parents=True, exist_ok=True)

    # ---- frozen model, threshold, score definition
    features = lae.load_feature_names(exp.feature_names_path)
    threshold_info = json.loads((exp.artifact_dir / "threshold.json").read_text())
    lae.verify_freeze(threshold_info, exp.artifact_dir / "checkpoint.pt", features)
    checkpoint = lae.load_checkpoint(exp.artifact_dir / "checkpoint.pt", features, exp.name)
    device = lae.resolve_device(args.device)
    model = lae.model_from_checkpoint(checkpoint).to(device)
    threshold = float(threshold_info["threshold"])
    score_spec = threshold_info.get("score", {"method": "mean_mse"})
    size = int(threshold_info["window_size"])
    scaler = joblib.load(exp.scaler_path)
    config = json.loads((root / "data_exploration" / "wadi_feature_config.json").read_text())
    discrete = set(config.get("discrete", []))
    meta = {f: decode_tag(f, discrete) for f in features}

    # ---- normal references (train range, validation error medians)
    train = lae.load_split(exp.processed_dir, "train", features)
    train_raw = scaler.inverse_transform(train[features].to_numpy(np.float64))
    p1, p99 = np.percentile(train_raw, 1, axis=0), np.percentile(train_raw, 99, axis=0)
    codes = {f: np.unique(np.round(train_raw[:, i])) for i, f in enumerate(features) if meta[f]["kind"] == "discrete"}
    del train, train_raw
    val_scores = pd.read_csv(exp.artifact_dir / "val_scores.csv")
    # Normal reference error: 99th percentile on normal validation windows. (A median
    # is ~0 for rarely-active alarms and makes their ratios meaningless.)
    err_p99 = np.maximum(val_scores[[f"err_{f}" for f in features]].quantile(0.99).to_numpy(), EPS)

    # ---- test: scores, errors, last-step reconstruction
    test = lae.load_split(exp.processed_dir, "test", features)  # unclipped: "actual" values stay raw
    # STEP 0: the model sees the clipped windows
    w = lae.build_windows(lae.clip_frame(test, features, exp.clip_sigma), features, size, 1, "test")
    errors = lae.reconstruction_errors(model, w.X, device=device)
    fe = errors["feature_errors"]
    scores = lae.score_windows(fe, w.ends, score_spec)  # STEPs 1 + 4
    expected = scaler.inverse_transform(lae.reconstruct_last_step(model, w.X, device=device))
    for i, f in enumerate(features):
        if f in codes:
            expected[:, i] = snap_discrete(expected[:, i], codes[f])
    actual_rows = scaler.inverse_transform(test[features].to_numpy(np.float64))
    row_pos = pd.Series(np.arange(len(test)), index=pd.DatetimeIndex(test["timestamp"]))
    actual = actual_rows[row_pos.loc[w.ends].to_numpy()]
    ratio = fe / err_p99  # error as a multiple of the normal 99th-percentile error

    def typical(f: str, i: int) -> dict:
        if f in codes:
            return {"training_states": [state_label(meta[f], c) or str(int(c)) for c in codes[f]]}
        return {"typical_range": [_f(p1[i]), _f(p99[i])]}

    def outside(f: str, i: int, value: float, width: float) -> bool:
        if f in codes:
            return bool(np.round(value) not in codes[f])
        return bool(value < p1[i] - 0.05 * width or value > p99[i] + 0.05 * width)

    alerted = scores >= threshold
    events = merge_alerts(alerted, w.ends)
    alert_id = np.full(len(scores), -1)
    for k, (a, b) in enumerate(events, start=1):
        alert_id[a:b + 1] = k

    # ---- timeseries.parquet (one row per 10 s window end)
    ts = {
        "timestamp": w.ends,
        "score": scores,
        "severity": scores / threshold,
        "alerted": alerted,
        "alert_id": alert_id,
        "gt_label": w.labels.astype(np.int8),  # evaluation overlay only
    }
    for i, f in enumerate(features):
        ts[f"actual__{f}"] = actual[:, i]
        ts[f"expected__{f}"] = expected[:, i]
        ts[f"err_vs_normal_p99__{f}"] = ratio[:, i]
    pd.DataFrame(ts).to_parquet(out / "timeseries.parquet", index=False)

    # ---- alerts.json
    catalogue = pd.read_csv(root / "data_exploration" / "wadi_attack_catalogue.csv")
    desc_path = root / "data_exploration" / "wadi_attack_descriptions.csv"
    descriptions = (
        pd.read_csv(desc_path).set_index("attack").to_dict("index") if desc_path.exists() else {}
    )
    status_tags = [f for f in features if meta[f]["is_actuator_state"]]
    test_ts = pd.DatetimeIndex(test["timestamp"])
    window_span = pd.Timedelta(seconds=(size - 1) * lae.STEP_SECONDS)
    alerts = []
    for k, (a, b) in enumerate(events, start=1):
        sl = slice(a, b + 1)
        start, end = w.ends[a], w.ends[b]
        peak = a + int(np.argmax(scores[sl]))
        mean_ratio = ratio[sl].mean(axis=0)
        top = np.argsort(mean_ratio)[::-1][:TOP_K]

        top_sensors = []
        for i in top:
            f = features[i]
            act, exp_v = actual[peak, i], expected[peak, i]
            width = max(p99[i] - p1[i], EPS)
            top_sensors.append(
                {
                    **{k2: meta[f][k2] for k2 in ("tag", "stage", "instrument_name", "signal_name", "kind")},
                    "error_vs_normal_p99_mean": _f(mean_ratio[i]),
                    "error_vs_normal_p99_peak": _f(ratio[peak, i]),
                    "actual_at_peak": _f(act),
                    "expected_at_peak": _f(exp_v),
                    "actual_state": state_label(meta[f], act),
                    "expected_state": state_label(meta[f], exp_v),
                    **typical(f, i),
                    "outside_typical_range": outside(f, i, act, width),
                }
            )

        stages = {}
        for i, f in enumerate(features):
            stages.setdefault(meta[f]["stage"], []).append(mean_ratio[i])
        stage_summary = sorted(
            (
                {"stage": s, "mean_error_vs_normal_p99": _f(np.mean(v)), "sensors_over_10x": int(np.sum(np.array(v) > 10))}
                for s, v in stages.items()
            ),
            key=lambda d: -d["mean_error_vs_normal_p99"],
        )

        lo, hi = start - window_span - pd.Timedelta(seconds=ACTUATOR_EXTRA_LOOKBACK_S), end
        rows = np.flatnonzero((test_ts >= lo) & (test_ts <= hi))
        changes = []
        for f in status_tags:
            i = features.index(f)
            vals = np.round(actual_rows[rows, i])
            for j in np.flatnonzero(np.diff(vals) != 0):
                changes.append(
                    {
                        "timestamp": str(test_ts[rows[j + 1]]),
                        "tag": f,
                        "from": state_label(meta[f], vals[j]),
                        "to": state_label(meta[f], vals[j + 1]),
                    }
                )
        changes.sort(key=lambda c: c["timestamp"])

        raw_share = fe[sl].sum(axis=0) / max(fe[sl].sum(), EPS)
        dom = int(np.argmax(raw_share))
        width = max(p99[dom] - p1[dom], EPS)
        dist = max(p1[dom] - actual[sl, dom].min(), actual[sl, dom].max() - p99[dom], 0.0) / width
        fault = bool(raw_share[dom] >= FAULT_DOMINANCE and dist >= FAULT_RANGE_WIDTHS)

        # ground truth (evaluation overlay only)
        cover_start = start - window_span
        overlay_attacks = []
        for _, row in catalogue.iterrows():
            s0 = pd.Timestamp(row["start"])
            s1 = s0 + pd.Timedelta(minutes=float(row["duration_min"]))
            overlap = (min(end, s1) - max(cover_start, s0)).total_seconds()
            if overlap > 0:
                d = descriptions.get(row["attack"], {})
                overlay_attacks.append(
                    {
                        "attack": row["attack"],
                        "official_id": d.get("official_id"),
                        "description": d.get("description"),
                        "attack_start": str(s0),
                        "attack_end": str(s1),
                        "overlap_ratio_of_alert": _f(overlap / max((end - cover_start).total_seconds(), 1)),
                        "overlap_ratio_of_attack": _f(overlap / max((s1 - s0).total_seconds(), 1)),
                    }
                )

        alerts.append(
            {
                "alert_id": k,
                "llm_context": {
                    "detector": exp.name,
                    "start_timestamp": str(start),
                    "end_timestamp": str(end),
                    "duration_s": float((end - start).total_seconds() + lae.STEP_SECONDS),
                    "window_count": int(b - a + 1),
                    "alerted_window_count": int(alerted[sl].sum()),
                    "peak_timestamp": str(w.ends[peak]),
                    "peak_score": _f(scores[peak]),
                    "peak_severity": _f(scores[peak] / threshold),
                    "mean_severity": _f(scores[sl].mean() / threshold),
                    "top_sensors": top_sensors,
                    "stage_summary": stage_summary,
                    "actuator_changes": changes,
                    "possible_sensor_fault": {
                        "flag": fault,
                        "sensor": features[dom] if fault else None,
                        "share_of_error": _f(raw_share[dom]),
                        "note": "heuristic: one sensor dominates the error while far outside its training range",
                    },
                },
                "ground_truth_overlay": {
                    "labelled_attack_window_fraction": _f(w.labels[sl].mean()),
                    "matched_attacks": overlay_attacks,
                },
            }
        )
    (out / "alerts.json").write_text(json.dumps(alerts, indent=2), encoding="utf-8")

    # ---- sensor_metadata.json
    sensors = [
        {
            **meta[f],
            **typical(f, i),
            "normal_error_p99": _f(err_p99[i]),
            "state_codes": (
                {str(int(c)): state_label(meta[f], c) for c in codes[f]} if f in codes else None
            ),
        }
        for i, f in enumerate(features)
    ]
    (out / "sensor_metadata.json").write_text(json.dumps(sensors, indent=2), encoding="utf-8")

    # ---- model_summary.json
    evaluation_path = exp.artifact_dir / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.exists() else {}
    summary = {
        "detector": exp.name,
        "version": exp.version,
        "attack_informed": exp.attack_informed,
        "score_aggregation": lae.describe_score(score_spec),
        "threshold": threshold,
        "validation_false_alarm_rate": threshold_info.get("validation_alert_rate"),
        "window_size_s": size * lae.STEP_SECONDS,
        "step_s": lae.STEP_SECONDS,
        "feature_count": len(features),
        "alert_count": len(alerts),
        "alerts_flagged_possible_sensor_fault": int(sum(a["llm_context"]["possible_sensor_fault"]["flag"] for a in alerts)),
        "evaluation": {  # ground-truth metrics: evaluation view only
            "window_metrics": evaluation.get("window_metrics"),
            "episodes": evaluation.get("episodes"),
        },
    }
    (out / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{exp.name}: {len(alerts)} alerts "
        f"({summary['alerts_flagged_possible_sensor_fault']} flagged possible sensor fault) -> {out}"
    )
    return summary


if __name__ == "__main__":
    main()
