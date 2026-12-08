"""Tests for export_ui_outputs.py (UI / LLM handoff files)."""

import json

import numpy as np
import pandas as pd

import export_ui_outputs as ui
from test_lstm_autoencoder import synthetic_root, trained_root  # noqa: F401  (shared fixtures)


def test_decode_tag_and_fallback():
    meta = ui.decode_tag("2_MV_201_STATUS", {"2_MV_201_STATUS"})
    assert (meta["stage"], meta["instrument_name"], meta["kind"], meta["is_actuator_state"]) == (
        "2", "motorised valve", "discrete", True)
    assert ui.decode_tag("LEAK_DIFF_PRESSURE", set())["instrument"] == "unknown"
    assert ui.state_label(meta, 2.0) == "OPEN" and ui.state_label(meta, 1.0) == "CLOSED"


def test_merge_alerts_bridges_short_gaps_only():
    ends = pd.date_range("2020-01-01", periods=12, freq="10s")
    alerted = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], bool)
    assert ui.merge_alerts(alerted, ends) == [(0, 4), (8, 8)]
    gap_ends = ends.where(np.arange(12) < 4, ends + pd.Timedelta(hours=1))
    assert ui.merge_alerts(np.array([1, 1, 1, 1, 1] + [0] * 7, bool), gap_ends) == [(0, 3), (4, 4)]


def test_ui_export_separates_ground_truth_from_llm_context(trained_root):
    ui.main(["--experiment", "lstm_ae_unsupervised", "--root", str(trained_root)])
    out = trained_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised" / "ui"
    alerts = json.loads((out / "alerts.json").read_text())
    ts = pd.read_parquet(out / "timeseries.parquet")
    features = json.loads((trained_root / "lstmae" / "artifacts" / "lstm_ae_unsupervised" / "feature_names.json").read_text())
    assert all(f"actual__{f}" in ts and f"expected__{f}" in ts for f in features)
    assert ts["timestamp"].is_monotonic_increasing
    for alert in alerts:
        assert set(alert) == {"alert_id", "llm_context", "ground_truth_overlay"}
        text = json.dumps(alert["llm_context"]).lower()
        for leak in ("label", "attack", "catalogue", "gt_"):
            assert leak not in text, leak
        assert len(alert["llm_context"]["top_sensors"]) <= ui.TOP_K
    assert len(alerts) == ts.loc[ts["alert_id"] > 0, "alert_id"].nunique()
