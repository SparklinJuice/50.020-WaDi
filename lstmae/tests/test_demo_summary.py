"""Tests for the dataset/evaluation summary builder (demo.summary).

These read the REAL committed artifacts (evaluation.json files + attack-catalogue CSVs) and assert
the assembled summary reflects their actual numbers. No network, no key, no model loading.
"""

from pathlib import Path

import json

import pytest

from demo import summary

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def built():
    return summary.build_evaluation_summary(ROOT)


def _eval(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def test_attack_count_matches_catalogue(built):
    catalogue_rows = (ROOT / summary.ATTACK_CATALOGUE_CSV).read_text().strip().splitlines()
    expected = len(catalogue_rows) - 1  # minus header
    assert built["attacks"]["count"] == expected == 14
    assert built["dataset"]["labelled_attacks"] == expected


def test_each_attack_has_type_and_timing(built):
    for a in built["attacks"]["attacks"]:
        assert a["id"].startswith("A")
        assert a["description"], f"attack {a['id']} missing description/type"
        assert a["start"]  # start time present
        assert a["duration_min"] is not None


def test_sensorreg_episodes_match_real_artifact(built):
    ev = _eval("sensorreg/artifacts/sensorreg_unsupervised_v1/evaluation.json")
    rec = next(m for m in built["models"] if m["experiment"] == "sensorreg_unsupervised_v1")
    assert rec["episodes"]["detected"] == ev["episodes"]["detected"] == 9
    assert rec["episodes"]["labelled_episodes"] == ev["episodes"]["labelled_episodes"] == 14
    assert rec["window_metrics"]["f1"] == round(ev["window_metrics"]["f1"], 3)


def test_lstmae_episodes_match_and_caveat_present(built):
    ev = _eval("lstmae/artifacts/lstm_ae_unsupervised_v3/evaluation.json")
    rec = next(m for m in built["models"] if m["experiment"] == "lstm_ae_unsupervised_v3")
    assert rec["episodes"]["detected"] == ev["episodes"]["detected"] == 9
    # LSTM-AE is now at the shared 95th percentile; the honest note is that it is a single seed-42 run.
    assert rec["threshold"] == "95th percentile"
    assert "caveat" in rec and "seed-42" in rec["caveat"]


def test_all_strong_models_included(built):
    experiments = {m["experiment"] for m in built["models"]}
    assert "sensorreg_unsupervised_v1" in experiments
    assert "lstm_fc_unsupervised_v3" in experiments
    assert "lstm_ae_unsupervised_v3" in experiments
    assert "ensemble_or_vote" in experiments
    assert not built["missing_models"]  # every spec'd artifact is committed


def test_best_by_episodes_is_ensemble_or_vote(built):
    best = built["best_by_episodes_detected"]
    assert best["name"] == "Ensemble OR-vote (k=1 of 3)"
    # After the Task-4 re-eval against the 95th-pct LSTM-AE member, OR-vote detects 11/14 episodes.
    assert best["detected"] == 11
    assert best["labelled_episodes"] == 14


def test_per_attack_detection_from_catalogue(built):
    # A10 is caught by the sensor regressor per its evaluation.json catalogue block.
    a10 = next(a for a in built["attacks"]["attacks"] if a["id"] == "A10")
    assert "Ridge (sensor regressor)" in a10["detected_by"]
    # A1 is not detected by the sensor regressor.
    a1 = next(a for a in built["attacks"]["attacks"] if a["id"] == "A1")
    assert "Ridge (sensor regressor)" not in a1["detected_by"]


def test_alert_totals_match_ui_alerts(built):
    path = ROOT / "lstmae" / "artifacts" / "lstm_ae_unsupervised_v3" / "ui" / "alerts.json"
    expected = len(json.loads(path.read_text()))
    assert built["alerts_shown"]["count"] == expected
    assert sum(built["alerts_shown"]["by_peak_severity"].values()) == expected


def test_format_for_prompt_is_labelled_and_compact(built):
    text = summary.format_summary_for_prompt(built)
    assert "EVALUATION SUMMARY (includes ground truth" in text
    assert "9/14" in text  # sensorreg episodes
    assert "Isolation forest" in text
    # Compact: no raw per-window dumps.
    assert "per_window" not in text
    assert len(text) < 6000
