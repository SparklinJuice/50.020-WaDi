"""Dataset / evaluation summary for the analytical (non-operator) chat scope.

The per-alert operator chat (`chat.py` + `explain.py`) is deliberately **ground-truth-free**: it
only ever sees the detector's `llm_context`. That is the realistic operator view.

This module builds a SEPARATE, clearly-labelled EVALUATION SUMMARY that *does* draw on ground truth
and evaluation metrics, so the chat can also answer dataset-level and model-performance questions
("how many attacks in total", "what types of attacks", "which model caught the most"). The summary
is honest that it uses evaluation information a deployed operator model would not have.

Every number comes from a real committed artifact on disk — nothing is fabricated. If a file is
missing it is omitted and noted rather than invented. The function is pure (reads files, returns a
dict/str); the server caches the result at startup and hands it to the chat prompt.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

# Models to surface, in a sensible display order. Each entry is (display_name, artifact path relative
# to the repo root). The ensemble k-of-n variants are included when present so cross-model questions
# work. Only `evaluation.json` files are read — no checkpoints, no model code, no ensemble logic.
MODEL_SPECS: list[tuple[str, str]] = [
    ("Ridge (sensor regressor)", "sensorreg/artifacts/sensorreg_unsupervised_v1/evaluation.json"),
    ("LSTM forecaster", "lstmfc/artifacts/lstm_fc_unsupervised_v3/evaluation.json"),
    ("LSTM autoencoder", "lstmae/artifacts/lstm_ae_unsupervised_v3/evaluation.json"),
    ("Isolation forest", "iforest/artifacts/iforest_unsupervised/evaluation.json"),
    ("Ensemble OR-vote (k=1 of 3)", "ensemble/artifacts/ensemble_or_vote/evaluation.json"),
    ("Ensemble vote (k=2 of 3)", "ensemble/artifacts/ensemble_vote_k2/evaluation.json"),
    ("Ensemble vote (k=3 of 3)", "ensemble/artifacts/ensemble_vote_k3/evaluation.json"),
]

ATTACK_CATALOGUE_CSV = "data_exploration/wadi_attack_catalogue.csv"
ATTACK_DESCRIPTIONS_CSV = "data_exploration/wadi_attack_descriptions.csv"

# The experiment whose ui/alerts.json the GUI shows by default (matches config.EXPERIMENT).
DEFAULT_ALERTS_EXPERIMENT = "lstm_ae_unsupervised_v3"

# Models whose frozen threshold is NOT the shared 95th percentile need an honest caveat. The LSTM-AE
# v3 headline metrics are at the 99th percentile and single-seed (the p95 re-freeze is a known
# deferred item), so we label them rather than silently comparing them against the p95 models.
_LSTMAE_CAVEAT = (
    "LSTM-AE metrics are at the 99th-percentile threshold and single-seed (its p95 re-freeze is a "
    "known deferred item); Ridge and the forecaster use the 95th percentile."
)


def _round(value: object, ndigits: int = 3) -> object:
    """Round floats for compactness; pass non-numbers through unchanged."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), ndigits)
    return value


def _threshold_label(ev: dict) -> str:
    """Human-readable frozen-threshold description from an evaluation.json."""
    method = ev.get("threshold_method")
    param = ev.get("threshold_param")
    if method == "percentile" and param is not None:
        return f"{param:g}th percentile"
    if method:
        return str(method)
    return "n/a"


def _model_summary(name: str, path: Path) -> dict | None:
    """Compact per-model record read from its evaluation.json, or None when the file is missing."""
    if not path.exists():
        return None
    ev = json.loads(path.read_text())
    wm = ev.get("window_metrics", {}) or {}
    ep = ev.get("episodes", {}) or {}
    rec = {
        "name": name,
        "experiment": ev.get("experiment"),
        "threshold": _threshold_label(ev),
        "window_metrics": {
            "roc_auc": _round(wm.get("roc_auc")),
            "pr_auc": _round(wm.get("pr_auc")),
            "precision": _round(wm.get("precision")),
            "recall": _round(wm.get("recall")),
            "f1": _round(wm.get("f1")),
            "false_positive_rate": _round(wm.get("false_positive_rate"), 4),
            "tp": wm.get("tp"),
            "fp": wm.get("fp"),
            "fn": wm.get("fn"),
            "tn": wm.get("tn"),
            "attack_windows": wm.get("attack_windows"),
        },
        "episodes": {
            "labelled_episodes": ep.get("labelled_episodes"),
            "detected": ep.get("detected"),
            "detection_rate": _round(ep.get("detection_rate")),
            "mean_detection_delay_s": _round(ep.get("mean_detection_delay_s"), 1),
            "median_detection_delay_s": _round(ep.get("median_detection_delay_s"), 1),
        },
    }
    if "lstm_ae" in (ev.get("experiment") or ""):
        rec["caveat"] = _LSTMAE_CAVEAT
    return rec


def _attacks(root: Path) -> dict:
    """The labelled-attack catalogue: id, type/description, start, duration, stages.

    Joins the timing catalogue (`wadi_attack_catalogue.csv`) with the human descriptions
    (`wadi_attack_descriptions.csv`). Per-attack detection (which model caught it) is attached from
    each model's evaluation.json catalogue block in `build_evaluation_summary`.
    """
    cat_path = root / ATTACK_CATALOGUE_CSV
    desc_path = root / ATTACK_DESCRIPTIONS_CSV
    notes: list[str] = []

    descriptions: dict[str, str] = {}
    if desc_path.exists():
        with desc_path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                descriptions[row["attack"]] = row.get("description", "").strip()
    else:
        notes.append(f"missing {ATTACK_DESCRIPTIONS_CSV}")

    attacks: list[dict] = []
    if cat_path.exists():
        with cat_path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                aid = row["attack"]
                attacks.append(
                    {
                        "id": aid,
                        "description": descriptions.get(aid, ""),
                        "start": row.get("start"),
                        "duration_min": _round(float(row["duration_min"]), 1)
                        if row.get("duration_min")
                        else None,
                        "stages": row.get("stages"),
                    }
                )
    else:
        notes.append(f"missing {ATTACK_CATALOGUE_CSV}")

    return {"count": len(attacks), "attacks": attacks, "notes": notes}


def _per_attack_detection(models: list[dict], root: Path) -> dict[str, list[str]]:
    """Map attack id -> list of model display names that detected it, from each eval catalogue."""
    detected_by: dict[str, list[str]] = {}
    for name, rel in MODEL_SPECS:
        path = root / rel
        if not path.exists():
            continue
        ev = json.loads(path.read_text())
        per_attack = (ev.get("catalogue") or {}).get("per_attack") or []
        for entry in per_attack:
            if entry.get("detected"):
                detected_by.setdefault(entry["attack"], []).append(name)
    return detected_by


def _alert_totals(root: Path, experiment: str) -> dict:
    """Count and peak-severity distribution of the alerts in the experiment's ui/alerts.json."""
    path = root / "lstmae" / "artifacts" / experiment / "ui" / "alerts.json"
    if not path.exists():
        return {"experiment": experiment, "count": 0, "note": f"missing {path.name}"}
    alerts = json.loads(path.read_text())
    # Band alerts by peak severity so "how many alerts / how severe" is answerable compactly.
    bands = {"low (<1.5x)": 0, "medium (1.5-2x)": 0, "high (2-3x)": 0, "critical (>=3x)": 0}
    for alert in alerts:
        sev = float(alert.get("llm_context", {}).get("peak_severity", 0.0) or 0.0)
        if sev >= 3.0:
            bands["critical (>=3x)"] += 1
        elif sev >= 2.0:
            bands["high (2-3x)"] += 1
        elif sev >= 1.5:
            bands["medium (1.5-2x)"] += 1
        else:
            bands["low (<1.5x)"] += 1
    return {"experiment": experiment, "count": len(alerts), "by_peak_severity": bands}


def build_evaluation_summary(root: str | Path, experiment: str = DEFAULT_ALERTS_EXPERIMENT) -> dict:
    """Assemble the compact dataset/evaluation summary from real committed artifacts.

    Pure function: reads evaluation.json files and the attack catalogue CSVs under ``root`` and
    returns a compact dict (aggregate numbers + short per-model and per-attack tables, never raw
    per-window dumps). Missing files are omitted and noted, not invented.
    """
    root = Path(root)

    models = [rec for name, rel in MODEL_SPECS if (rec := _model_summary(name, root / rel))]
    missing_models = [name for name, rel in MODEL_SPECS if not (root / rel).exists()]

    attacks = _attacks(root)
    detected_by = _per_attack_detection(models, root)
    for attack in attacks["attacks"]:
        attack["detected_by"] = detected_by.get(attack["id"], [])

    # Best model by episodes detected, for a quick "which caught the most" answer.
    best = None
    for m in models:
        det = m["episodes"].get("detected")
        if det is not None and (best is None or det > best["episodes"]["detected"]):
            best = m

    return {
        "scope": "EVALUATION SUMMARY (includes ground truth; for analysis, not the operator view)",
        "caveat": (
            "These figures use ground-truth attack labels and held-out evaluation metrics. A "
            "deployed operator model does not have them; they are for dataset analysis only. "
            + _LSTMAE_CAVEAT
        ),
        "dataset": {
            "labelled_attacks": attacks["count"],
            "labelled_episodes": models[0]["episodes"]["labelled_episodes"] if models else None,
            "test_split": "WaDi recorded test split (2017-10-09 to 2017-10-11)",
        },
        "models": models,
        "missing_models": missing_models,
        "best_by_episodes_detected": (
            {"name": best["name"], "detected": best["episodes"]["detected"],
             "labelled_episodes": best["episodes"]["labelled_episodes"]}
            if best else None
        ),
        "attacks": attacks,
        "alerts_shown": _alert_totals(root, experiment),
    }


def format_summary_for_prompt(summary: dict) -> str:
    """Render the summary dict as a compact, clearly-labelled text block for the LLM system prompt."""
    lines: list[str] = [summary["scope"], summary["caveat"], ""]

    ds = summary["dataset"]
    lines.append(
        f"Dataset: {ds['labelled_attacks']} labelled attacks across "
        f"{ds['labelled_episodes']} episodes on the {ds['test_split']}."
    )

    lines.append("")
    lines.append("Per-model detection (episodes detected / labelled; window metrics):")
    for m in summary["models"]:
        ep = m["episodes"]
        wm = m["window_metrics"]
        lines.append(
            f"- {m['name']} [{m['threshold']}]: episodes {ep['detected']}/{ep['labelled_episodes']} "
            f"(rate {ep['detection_rate']}); F1 {wm['f1']}, precision {wm['precision']}, "
            f"recall {wm['recall']}, false-positive rate {wm['false_positive_rate']}."
        )
    if summary["missing_models"]:
        lines.append(f"(Omitted, artifact not found: {', '.join(summary['missing_models'])}.)")

    best = summary.get("best_by_episodes_detected")
    if best:
        lines.append("")
        lines.append(
            f"Most episodes detected: {best['name']} "
            f"({best['detected']}/{best['labelled_episodes']})."
        )

    lines.append("")
    lines.append(f"Labelled attacks ({summary['attacks']['count']}) — id: type (detected by):")
    for a in summary["attacks"]["attacks"]:
        detectors = ", ".join(a["detected_by"]) if a["detected_by"] else "none"
        desc = a["description"] or "(no description)"
        lines.append(
            f"- {a['id']} @ {a['start']} ({a['duration_min']} min, stages {a['stages']}): "
            f"{desc} [detected by: {detectors}]"
        )

    al = summary["alerts_shown"]
    lines.append("")
    lines.append(
        f"Alerts shown in the GUI ({al['experiment']}): {al['count']} total"
        + (
            "; by peak severity " + ", ".join(f"{k}: {v}" for k, v in al["by_peak_severity"].items())
            if al.get("by_peak_severity")
            else ""
        )
        + "."
    )
    return "\n".join(lines)
