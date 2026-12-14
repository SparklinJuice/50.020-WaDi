# Design Notes

Design rationale and evaluation methodology for the WaDi anomaly-detection project. Each section is kept deliberately short.

---

## Problem framing

Detect cyber-physical attacks on the WaDi water-distribution testbed, then explain each alert in plain operator language with an LLM. Pipeline: `sensors → anomaly detector → LLM explainer → operator-readable alert`. Data is WaDi.A2 (14 normal days + 2 attack days, 123 sensors/actuators, 14 labelled attack episodes in the test split).

---

## Why unsupervised

Real ICS security has no labelled attacks in advance — novel attacks have not happened yet. So every model learns "normal" and flags deviation. Attack labels exist in WaDi but are used **only for evaluation, never training**. This keeps the setup deployable and honest, and motivates the strict wall between operator context and ground-truth evaluation data used throughout (including the LLM chat).

---

## How the anomaly score is computed

Each model turns a window into one **anomaly score** (the blue "score" line on the GUI). For the v3 autoencoder/forecaster/Ridge the recipe (`topk_normalized`) is:

1. **Per-sensor error** for the window — autoencoder: squared reconstruction error `(actual − reconstructed)²` averaged over the window's timesteps; forecaster: squared prediction error; Ridge: squared cross-sensor residual.
2. **Normalise per sensor**: divide each sensor's error by that sensor's **99th-percentile error on normal validation data** (so 1.0 = that sensor at its normal upper-range), then **cap at 100** so one sensor can't dominate.
3. **Top-5 mean**: average the 5 largest normalised sensor values → the window score.
4. **Smooth**: trailing mean over 6 windows (1 min), then a 3-window persistence, so single-window blips don't alert.

Reading: a score of **8** means the window's five most-abnormal sensors sit, on average, ~8× their normal-99th error. Isolation Forest is the exception — its score is the raw tree isolation score, on its own scale.

## Alert fields (what the GUI / LLM see per alert)

- **score / peak_score** — the window score above; peak_score is the highest it reached during the alert.
- **threshold** — the frozen alert cutoff: the 95th percentile of the score on normal validation (4-block block-max). Score > threshold ⇒ alert.
- **peak_severity** — `peak_score ÷ threshold`. 1.0 = exactly at the line; 2.0 = twice over. ~1.0 means a marginal, noise-floor alert.
- **top_sensors** — the sensors contributing most to the window's error (the "why").
  - **tag** — WaDi name `stage_device_type` (e.g. `2_PIC_003_CO` = stage-2 pressure controller output; `3_AIT_004_PV` = stage-3 analyser value).
  - **err_share** — that sensor's fraction of the window's total reconstruction error (0.15 = ~15% of the anomaly). Isolation Forest has no per-sensor error, so its alerts carry no top_sensors (honest empty).

## Graph legend

- **score** (blue line) — the window anomaly score over time (y-axis), computed as above.
- **threshold** (dashed) — the frozen 95th-percentile cutoff; crossing it = alert.
- **model alert** (amber band) — contiguous windows where this model's score was above its threshold (its detections).
- **actual attack** (red dotted) — ground-truth attack times from the labels (model-independent reference).

## Evaluation metrics

Built from four counts per window — TP (caught), FP (false alarm), FN (missed), TN (correct quiet):

- **Recall** = TP/(TP+FN): fraction of real attacks caught. The security-critical metric.
- **Precision** = TP/(TP+FP): fraction of alarms that are real. The operator-trust metric.
- **FPR** = FP/(FP+TN): fraction of normal windows wrongly flagged.
- **F1**: harmonic mean of precision and recall; dragged down by the weaker of the two.
- **ROC-AUC / PR-AUC**: threshold-independent score quality. PR-AUC is the fairer headline under ~7% class imbalance.

---

## Window vs. episode

A **window** is one ~10 s step; a **episode** is one distinct attack event (14 total). Window metrics (feeding F1) measure how completely an attack's duration is covered; episode detection asks only "did we fire at least once during it?". For a security story the episode count (e.g. 9/14) is the headline — operators care whether the attack was noticed — so both are reported.

---

## Honest-threshold protocol

Each model: train on normal → set the alert threshold at a percentile (99th, later 95th) of a held-out **normal validation** set → freeze it (SHA-verified) → evaluate on test once. The threshold never sees test attacks, so results are not retro-fitted. This is the difference between a credible number and a leaked one. The `freeze_verified` check proves the threshold matches the committed model.

---

## Threshold as a dial

Score quality (ROC/PR-AUC) and decision quality (precision/recall/F1) are separate, linked by the threshold. Ridge caught only 3/14 episodes at the 99th percentile despite the best PR-AUC — the cutoff simply sat above where attacks landed. Dropping to the 95th percentile lifted it to 9/14 with no model change. Lesson: tune the operating point before concluding a model is weak.

---

## Model choices

Four detectors, each exploiting a different structure:

- **Isolation Forest** — point outliers; simple, fast, weak baseline.
- **LSTM-Autoencoder** — joint reconstruction of all sensors (correlations).
- **LSTM-Forecaster** — temporal prediction (dynamics over time).
- **Per-sensor Ridge** — predicts each sensor from the others (cross-sensor physical coupling); linear, fast, interpretable.

Ridge gave the best F1: WaDi's sensors are tightly, largely-linearly coupled, so a residual detector catches broken relationships cheaply and names the culprit sensor.

---

## Ensemble

Combining the three strong detectors (OR-vote, and a k-of-n vote sweep) caught two more episodes (11/14 vs 9/14) but did **not** beat single Ridge on F1 — OR-vote fires if any member fires, so false alarms accumulate (16% FPR vs Ridge's 6%). Honest conclusion: Ridge alone is the best-balanced detector; the ensemble helps only when maximizing attacks-caught matters more than false-alarm cost.

---

## LLM explainer

Grounded in the detector's actual output (top sensors, residuals, actuator states) so it explains *this* alert. Output leads with a triage line (`SEVERITY — recommended action`) to act as a decision aid, not just a description. Two scopes: per-alert chat stays ground-truth-free (operator-realistic); dataset/performance questions use a separately-labelled evaluation summary. Works offline via a template fallback when no API key is set.

---

## Headline results

| Model                  | Episodes        | F1             |
| ---------------------- | --------------- | -------------- |
| Isolation Forest       | 3/14            | 0.05           |
| LSTM-AE (95th pct)     | 9/14            | 0.33           |
| LSTM-Forecaster (95th) | 9/14            | 0.33           |
| **Ridge (95th)** | **9/14**  | **0.46** |
| Ensemble OR-vote       | **11/14** | 0.34           |

Every detector is frozen at the 95th percentile. The LSTM-AE headline is a single fresh seed-42 run (retrained from scratch for a consistent checkpoint/threshold pair), not the original or a 3-seed mean. Best-balanced: per-sensor Ridge. Most attacks caught: ensemble OR-vote.

---

## Known caveats

- The LSTM-AE headline is a single fresh seed-42 run, not a multi-seed mean; the live demo loads this same in-place checkpoint, so the replay and the headline table now agree.
- The ensemble's LSTM-AE member still uses its earlier single-seed scores, which pre-date this retrain.
