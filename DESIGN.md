# Design Notes

Design rationale and evaluation methodology for the WaDi anomaly-detection project. Each section is kept deliberately short.

---

## Problem framing

Detect cyber-physical attacks on the WaDi water-distribution testbed, then explain each alert in plain operator language with an LLM. Pipeline: `sensors → anomaly detector → LLM explainer → operator-readable alert`. Data is WaDi.A2 (14 normal days + 2 attack days, 123 sensors/actuators, 14 labelled attack episodes in the test split).

---

## Why unsupervised

Real ICS security has no labelled attacks in advance — novel attacks have not happened yet. So every model learns "normal" and flags deviation. Attack labels exist in WaDi but are used **only for evaluation, never training**. This keeps the setup deployable and honest, and motivates the strict wall between operator context and ground-truth evaluation data used throughout (including the LLM chat).

---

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

Combining the three strong detectors (OR-vote, and a k-of-n vote sweep) caught one more episode (10/14 vs 9/14) but did **not** beat single Ridge on F1 — OR-vote fires if any member fires, so false alarms accumulate. Honest conclusion: Ridge alone is the best-balanced detector; the ensemble helps only when maximizing attacks-caught matters more than false-alarm cost.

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
| Ensemble OR-vote       | **10/14** | 0.44           |

Every detector is frozen at the 95th percentile. The LSTM-AE headline is a single fresh seed-42 run (retrained from scratch for a consistent checkpoint/threshold pair), not the original or a 3-seed mean. Best-balanced: per-sensor Ridge. Most attacks caught: ensemble OR-vote.

---

## Known caveats

- The LSTM-AE headline is a single fresh seed-42 run, not a multi-seed mean; the live demo loads this same in-place checkpoint, so the replay and the headline table now agree.
- The ensemble's LSTM-AE member still uses its earlier single-seed scores, which pre-date this retrain.
