# Ensemble anomaly detector (3 members)

Combine the project's three strong detectors into one detector, to try to catch more attacks than
any single model. The weak Isolation Forest baseline is **not** a member.

| member | folder | question it asks | window | frozen threshold used by the ensemble |
|---|---|---|---|---|
| per-sensor Ridge | `../sensorreg` | "Can I predict each sensor from the others at this instant?" | 20 | 95th pct, 4-block block-max |
| LSTM autoencoder v3 | `../lstmae` | "Can I rebuild this 200 s window?" | 20 | 99th pct, 4-block block-max |
| LSTM forecaster v3 | `../lstmfc` | "Given the last 200 s, can I predict the next 10 s?" | 21 | 99th pct, 4-block block-max |

Nothing is retrained. Each member has already been trained, frozen and evaluated, and writes a
per-window score CSV (`timestamp,label,score,err_*`) for the normal-validation split and the test
split. The ensemble reads those frozen CSVs and combines the single `score` column.

## Why inner-joining on timestamp is valid (split comparability)

`sensorreg` and `lstmfc` both build their experiment from
`lae.get_experiment("lstm_ae_unsupervised_v3")` and replace only the experiment name and artifact
directory. So all three members share the **same** preprocessed splits, the **same** normal
`val_threshold` freeze sub-split and the **same** test window. The splits are directly comparable.

The only difference is window size: `sensorreg` and `lstmae` cut 20-step windows; `lstmfc` cuts
21-step windows (20 inputs + 1 target). The extra step shifts the forecaster's first window-end per
contiguous segment by one step, so its CSVs have a few fewer rows (test: 17,261 vs 17,262; val:
7,806 vs 7,808). Inner-joining on `timestamp` compares all three members on **identical** windows
and drops exactly those few edge windows. The aligned test set has **17,261 windows**; the aligned
val set has **7,806 windows**. These counts are recorded in each `evaluation.json` under
`aligned_windows` / `alignment`.

### Label disagreement at attack edges (14 windows, benign)

On 14 of the 17,261 aligned test windows the members' own labels disagree: `lstmfc` labels the
window right after an attack ends as attack while `sensorreg`/`lstmae` label it normal. This is a
pure window-size artifact — the 21-step window reaches back one extra step and still overlaps the
attack's final rows, whereas the 20-step window does not. It is not a split mismatch. The ensemble
uses the **size-20 convention as the shared ground-truth label** (sensorreg and lstmae agree on
every row), so its numbers are directly comparable to the project's single-model rows, which are all
reported on size-20 labels. `align_by_timestamp` raises if the two size-20 members ever disagree
with each other (that would be a real bug) and records the benign count in `alignment.label_disagreements`.

## Strategy A — OR-vote (maximises recall)

A window is flagged if **any** member's score meets its own already-frozen threshold:
`flag = (score_sensorreg >= t_sensorreg) OR (score_lstmae >= t_lstmae) OR (score_lstmfc >= t_lstmfc)`.
No new threshold is frozen — each member's frozen threshold is used as-is. There is **no single
continuous ensemble score**, so `roc_auc` and `pr_auc` are reported as `null` (with a note) rather
than fabricated; precision/recall/F1/FPR/tp/fp/fn/tn come directly from the OR prediction, and
episodes from `lae.evaluate_episodes`.

## Strategy B — weighted score-average (targets best F1)

1. **Standardise** each member's score with a z-score, where the mean/std are fit on the **normal
   validation rows only** (`label == 0` in the aligned val frame). Fitting on normal rows only keeps
   the standardisation independent of attack behaviour and free of any test leakage. A degenerate
   zero-std member falls back to std = 1.
2. **Combine** the per-member z-scores into one continuous ensemble score as a weighted mean (weights
   normalised to sum to 1, so the combined score keeps the z-score scale).
3. **Weights.** Equal weights (1/3 each) are the default. A light grid (0.5/1.0/2.0 per member) is
   searched, scored by **validation F1 only** — never test. **Known limitation:** the validation
   freeze split is normal-only (no attack windows), so validation F1 is identically 0 for every
   weight and the search cannot discriminate; equal weights are therefore selected and are the honest
   default. The grid is kept in the code so a future attack-bearing validation split would make the
   search meaningful.
4. **Freeze one ensemble threshold** on the **normal validation combined score** at the 95th
   percentile with 4-block block-max (`lae.calibrate_threshold_blocks(val_normal, 4, "percentile",
   95.0, "max")`) — the project's chosen operating point, matching sensorreg@95. The 99th-percentile
   threshold and its metrics are also recorded under `reference_threshold_99`.
5. Because this strategy has a continuous score, `roc_auc` and `pr_auc` are reported normally via
   `lae.window_metrics`.

## Freeze protocol (honest, validation-only)

All thresholds are frozen on the normal validation split; test labels are used only to compute
metrics after the freeze.

- OR-vote: each member's threshold was frozen by that member's own pipeline on its normal val split.
- Weighted-average: one ensemble threshold frozen on the aligned normal-val combined score (95th pct,
  4-block block-max; 99th recorded for reference).

## Single-seed AE caveat (important)

The LSTM-AE member uses **single-seed (seed 42)** scores, regenerated through the standard
train -> freeze -> evaluate path, **not** the README's 3-seed-mean headline. Its standalone metrics
therefore differ from the LSTM-AE v3 README row (single-seed seed-42 at its frozen 99th-pct
threshold catches 2/14 episodes here, vs the 3-seed-mean headline of 7/14). The ensemble is a new
experiment with its own honest numbers and need not match the headline cell.

## Reproducibility inputs

The live `lstmae/artifacts/lstm_ae_*/*.csv` files are gitignored, so the regenerated AE scores are
copied into `../ensemble/inputs/lstmae_v3_seed42/{val_scores.csv,test_scores.csv,threshold.json}` and
committed there. The ensemble rebuilds from those committed inputs **without** another AE retrain.
`sensorreg` and `lstmfc` read their score CSVs in place (lstmfc's `test_scores.csv` is not gitignored;
sensorreg's two CSVs are present). See `../inputs/README.md` for provenance.

## Outputs

`artifacts/<experiment>/evaluation.json` (+ `episodes.csv`) for `ensemble_or_vote` and
`ensemble_weighted_avg`. The `window_metrics` block uses the exact same key set as the member models
(`windows, attack_windows, normal_windows, roc_auc, pr_auc, precision, recall, attack_window_recall,
f1, false_positive_rate, alert_count, tp, fp, fn, tn, point_adjust`) plus the `episodes` block
(`labelled_episodes, detected, detection_rate, mean/median_detection_delay_s`).
