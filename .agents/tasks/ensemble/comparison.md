# Ensemble vs single-model comparison

Three strong members combined (no retraining): per-sensor Ridge (`sensorreg`), LSTM autoencoder v3
(`lstmae`, single seed 42), LSTM forecaster v3 (`lstmfc`). The weak Isolation Forest baseline is
excluded. All numbers below are read from the real frozen `evaluation.json` files, not typed by hand.

## Alignment

Members are inner-joined on `timestamp` so they are scored on **identical windows**. The forecaster's
21-step window (vs 20 for the others) drops a few edge windows, so the aligned set is **17,261 test
windows** (vs 17,262 for the size-20 models) and 7,806 val windows. On 14 of those windows the
members' own labels disagree (the forecaster's longer window labels an attack's trailing-edge window
as attack); this is a benign window-size artifact, and the ensemble uses the size-20 label as the
shared ground truth so its numbers are directly comparable to the single-model rows. See
`ensemble/specs/ensemble.md`.

## Results (test split, frozen thresholds)

| model | windows | episodes | recall | precision | F1 | FPR | ROC-AUC | PR-AUC | alerts |
|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest (baseline, excluded) | — | 3/14 | — | — | — | — | — | — | — |
| LSTM-AE v3 (single seed 42) @99 | 17,262 | 2/14 | 0.100 | 0.434 | 0.163 | 0.010 | 0.703 | 0.264 | 295 |
| LSTM-Forecaster v3 @99 | 17,261 | 7/14 | 0.198 | 0.429 | 0.271 | 0.021 | 0.758 | 0.249 | 597 |
| **Ridge @95 (best single model)** | 17,262 | **9/14** | 0.532 | 0.400 | **0.457** | 0.064 | 0.757 | 0.390 | 1,698 |
| **ENSEMBLE OR-vote** | 17,261 | **10/14** | 0.574 | 0.354 | 0.438 | 0.084 | n/a | n/a | 2,068 |
| **ENSEMBLE weighted-avg @95** | 17,261 | **10/14** | 0.581 | 0.275 | 0.374 | 0.122 | 0.771 | 0.374 | 2,691 |

OR-vote has no single continuous ensemble score, so its ROC-AUC/PR-AUC are reported as `n/a` (null)
rather than fabricated. The weighted-average has a continuous score, so its ROC-AUC/PR-AUC are
reported normally (and its ROC-AUC 0.771 is the highest of any row — the combined score ranks
windows slightly better than any single model, even though the single frozen operating point is not
better on F1). For reference, the weighted-average frozen at the **99th** percentile instead gives
4/14 episodes, recall 0.085, precision 0.647, F1 0.150, FPR 0.004 (recorded in the JSON under
`reference_threshold_99`).

## Honest verdict

**Episodes caught — both ensembles win.** OR-vote and weighted-average each catch **10/14 episodes**,
one more than the best single model (Ridge@95 at 9/14), and well above LSTM-FC/LSTM-AE (7/14 and 2/14
single-seed). So the ensemble does improve attack detection at the episode level.

**F1 — neither ensemble beats Ridge@95.** Ridge@95 has the best F1 (0.457). OR-vote is close (0.438)
but lower; weighted-average is lower still (0.374). The extra episode is bought with more false
alarms: OR-vote raises FPR from 0.064 to 0.084 (1,335 vs 1,019 false-positive windows) and
weighted-average to 0.122 (1,950 false-positive windows). Window-level recall does rise (0.574 /
0.581 vs 0.532).

**Bottom line.** If the goal is *catching more distinct attacks*, the ensemble is a genuine
improvement: 10/14 vs 9/14, with OR-vote the cheaper of the two (FPR 0.084 vs 0.122) and the better
F1 of the two ensembles. If the goal is *best F1 at a low false-alarm rate*, the single Ridge@95
model is still the winner. OR-vote is the recommended ensemble: +1 episode over Ridge@95 at a modest
false-alarm increase, and F1 almost unchanged.

## Caveats

- **Single-seed AE.** The autoencoder member uses single-seed (seed 42) scores regenerated through
  the standard freeze pipeline, not the README's 3-seed-mean headline (7/14). At its frozen 99th-pct
  threshold the single-seed AE catches only 2/14 here, so it contributes little to OR-vote; most of
  the ensemble's recall comes from Ridge and the forecaster. A stronger (multi-seed-mean) AE member
  could raise the ensemble further.
- **Weight search is uninformative.** The validation freeze split is normal-only (no attack
  windows), so validation F1 is identically 0 for every weight and the light weight grid cannot
  discriminate. Equal weights (1/3 each) are used as the honest default. See `ensemble/specs/ensemble.md`.

## Reproduce

```
cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_or_vote
cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_weighted_avg
cd ensemble && ../.venv/bin/python -m pytest
```

The AE member's frozen scores are committed under `ensemble/inputs/lstmae_v3_seed42/`, so no retrain
is needed to rebuild.
