# Ablation of the five v3 steps (unsupervised autoencoder, single seed 42)

## Training-side steps (each retrained with one step removed)

| variant                 |   roc_auc |   pr_auc |   precision |   recall |   false_alarm_rate | attacks_detected   |
|:------------------------|----------:|---------:|------------:|---------:|-------------------:|:-------------------|
| Full v3 (all steps)     |     0.723 |    0.302 |       0.461 |    0.292 |              0.027 | 7/14               |
| - STEP 0 clipping       |     0.645 |    0.331 |       0.088 |    0.679 |              0.562 | 12/14              |
| - STEP 2 binary heads   |     0.752 |    0.291 |       0.508 |    0.168 |              0.013 | 5/14               |
| - STEP 5 regularisation |     0.743 |    0.332 |       0.453 |    0.224 |              0.022 | 4/14               |

## Scoring-side steps (same frozen v3 weights, scoring changed)

| variant                                               |   roc_auc |   pr_auc |   precision |   recall |    f1 |   false_alarm_rate | attacks_detected   |
|:------------------------------------------------------|----------:|---------:|------------:|---------:|------:|-------------------:|:-------------------|
| v3: all steps (top-5, 4 blocks, smooth 6 + persist 3) |     0.723 |    0.302 |       0.461 |    0.292 | 0.357 |              0.027 | 7/14               |
| - STEP 1: mean over ALL sensors instead of top-5      |     0.703 |    0.334 |       0.398 |    0.302 | 0.343 |              0.036 | 7/14               |
| - STEP 3: one-slice threshold instead of 4 blocks     |     0.723 |    0.302 |       0.322 |    0.393 | 0.354 |              0.066 | 9/14               |
| - STEP 4: no smoothing, no persistence                |     0.727 |    0.294 |       0.448 |    0.273 | 0.339 |              0.027 | 8/14               |
| - STEP 4 (persistence only): smoothing kept           |     0.727 |    0.302 |       0.453 |    0.289 | 0.353 |              0.028 | 8/14               |
| sensitivity: top-1 sensor                             |     0.743 |    0.28  |       0.41  |    0.207 | 0.275 |              0.024 | 7/14               |
| sensitivity: top-3 sensors                            |     0.732 |    0.309 |       0.464 |    0.27  | 0.342 |              0.025 | 7/14               |
| sensitivity: top-10 sensors                           |     0.719 |    0.316 |       0.458 |    0.303 | 0.365 |              0.029 | 7/14               |
| + SUBSYSTEM score: worst plant stage, top-3 per stage |     0.68  |    0.239 |       0.61  |    0.124 | 0.206 |              0.006 | 3/14               |
| + SUBSYSTEM score: worst plant stage, top-1 per stage |     0.706 |    0.241 |       0.519 |    0.088 | 0.15  |              0.007 | 2/14               |
| + SUBSYSTEM score, no persistence                     |     0.683 |    0.23  |       0.532 |    0.092 | 0.156 |              0.006 | 2/14               |

Caveat: one seed per row. Differences of a few points in ROC-AUC or one or two attacks detected are within what a reseed can change; re-run with several seeds before claiming a step helps.
