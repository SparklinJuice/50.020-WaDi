| variant                                               |   roc_auc |   pr_auc |   precision |   recall |    f1 |   false_alarm_rate |   alerts | attacks_detected   |   threshold |
|:------------------------------------------------------|----------:|---------:|------------:|---------:|------:|-------------------:|---------:|:-------------------|------------:|
| v3: all steps (top-5, 4 blocks, smooth 6 + persist 3) |     0.723 |    0.302 |       0.461 |    0.292 | 0.357 |              0.027 |      807 | 7/14               |      13.657 |
| - STEP 1: mean over ALL sensors instead of top-5      |     0.703 |    0.334 |       0.398 |    0.302 | 0.343 |              0.036 |      968 | 7/14               |       1.285 |
| - STEP 3: one-slice threshold instead of 4 blocks     |     0.723 |    0.302 |       0.322 |    0.393 | 0.354 |              0.066 |     1554 | 9/14               |       9.895 |
| - STEP 4: no smoothing, no persistence                |     0.727 |    0.294 |       0.448 |    0.273 | 0.339 |              0.027 |      777 | 8/14               |      14.881 |
| - STEP 4 (persistence only): smoothing kept           |     0.727 |    0.302 |       0.453 |    0.289 | 0.353 |              0.028 |      815 | 8/14               |      14.153 |
| sensitivity: top-1 sensor                             |     0.743 |    0.28  |       0.41  |    0.207 | 0.275 |              0.024 |      644 | 7/14               |      37.247 |
| sensitivity: top-3 sensors                            |     0.732 |    0.309 |       0.464 |    0.27  | 0.342 |              0.025 |      743 | 7/14               |      19.332 |
| sensitivity: top-10 sensors                           |     0.719 |    0.316 |       0.458 |    0.303 | 0.365 |              0.029 |      845 | 7/14               |       8.727 |
| + SUBSYSTEM score: worst plant stage, top-3 per stage |     0.68  |    0.239 |       0.61  |    0.124 | 0.206 |              0.006 |      259 | 3/14               |      14.952 |
| + SUBSYSTEM score: worst plant stage, top-1 per stage |     0.706 |    0.241 |       0.519 |    0.088 | 0.15  |              0.007 |      216 | 2/14               |      19.227 |
| + SUBSYSTEM score, no persistence                     |     0.683 |    0.23  |       0.532 |    0.092 | 0.156 |              0.006 |      220 | 2/14               |      16.388 |