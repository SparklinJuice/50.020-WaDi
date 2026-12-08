# Per-sensor Ridge regression detector

A third detector next to the LSTM autoencoder (`../lstmae`) and the LSTM forecaster (`../lstmfc`).
Same data, same scoring and threshold rules, different model and different error. It is a
lightweight linear baseline: fast to fit, no neural network.

| | autoencoder (`lstmae`) | forecaster (`lstmfc`) | per-sensor Ridge (`sensorreg`) |
|---|---|---|---|
| Question it asks | "Can I rebuild this 200 s window?" | "Given the last 200 s, can I predict the next 10 s?" | "Can I predict each sensor from the other sensors at the same instant?" |
| Model | LSTM encoder -> latent -> LSTM decoder | stacked LSTM -> linear head | one `sklearn.linear_model.Ridge` per sensor |
| Window cut from the data | 20 steps | 21 steps (20 inputs + 1 target) | 20 steps |
| Per-sensor error | squared reconstruction error averaged over the window | squared next-step error (Brier for on/off) | squared contemporaneous residual averaged over the window |
| Good at | windows unlike normal operation | broken cause and effect over time | broken cross-sensor relations at a single instant |

## Method

For each of the 85 non-degenerate sensors `s` (degenerate sensors are already dropped in
preprocessing, so the frozen feature list is the non-degenerate set), a Ridge regressor predicts
`x[:, s]` from the other 84 sensors `x[:, != s]` **at the same timestep** — contemporaneous
cross-sensor prediction, with **no lagged history** in this first version (`v1`). The regressors are
fit on **train rows only** (normal data, unsupervised).

The anomaly signal for sensor `s` at a row is the squared residual `(actual_s - predicted_s)**2`
(squared, so the per-sensor error is non-negative and matches the autoencoder's error, which the
shared scoring stack asserts). A window's per-sensor error is the **mean of its 20 rows' squared
residuals**, producing the same `(n_windows, n_features)` array `lae.score_windows` consumes —
mirroring the autoencoder's `reconstruction_errors` (`sq.mean(dim=1)`).

## Residual -> window score (reused from `lstmae`, frozen v3 settings)

The window score is the `topk_normalized` score with the v3 settings (`score_topk=5`,
`score_norm_quantile=0.99`, `score_norm_floor=1e-3`, `score_cap=100`, `smooth_windows=6`,
`persist_windows=3`): each sensor's window error is divided by that sensor's 99th-percentile error on
the **val_early_stop** split (so every sensor is normalised to ~1 on normal data — this is the
per-sensor standardisation), clipped to 100, and the window score is the mean of the 5 largest
normalised sensor values, then a 6-window trailing mean and a 3-window trailing minimum
(persistence). This is the exact aggregation the other v3 models use, so the comparison is
apples-to-apples; no second ad-hoc standardisation is applied.

## Ridge alpha

Regularisation is selected **per sensor** from the grid `(0.1, 1.0, 10.0)` (default `1.0`) by lowest
mean squared residual on the normal **val_early_stop** rows — cheap and leakage-free, since that
split is normal-only. The chosen alpha per sensor is recorded in `config.json`.

## Threshold freeze (identical protocol)

Calibrate the threshold on the **val_threshold** split only, using the 99th percentile over 4
chronological blocks, taking the largest block threshold (`threshold_method="percentile"`,
`threshold_param=99.0`, `threshold_blocks=4`, `threshold_block_agg="max"`,
`val_early_stop_fraction=0.5`). `threshold.json` records a freeze block with the SHA-256 of
`model.joblib` and the feature-list hash; evaluation verifies both before any test data is read.

## What is shared (loaded from `lstmae/models/lstm_autoencoder.py` through `shared.py`, never copied)

Data splits and windowing, clipping (STEP 0), the top-k per-sensor score (STEP 1), block threshold
(STEP 3), smoothing and persistence (STEP 4), episodes, metrics, the score export and the SHA-256
freeze check. `get_experiment` starts from `lstm_ae_unsupervised_v3` and only changes the name and
the artifact folder, so all detectors always use the same settings and the same ~17.3k-window test
set.

## Files
| Path | Role |
|---|---|
| `shared.py` | the only bridge to `../lstmae` |
| `models/sensor_regressor.py` | `PerSensorRidge`, `get_experiment`, `window_residuals` |
| `train_sensor_regressor.py` | fit, then freeze the threshold on validation data only |
| `evaluate_sensor_regressor.py` | check the freeze, then score the test split |
| `tests/test_sensor_regressor.py` | unit tests (synthetic data) |
| `artifacts/sensorreg_unsupervised_v1/` | `config.json`, `model.joblib`, `threshold.json`, `val_scores.csv`, `test_scores.csv`, `evaluation.json`, `episodes.csv` |

## Run
```bash
cd sensorreg
python train_sensor_regressor.py    --experiment sensorreg_unsupervised_v1
python evaluate_sensor_regressor.py --experiment sensorreg_unsupervised_v1
python -m pytest tests
```

## Naming convention
`sensorreg_<unsupervised|attack_informed>_<v1|...>`; `v1` = contemporaneous, no lagged history.
Scripts: `<train|evaluate>_sensor_regressor.py`. Model file: `models/sensor_regressor.py`.
