# LSTM forecaster

A second detector next to the LSTM autoencoder (`../lstmae`). Same data, same scoring and threshold
rules, different model and different error.

| | autoencoder (`lstmae`) | forecaster (`lstmfc`) |
|---|---|---|
| Question it asks | "Can I rebuild this 200 s window?" | "Given the last 200 s, can I predict the next 10 s?" |
| Model | LSTM encoder -> 64-d latent -> LSTM decoder | stacked LSTM (128, 64) -> linear head |
| Window cut from the data | 20 steps | 21 steps (20 inputs + 1 target) |
| Per-sensor error | squared reconstruction error averaged over the window | squared error of the next step (Brier error for on/off sensors) |
| Good at | windows that look unlike normal operation | broken cause and effect (a valve opens, flow does not respond) |

## What is shared (loaded from `lstmae/models/lstm_autoencoder.py` through `shared.py`, never copied)
Data splits and windowing, clipping (STEP 0), binary detection (STEP 2), the top-k per-sensor score
(STEP 1), block threshold (STEP 3), smoothing and persistence (STEP 4), episodes, metrics, checkpoint
format and the SHA-256 freeze check. `get_experiment` starts from `lstm_ae_unsupervised_v3` and only
changes the name and the artifact folder, so both detectors always use the same settings.

## Files
| Path | Role |
|---|---|
| `shared.py` | the only bridge to `../lstmae` |
| `models/lstm_forecaster.py` | `LSTMForecaster`, `get_experiment`, `forecast_errors` |
| `train_lstm_forecaster.py` | train, then freeze the threshold on validation data only |
| `evaluate_lstm_forecaster.py` | check the freeze, then score the test split |
| `tests/test_lstm_forecaster.py` | unit tests (synthetic data) |
| `artifacts/lstm_fc_unsupervised_v3/` | `config.json`, `checkpoint.pt`, `threshold.json`, `training_history.json`, `val_scores.csv`, `test_scores.csv`, `evaluation.json`, `episodes.csv` |

## Run
```bash
cd lstmfc
python train_lstm_forecaster.py    --experiment lstm_fc_unsupervised_v3 --device mps   # cpu / mps / cuda
python evaluate_lstm_forecaster.py --experiment lstm_fc_unsupervised_v3
python -m pytest tests
```

## Naming convention
`lstm_<ae|fc>_<unsupervised|attack_informed>_<v1|v2|v3>`; `lstmae` -> autoencoder, `lstmfc` -> forecaster.
Scripts: `<train|evaluate>_lstm_<autoencoder|forecaster>.py`. Model files: `models/lstm_<autoencoder|forecaster>.py`.
