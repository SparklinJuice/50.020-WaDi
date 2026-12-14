# 50.020-WaDi

SUTD Final Group Project for Network Security — anomaly detection on the WaDi iTRUST dataset.

## Overview

We built an unsupervised attack detection pipeline for a water distribution testbed. Models are trained on normal operation only and scored against two days of labelled cyberattacks. A downstream LLM layer then translates alerts into plain-language explanations for a plant operator.

```
detector models → anomaly scores → threshold → alert → LLM explanation
```

## Setup

Requires Python 3.10+. Install all dependencies from the repo root:

```bash
pip install -r requirements.txt
```

PyTorch is included in `requirements.txt`. If you need a CUDA build instead of the default CPU one, install it separately first following the instructions at https://pytorch.org/get-started/locally/ before running the above.

## Dataset (WaDi A2)

The dataset is **not included** in this repository. It is owned and distributed by the iTrust Centre for Research in Cyber Security at SUTD; we did not create it.

- 16 days total: 14 days of normal operation and 2 days with 15 attack scenarios
- 123 sensors and actuators at 1 Hz
- Unstable readings from the original A1 dataset have been cleaned out
- 14 labelled attack episodes (A1–A14) in the test file

Request access and download from the iTRUST website: https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/wadi/

Once downloaded, place `WADI_14days_new.csv` and `WADI_attackdataLABLE.csv` into the `dataset/` folder (both are gitignored).

## Models

| Model                      | Description                                                                                                                                           |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Isolation Forest           | Baseline. Per-window summary statistics fed into a random forest of isolation trees.                                                                  |
| Stagewise Isolation Forest | One forest per sensor group (stages 1, 2, 2A/2B, 3, plant-wide); final score = max across groups.                                                     |
| LSTM-AE                    | Encoder-decoder LSTM trained to reconstruct normal windows. Score = reconstruction error (v3 with per-sensor normalisation, clipping, and smoothing). |
| LSTM Forecaster            | Stacked LSTM that predicts the next 10-second step. Score = prediction error using the same v3 stack.                                                 |
| Per-sensor Ridge           | One Ridge regression per sensor predicting from all others. Fast to train; exploits cross-sensor correlations.                                        |
| Ensemble                   | Combines Ridge, LSTM-AE v3 and Forecaster via OR-vote or weighted-average scoring.                                                                    |

## Results

Window-level metrics on the held-out test set (~17.3k windows). Thresholds are set from normal validation scores only. The four detectors (LSTM-AE, Forecaster, Ridge) and both ensembles are frozen at the **95th percentile**; the Isolation Forest baseline and stagewise forest use the **99th** — so recall and attacks-caught are not directly comparable across those two groups. AUROC and PR-AUC are threshold-free.

| Model                              | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1   | FPR   | Attacks caught |
| ---------------------------------- | --------- | ------- | ------ | --------- | ------ | ---- | ----- | -------------- |
| Isolation Forest (unsupervised)    | 99th      | 0.73    | 0.21   | 0.25      | 0.03   | 0.05 | 0.007 | 3/14           |
| Isolation Forest (attack-informed) | 99th      | 0.74    | 0.23   | 0.28      | 0.03   | 0.05 | 0.006 | 3/14           |
| Stagewise Forest (unsupervised)    | 99th      | 0.57    | 0.09   | 0.08      | 0.38   | 0.13 | 0.344 | 12/14          |
| Stagewise Forest (attack-informed) | 99th      | 0.74    | 0.21   | 0.37      | 0.10   | 0.16 | 0.014 | 10/14          |
| LSTM-AE v3 (committed run)         | 95th      | 0.70    | 0.26   | 0.30      | 0.36   | 0.33 | 0.066 | 9/14           |
| LSTM Forecaster v3                 | 95th      | 0.76    | 0.25   | 0.30      | 0.36   | 0.33 | 0.068 | 9/14           |
| Per-sensor Ridge                   | 95th      | 0.76    | 0.39   | 0.40      | 0.53   | 0.46 | 0.064 | 9/14           |
| Ensemble OR-vote                   | 95th      | —      | —     | 0.24      | 0.62   | 0.34 | 0.161 | 11/14          |
| Ensemble weighted average          | 95th      | 0.77    | 0.37   | 0.28      | 0.58   | 0.37 | 0.122 | 10/14          |

All four detectors and both ensembles share the 95th-percentile operating point, so recall, F1 and attacks-caught are directly comparable among them; the two forests sit at the 99th and are not. The threshold was a deliberate project-wide choice — see `DESIGN.md` ("Threshold as a dial") — so read AUROC/PR-AUC alongside the decision metrics. Ensemble OR-vote trades precision for coverage: it catches the most episodes (11/14) but its 16% false-positive rate is the highest in the table.

The stagewise unsupervised run has a 34% false-alarm rate because the faulty sensor `2B_AIT_002_PV` dominates the 2A/2B group. The attack-informed variant drops that sensor and is more usable.

## Repository layout

```
dataset/            raw iTRUST CSVs (gitignored)
data_exploration/   exploration.ipynb, project_overview.ipynb, feature config, sensor summary, attack catalogue
lstmae/             LSTM autoencoder — preprocess.py, train, evaluate, demo server, tests, specs, artifacts
lstmfc/             LSTM forecaster  — train, evaluate, tests, specs, artifacts
sensorreg/          Per-sensor Ridge — train, evaluate, tests, specs, artifacts
iforest/            Isolation Forest (baseline + stagewise) — scripts, tests, artifacts
ensemble/           Ensemble builder (OR-vote, weighted average) — build_ensemble.py, tests, artifacts
gui/                Desktop GUI and timeline replay — user-gui.py, replay.py, timeline.py, tests
```

Each module is run from inside its own folder. Run `python -m pytest -q` there to execute its tests.

## Quick start

```bash
# 1. preprocessing (run once; outputs go into lstmae/data/ and are shared by other models)
cd lstmae
python preprocess.py                       # attack-informed data (84 features)
python preprocess.py --mode unsupervised   # unsupervised data (85 features)

# 2. train and evaluate each model
python train_lstm_autoencoder.py    --experiment lstm_ae_unsupervised_v3
python evaluate_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3

cd ../lstmfc
python train_lstm_forecaster.py    --experiment lstm_fc_unsupervised_v3
python evaluate_lstm_forecaster.py --experiment lstm_fc_unsupervised_v3

cd ../sensorreg
python train_sensor_regressor.py    --experiment sensorreg_unsupervised_v1
python evaluate_sensor_regressor.py --experiment sensorreg_unsupervised_v1

cd ../iforest
python baseline_iforest.py  --experiment iforest_unsupervised
python iforest_stagewise.py --experiment iforest_unsupervised

cd ../ensemble
python build_ensemble.py --experiment ensemble_or_vote
python build_ensemble.py --experiment ensemble_weighted_avg
```

## Demo and GUI

Put `OPENROUTER_API_KEY` in `.env` at the repo root (optional — a canned template reply is used without it).

```bash
# terminal 1
# alert demo with seed-selectable LSTM-AE
cd lstmae
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1 uvicorn demo.server:app

# terminal 2
# desktop GUI (timeline, sensor graphs, chatbot)
python gui/user-gui.py
```

## Notes on reproducibility

- Deep model results vary by seed and hardware. The committed LSTM-AE v3 run caught 7/14 attacks; other seeds caught 2–4. Report a range, not a single number.
- The train/val/test split is strictly time-ordered; no shuffling. Thresholds are frozen on validation data before the test set is ever read.
- `2B_AIT_002_PV` is excluded in attack-informed experiments because it shows a persistent sensor fault from 15:49 on 10 Oct. That decision was made by looking at the attack file, so attack-informed results are slightly test-informed.
