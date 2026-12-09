# 50.020-WaDi
SUTD Final Group Project for Network Security on WaDi iTRUST dataset 

# Anomaly Detection for Attacks on Water Distribution System (WaDi) using Machine Learning Models (LSTM-AE, Isolation Forest)
    This project aims to build a system consisting of 
    1. a ML/DL model that detects anomalies in WaDi dataset 
    2. an LLM that inteprets anomaly outputs into operator language. 
   
            model -> LLM -> understandable context

### Unsupervised Machine Learning Models of Choice
1. #### Isolation Forest (Baseline)
    Lightweight ML model to detect anomalies or outliers in data

2. #### LSTM-AE (Long Short-Term Memory + AutoEncoder)
    DL (DeepLearning) model designed for sequential and time-series data


----- 

### Characteristics of dataset (WaDi.A2) 
1. 16 days of continuous operation: 14 under normal operation & 2 days with attack scenarios
2. Data from all the 123 sensors and actuators
3. Attack Scenarios: Derived from the attack models developed by iTRUST research team. The attack model considers the intent space of a CPS as an attack model. 15 attacks were launched during the 2 days.
4. Unstable readings from A1 dataset have been cleaned 
 

For more information/download dataset : https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/wadi/

## To Run 
> Note: Please request to download dataset from iTRUST website, and put A2 dataset into this folder to run notebooks.  
> > File Name: [**WADI.A2_19 Nov 2019**]
> 
> Place 'WADI_14days_new.csv' and 'WADI_attackdataLABLE.csv' into 'dataset' folder. These two files have been .gitignore -d

## Repository layout
- `dataset/` – raw iTRUST CSVs (gitignored)
- `data_exploration/` – `exploration.ipynb` (run from this folder) and its outputs: feature config, sensor summary, attack catalogue/descriptions
- `lstmae/` – preprocessing, LSTM-AE model, train/evaluate/UI-export scripts, tests, specs, artifacts. Run from inside `lstmae/`, e.g. `python preprocess.py`, `python train_lstm_autoencoder.py`, `python -m pytest`
- `iforest/` – Isolation Forest baseline and stagewise scripts, tests, artifacts. Run from inside `iforest/`, e.g. `python baseline_iforest.py`, `python -m pytest`
- `lstmfc/` – LSTM forecaster model, train/evaluate scripts, tests, specs, artifacts. Run from inside `lstmfc/`, e.g. `python train_lstm_forecaster.py`, `python -m pytest`

## Results

Window-level metrics on the held-out test set (~17.3k windows, unsupervised). Thresholds are frozen on
normal validation scores only: the Ridge and LSTM-Forecaster detectors at the 95th percentile (see
`sensorreg/` and `lstmfc/`), the rest at the 99th:

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| Isolation Forest (baseline) | 0.73 | 0.21 | 0.24 | 0.03 | 0.05 | 0.01 |
| LSTM-AE (v3, 3-seed mean) | 0.74 | 0.34 | 0.61 | 0.19 | 0.27 | 0.01 |
| LSTM-Forecaster (95th pct) | 0.76 | 0.25 | 0.30 | 0.36 | 0.33 | 0.07 |
| Per-sensor Ridge (95th pct) | 0.76 | 0.39 | 0.40 | 0.53 | 0.46 | 0.06 |

Every model beats the Isolation Forest baseline, which barely fires (recall 0.03). LSTM-AE keeps the
best precision; the forecaster and Ridge tie for the best ranking (ROC-AUC 0.76). Thresholded at the
95th percentile the Ridge detector leads on recall and F1, catching 9 of 14 attack episodes at a 0.06
false-positive rate; the forecaster, re-frozen the same way, now catches 9 of 14 too (up from 7) at a
comparable 0.07 FPR. The 99th percentile was far too conservative for both.

### Isolation Forest baseline outputs

`iforest/baseline_iforest.py` writes one row per window to `iforest/artifacts/iforest_*/val_scores.csv`
and `test_scores.csv`, with columns `timestamp,label,score,segment_id`. Isolation Forest
does not reconstruct features, so these files intentionally have no `err_<feature>`
columns; the existing UI continues to use the LSTM-AE exports.
