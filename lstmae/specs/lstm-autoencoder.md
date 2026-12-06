# LSTM-Autoencoder Specification

## Objective

Implement two LSTM-AE experiments:

- **Model 1 - fully unsupervised:** the primary baseline. It may use only normal operation data for preprocessing decisions, model fitting, early stopping, threshold calibration, and feature selection.
- **Model 2 - attack-informed comparison:** an optional later model that may use the EDA decisions and explicit rule derived from attack data.

The model must:

- learn temporal patterns only from normal training data;
- use normal validation data to stop training and calibrate its threshold;
- preserve test attacks and test normal rows as unseen final evaluation data;
- emit a window score and per-feature reconstruction errors for operator interpretation.

The implementation should reuse the repository preprocessing interface and must not reimplement raw CSV loading, resampling, feature selection, or window construction in model code. Extending `preprocess.py` with an experiment mode (see "Repository inputs") is the sanctioned way to produce Model 1's normal-only data.

For the two-model comparison, the shared naming convention must be:

- `lstm_ae_unsupervised`
- `lstm_ae_attack_informed`

## Scope

### In scope

- model implementation;
- training and early stopping;
- reconstruction score calculation;
- validation-only threshold calibration;
- test-window and attack-episode evaluation;
- score and metadata export;
- focused unit tests.

### Out of scope

- synthetic anomaly generation;
- Isolation Forest implementation;
- LLM explanation generation;
- changing the existing preprocessing dataset splits;
- tuning either model against test labels.

## Repository inputs

Each model loads its own preprocessed splits and scaler. The two models must not share a scaler or parquet files.

| | Model 1 (`lstm_ae_unsupervised`) | Model 2 (`lstm_ae_attack_informed`) |
|---|---|---|
| Producer | `preprocess(mode="unsupervised")` | `preprocess()` (current default) |
| Splits | `data/processed/unsupervised/{train,val,test}.parquet` | `data/processed/{train,val,test}.parquet` |
| Scaler | `artifacts/lstm_ae_unsupervised/scaler.joblib` | `artifacts/scaler.joblib` |
| Feature list | `artifacts/lstm_ae_unsupervised/feature_names.json` | `artifacts/feature_names.json` |

The existing `data/processed/*.parquet` and `artifacts/scaler.joblib` cannot serve Model 1: the force-dropped columns are already removed from the parquet files and the scaler was fit without them, so they cannot be recovered or refit from those outputs.

`preprocess(mode="unsupervised")` must:

- write to the Model 1 paths above and never overwrite the default outputs;
- skip `FORCE_DROP_AFTER_SPLIT` entirely and apply only the train-only degeneracy scan (see "Strictly unsupervised feature selection");
- not read `constant_normal_but_attacked`, `high_drift_sensors`, `correlated_groups`, or `pca_components_95` from `wadi_feature_config.json`;
- not write `rule_sensors.json` or `dropped_after_split.json` into the Model 1 directory; it writes `artifacts/lstm_ae_unsupervised/dropped_degenerate.json` instead, containing only train-statistic reasons;
- write the frozen feature list and scaler before the test split's labels are read by any Model 1 code.

Model 1 may read only these structural keys of `wadi_feature_config.json`: `features`, `continuous`, `discrete`, `totalisers_use_diff_or_drop`, `dropped_all_nan`, `dropped_constant_normal`. Before relying on them, confirm that each was computed from the raw normal file alone (column semantics or normal-data statistics). If any was computed using the attack file, the unsupervised mode must recompute it from normal data.

Before the freeze, Model 1 must not read or apply:

- `artifacts/rule_sensors.json`;
- any `wadi_feature_config.json` key other than the structural keys listed above;
- `wadi_attack_catalogue.csv`;
- `wadi_sensor_summary_v2.csv`;
- `KS_attack`;
- `KS_drift`;
- `attack_minus_drift`;
- any attack-derived feature ranking or drop reason;
- test-derived feature drops stored in `artifacts/dropped_after_split.json`.

After the freeze, Model 1's evaluation code may read `wadi_attack_catalogue.csv` for episode matching and reporting only (see "Episode-level evaluation"). Tests may read `artifacts/dropped_after_split.json` to assert that its test-derived entries are absent from the Model 1 drop list.

Model 1 must use a normal-only feature list saved as `artifacts/lstm_ae_unsupervised/feature_names.json`. Model 2 uses `artifacts/feature_names.json`, because the existing preprocessing artifacts are attack-informed.

Feature counts and names must be obtained dynamically. No feature count or sensor name may be hardcoded in model, training, or evaluation code.

The existing artifact feature list was partially produced using attack-file decisions. `FORCE_DROP_AFTER_SPLIT` in `preprocess.py` contains:

- `2B_AIT_002_PV`: dropped after inspecting the attack file. This is test-derived and must not be applied to Model 1.
- `3_AIT_001_PV`: listed with a reason that cites val and `KS_attack`. It is continuous with 3 unique train values and raw train std ~3e-6, so the train-only degeneracy scan drops it independently. Model 1 drops it via that scan, with a train-statistic reason only.

Therefore, Model 1 must create a separate normal-only feature list before loading test labels.

### Strictly unsupervised feature selection

Model 1 preprocessing decisions must be based only on normal data:

1. Start from columns shared by the raw normal and attack files, intersecting header names only. The attack file's values must not be read for this step (no NaN checks, dtype inference, or statistics on attack rows).
2. Drop columns that are all-NaN or constant in the normal file. These checks use normal-file values only.
3. Build the train/validation split chronologically.
4. Fit scaling on train normal data only.
5. Remove a feature only if its train normal statistics are degenerate:
   - continuous: `<= 5` unique train values, or raw train std `< 1e-4`;
   - discrete: never dropped; a single unique train value or raw train std `< 1e-4` is reported only, because `StandardScaler` uses scale 1 for zero-variance columns, so they cannot explode.
   These rules are the existing train-only scan in `preprocess.py` (`scan_degenerate_features`); the two must not diverge.
6. Use train and validation normal data only to decide whether to retain a feature.
7. Freeze the resulting feature list before loading or inspecting test attack labels.

Discrete actuators that are rare-state in train (for example, a valve open in a small fraction of rows) get a small σ, so one normal switch can produce a large z-score and a `1/σ²`-scaled squared error. Version 1 keeps `StandardScaler` for all features so the two models stay comparable. Instead, record in `config.json` every retained discrete feature with train std `< 0.05` and its std. Changing the scaling of discrete features (for example, leaving 0/1 actuators unscaled) is a candidate for a later version. It must be decided on normal-data evidence only.

Model 1 must retain `2B_AIT_002_PV` unless the train-only degeneracy scan drops it.

Model 1 must not include:

- `constant_normal_but_attacked` rule sensors;
- any feature selected by `KS_attack`;
- any feature selected or removed using test-window reconstruction;
- any feature selected from `wadi_attack_catalogue.csv`;
- any threshold, feature, or architecture choice selected by test ROC-AUC or PR-AUC.

High-`KS_drift` sensors may only be discussed or tested later as normal-data robustness analysis. They must not be used to change Model 1 because attack-file drift was observed.

### Model 2: attack-informed comparison

Model 2 is explicitly not the primary unsupervised baseline. It may reuse attack-derived decisions, including:

- `wadi_feature_config.json`;
- `wadi_attack_catalogue.csv`;
- attack-aware constant/rule sensors;
- test-derived post-split drops;
- EDA-selected PCA or correlation groups;
- `KS_attack` and `KS_drift` feature guidance.

Model 2 must remain clearly labelled as attack-informed and must not be reported as fully unsupervised.

The current processed interface is documented in `DATA_INTERFACE.md`.

## Data and windowing

Use `preprocess.make_windows()` with the following defaults:

- `size=20`
- `stride=1`
- segment boundaries preserved
- window label equal to `1` if any 10-second row in the window is labelled as attack
- window timestamp equal to the final timestamp in the window

The current data layout produces windows shaped as:

```text
(number_of_windows, 20, number_of_features)
```

Training, validation, and test windows must be created independently. The implementation must verify that:

- feature columns in each split match the experiment's frozen feature list (`artifacts/lstm_ae_unsupervised/feature_names.json` for Model 1, `artifacts/feature_names.json` for Model 2), in the same order;
- no window crosses a `segment_id` boundary;
- timestamps and labels are finite and valid;
- test windows do not influence model weights or the threshold.

The model must use train-only normal windows for fitting. Validation must contain normal data only. Test may contain normal rows and attack-labelled rows.

### Validation sub-splits

Early stopping and threshold calibration must use disjoint normal data, because choosing a checkpoint on the same windows used for the percentile lowers the threshold.

Split the validation rows chronologically:

- `val_early_stop`: the first 70% of validation rows;
- buffer: at least `size - 1` (19) rows after `val_early_stop`, discarded so that no row belongs to windows in both parts;
- `val_threshold`: the remaining rows.

If a `segment_id` boundary falls within 5% of the 70% point, split at that boundary. No row buffer is needed there, because `make_windows()` never builds windows across segments. When splitting mid-segment, discard `size - 1` rows between the two parts. Window each part independently with `make_windows()`, after dropping segments shorter than `size`. Persist the split timestamps and window counts in `threshold.json`. Fail explicitly if either part has no usable windows.

The window size stays at `size=20` (200 s) for version 1. A longer window (for example `size=60`, 10 minutes, for slow tank or dosing attacks) may be run as a separate, labelled ablation. A window-size choice for Model 1 must not be selected using test results.

For Model 1, test labels must remain isolated until all of the following are frozen:

- feature list;
- scaler;
- model architecture;
- model weights;
- early-stopping result;
- threshold;
- threshold export;
- score aggregation method.

After those objects are frozen, test labels may be loaded only for final evaluation. Test data must not be used to modify the model or threshold.

## Model architecture

Use PyTorch as the first implementation framework.

Initial default architecture:

```text
Input: (20, number_of_features)
Encoder LSTM: 128 hidden units
Encoder LSTM: 64 hidden units
Latent: 64 dimensions
Decoder LSTM: 64 hidden units
Decoder LSTM: 128 hidden units
Time-distributed output: number_of_features
```

Recommended implementation details:

- take the final hidden state of the second encoder LSTM and apply `nn.Linear(64, latent_dim)` to produce the latent vector;
- repeat the latent vector across 20 timesteps and feed it as the decoder's input sequence; decoder hidden and cell states start at zero;
- return a reconstruction with shape `(batch, 20, number_of_features)`;
- apply one time-distributed linear projection, `nn.Linear(128, number_of_features)`, to every one of the 20 decoder timesteps (not only the final step);
- use dropout of `0.1` between recurrent layers, as explicit `nn.Dropout` modules (the `dropout=` argument of a single-layer `nn.LSTM` has no effect);
- expose hidden sizes and latent size as constructor parameters.

For the first implementation, the decoder must reconstruct the full 20-step input sequence. Sequence reversal is not required.

## Training

### Optimizer and loss

Initial training settings:

- optimizer: Adam;
- learning rate: `1e-3`;
- batch size: `128`;
- maximum epochs: `100`;
- early-stopping patience: `10`;
- gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` after every backward pass;
- learning-rate scheduler: `ReduceLROnPlateau` on `val_early_stop` loss, `factor=0.5`, `patience=5` (must be smaller than the early-stopping patience);
- loss: mean squared reconstruction error.

Loss definition:

```text
elementwise_error = (X - reconstruction)^2
loss = elementwise_error.mean()
```

The loss must not use `label` or test data.

### Training loop

1. Load and window the train split, and the `val_early_stop` and `val_threshold` sub-splits.
2. Verify all window tensors use the experiment's frozen feature list.
3. Create batched loaders for train and `val_early_stop`.
4. Train only on train windows.
5. Calculate `val_early_stop` reconstruction loss after every epoch.
6. Save a checkpoint only when `val_early_stop` loss improves.
7. Restore the best checkpoint at the end of training.
8. Stop after `10` epochs without `val_early_stop` loss improvement.

`val_threshold` must not be scored until training has finished and the best checkpoint is restored.

Data shuffle is allowed inside the training loader only. Validation and test windows must retain timestamp order.

Set `random`, `numpy`, and `torch` seeds from `config.json`. Record the training device (CPU, MPS, or CUDA) in `config.json`.

## Reconstruction scores

For each window `X` and reconstruction `R`:

```text
window_error = mean((X - R)^2)
```

Compute and retain:

- `score`: mean reconstruction error across all timesteps and features;
- `feature_errors`: mean reconstruction error per feature across the window;
- `timestamp`: window-end timestamp;
- `label`: window label;
- `last_step_error`: optional mean error at the final timestep;
- `max_feature_error`: optional maximum per-feature error;
- `max_timestep_error`: optional maximum error across timestep averages.

The `score` field in exported scores must use `window_error` for the first implementation.

For a window with feature `i`:

```text
feature_error_i = mean((X[:, :, i] - R[:, :, i])^2)
```

The per-feature errors are an operator explanation input and are not involved in threshold calibration.

## Threshold calibration

The threshold must be selected only from `val_threshold` window scores. Windows from `val_early_stop` must not be used.

This selection is separate from test attack labels and must happen before test-window evaluation.

The first implementation must use the 99th percentile:

```text
threshold = percentile(val_threshold_scores, 99)
```

The implementation should support threshold methods through configuration, including:

```text
percentile
mean_plus_std
median_plus_mad
```

The first implementation only enables `percentile` by default.

Threshold metadata must be persisted and include:

- threshold method;
- percentile or formula parameters;
- validation score count;
- validation score mean;
- validation score standard deviation;
- validation score median;
- validation score MAD;
- selected threshold;
- window size;
- window stride;
- feature count;
- `val_early_stop` and `val_threshold` timestamp ranges and window counts;
- SHA-256 of `checkpoint.pt` and of the frozen feature list, so the freeze can be verified.

Test labels must not be used to choose, tune, or adjust the threshold.

## Evaluation

Evaluate test windows using the calibrated threshold:

```text
predicted_label = score >= threshold
```

Before test evaluation, persist and freeze the threshold and model checkpoint. Test labels must be used only to calculate and report metrics after this freeze.

For Model 1, an evaluation report must distinguish:

- results on attack-labelled windows;
- results on test normal rows/windows;
- episode-level detection;
- any discussion of `KS_attack`, `KS_drift`, or catalogue sensors.

Post-hoc `KS_attack`, catalogue, or reconstruction-error analysis must not feed back into Model 1 feature selection, scaling, score aggregation, or thresholding.

Expected effect: Model 1 retains `2B_AIT_002_PV`, which sits far above its normal range for roughly the second half of the test file. It will likely dominate the mean-MSE score there, inflating alerts on test normal rows and recall for later episodes. The report must show this honestly, for example with per-feature error attribution and metrics with and without the affected period. It must not be "fixed" after seeing test results. Any robust score (such as clipping per-feature error) must be specified and justified on normal data before the freeze.

Window-level metrics use no point-adjust. If point-adjusted metrics are also reported, label them separately.

Report:

- ROC-AUC;
- PR-AUC;
- precision;
- recall;
- F1;
- false-positive rate;
- alert count;
- attack-window recall;
- detection delay;
- episode-level detection rate.

### Episode-level evaluation

Group contiguous labelled attack windows into episodes.

For each episode:

- an episode is detected if at least one overlapping window has `predicted_label=1`;
- detection delay is the time from the first attack window timestamp to the first alerted window timestamp;
- an episode is missed if no overlapping window is above the threshold;
- detection delay is reported as missing (not zero) for missed episodes and excluded from mean delay;
- attack-labelled rows lost when short test segments are dropped must be counted and reported per episode.

The implementation must report all 14 catalogue episodes as separate entries or explicitly explain why a label run differs from the catalogue.

It must not silently merge or reconcile catalogue attack counts and observed labelled runs.

## Score export

Write model score CSV files using this layout:

```text
timestamp,label,score,err_<feature1>,err_<feature2>,...
```

Definitions:

- `timestamp`: window-end timestamp;
- `label`: window label;
- `score`: mean reconstruction error;
- `err_<feature>`: reconstruction error for that feature.

Initial exports:

```text
artifacts/lstm_ae_unsupervised/val_scores.csv      # val_threshold windows only
artifacts/lstm_ae_unsupervised/test_scores.csv
```

Export columns in the order of the experiment's frozen feature list.
Model 2 exports must use the `artifacts/lstm_ae_attack_informed/` prefix.

## Persistent artefacts

The implementation must create:

```text
artifacts/lstm_ae_unsupervised/config.json
artifacts/lstm_ae_unsupervised/scaler.joblib
artifacts/lstm_ae_unsupervised/dropped_degenerate.json
artifacts/lstm_ae_unsupervised/checkpoint.pt
artifacts/lstm_ae_unsupervised/threshold.json
artifacts/lstm_ae_unsupervised/training_history.json
artifacts/lstm_ae_unsupervised/feature_names.json
artifacts/lstm_ae_unsupervised/val_scores.csv
artifacts/lstm_ae_unsupervised/test_scores.csv
```

Model 2 should use the corresponding `artifacts/lstm_ae_attack_informed/` directory.

### `config.json`

Store:

- framework;
- seed;
- window size;
- window stride;
- feature count;
- feature names;
- encoder and decoder dimensions;
- latent dimension;
- dropout;
- learning rate;
- learning-rate scheduler and its parameters;
- gradient-clipping max norm;
- training device;
- retained discrete features with train std `< 0.05`, with their std;
- batch size;
- maximum epochs;
- early-stopping patience;
- threshold method;
- threshold parameter;
- loss type.

### `training_history.json`

Store epoch-level:

- train loss;
- validation loss;
- learning rate;
- whether the checkpoint was updated;
- epoch duration and cumulative elapsed time, in seconds.

### `checkpoint.pt`

Store:

- model state dictionary;
- optimizer state dictionary;
- best validation loss;
- completed epoch;
- configuration;
- feature names.

The implementation must also support loading a checkpoint for resuming training or producing scores.

Resuming training invalidates the freeze. Before the first resumed epoch, delete `threshold.json`, `val_scores.csv`, and `test_scores.csv` from the experiment directory. Before using `threshold.json`, evaluation must recompute the SHA-256 of `checkpoint.pt` and of the feature list and fail on any mismatch. Stale threshold files are not trusted just because they exist.

## Version 2: robust score and longer training

Version 1 results remain the primary reported results. Version 2 was specified after the version 1 test results were seen. They showed one faulty sensor (`2B_AIT_002_PV`) dominating Model 1's mean-MSE score, and Model 2 stopped by the 100-epoch cap while still improving. The report must disclose this motivation. Every version 2 setting below was fixed before any version 2 run. Version 2 is run once per model and reported whatever the outcome; its settings must not be adjusted using test results.

Experiments:

- `lstm_ae_unsupervised_v2`: same data, scaler and feature list as `lstm_ae_unsupervised`;
- `lstm_ae_attack_informed_v2`: same data, scaler and feature list as `lstm_ae_attack_informed`.

Changes from version 1 (everything else unchanged, including early-stopping patience `10`):

1. `max_epochs = 200`. Both models are retrained from scratch.
2. Score: normalised, clipped feature mean. With `e[w, i]` the per-feature reconstruction error of window `w`:

   ```text
   m[i]     = max(median over val_early_stop windows of e[w, i], 1e-8)
   z[w, i]  = min(e[w, i] / m[i], 100)
   score[w] = mean over features i of z[w, i]
   threshold = percentile(score over val_threshold windows, 99)
   ```

   `m` is computed from `val_early_stop` after the best checkpoint is restored, so it does not reuse the threshold-calibration windows. The floor `1e-8` prevents division by zero for features with zero median error. The cap `100` bounds any single feature's contribution to `100 / number_of_features`.

Exports keep the version 1 layout. `err_<feature>` columns are the raw, unnormalised, unclipped feature errors, for operator interpretation. `score` is the version 2 score. `threshold.json` stores the score method, `m` per feature in frozen-list order, the floor, and the cap, so the score can be recomputed from the exported errors.

For attribution, version 2 evaluation also reports mean-MSE metrics on the same version 2 checkpoint, with a mean-MSE threshold calibrated on `val_threshold` alone. That separates the effect of longer training from the effect of the new score.

Version 2 outputs go to `artifacts/<experiment>_v2/`. Version 1 artefacts must not be modified.

## Output structure

Recommended source layout:

```text
models/
  __init__.py
  lstm_autoencoder.py
train_lstm_autoencoder.py
evaluate_lstm_autoencoder.py
artifacts/lstm_ae_unsupervised/
artifacts/lstm_ae_attack_informed/
tests/
  test_lstm_autoencoder.py
```

If training and evaluation are combined for the first implementation, the entry point may remain one script. The model and reconstruction functions should still be reusable and directly testable.

## Tests

Add focused tests using small synthetic tensors and, where available, processed real data.

Required tests:

- model output shape equals `(batch, 20, number_of_features)`;
- reconstruction error is finite and non-negative;
- feature error vector preserves feature order;
- mean window score is consistent with exported feature errors;
- windowing does not cross `segment_id` boundaries;
- threshold uses `val_threshold` scores only, and `val_early_stop` and `val_threshold` share no rows;
- `preprocess(mode="unsupervised")` does not modify the default `data/processed/` or `artifacts/` outputs;
- test labels do not affect checkpoint or threshold selection;
- score CSV columns match the experiment's frozen feature list;
- score CSV is finite and timestamp-ordered;
- checkpoint loading restores model weights;
- resuming training removes `threshold.json`, and evaluation rejects a `threshold.json` whose checkpoint hash does not match;
- missing or mismatched feature columns fail explicitly;
- Model 1 does not read attack-derived rule or feature files before the freeze;
- Model 1's frozen feature list and scaler are identical when the attack file's label column is replaced with all zeros;
- test-derived feature drops are absent from the Model 1 feature list;
- checkpoint metadata identifies `lstm_ae_unsupervised` or `lstm_ae_attack_informed`;
- contiguous attack episodes are counted correctly;
- 14 catalogue attacks are reported by catalogue-aware matching.

Tests must not weaken existing preprocessing tests.

## Failure handling

Fail explicitly when:

- processed parquet files are missing;
- feature names contain duplicates or missing columns;
- a split contains no usable windows;
- a window tensor has the wrong shape;
- validation labels contain attack windows;
- test contains no normal or no attack windows;
- threshold calibration receives empty validation scores;
- reconstruction output shape differs from input shape;
- score or reconstruction values contain NaNs or infinities;
- the checkpoint configuration does not match the current feature list;
- the checkpoint or feature-list SHA-256 does not match the values in `threshold.json`.

Do not silently train on mismatched features or silently drop extra feature columns.

## Version 3 (`*_v3` experiments)

Motivated by the v2 diagnosis (one drifting sensor dominating the score, mean-over-sensors dilution,
single-slice threshold, overfitting). Each change is tagged `# STEP n` in the code. v1/v2 behaviour is unchanged.

| Step | Change | Where |
|---|---|---|
| 0 | Clip every standardised sensor to +/-5 (scaler fit on train only; same rule for all sensors/splits) | `clip_frame`, `load_split(clip_sigma=)` |
| 1 | Window score = mean of the 5 largest per-sensor normalised errors (median-normalised on val_early_stop, capped at 100) | `topk_normalized`, `aggregate_scores` |
| 2 | Two-valued train columns are modelled as probabilities: BCE loss, Brier-style error in `[0, 1]` | `detect_binary_features`, `LSTMAutoencoder.reconstruction_loss/timestep_errors` |
| 3 | Threshold = max over 4 chronological blocks of per-block 99th percentile; val split 50/50 (longer calibration window) | `calibrate_threshold_blocks` |
| 4 | 6-window trailing mean, then 3-window trailing minimum (alert only after 3 consecutive high smoothed windows), within contiguous runs | `temporal_scores`, `score_windows` |
| 5 | Encoder (96, 64) / decoder (64, 96), dropout 0.3, AdamW weight decay 1e-4, Gaussian input noise 0.05 (training only) | `V3_SETTINGS`, `run_epoch` |

Notes: the latent size stays 64 (not widened) because a latent at least as wide as the last hidden layer removes the bottleneck.
Clipping alone does not neutralise a sensor that is pinned at the clip value for the whole test tail:
the sensor's error stays at the cap there, so the unsupervised run can still alert across that stretch. Report this.
