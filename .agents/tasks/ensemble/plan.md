# Implementation Plan — ENSEMBLE anomaly detector (3 members: sensorreg + lstmae v3 + lstmfc v3)

## Decision (resolved by the user): Option A — 3-member ensemble

A one-off retrain of `lstm_ae_unsupervised_v3` (seed 42) is permitted SOLELY to regenerate its frozen
`val_scores.csv`/`test_scores.csv`, then build the full 3-member ensemble. Four constraints apply and are
wired into the items below:

1. **Single-seed caveat, stated prominently** in `ensemble/specs/ensemble.md` AND the comparison report:
   the AE member uses SINGLE-SEED (seed 42) scores, not the README's 3-seed-mean headline, so its standalone
   metrics may differ slightly from the LSTM-AE v3 README row. The ensemble is a new experiment with its own
   honest numbers and need not match the headline cell.
2. **Honest freeze via the normal pipeline:** regenerate AE scores through the standard train→freeze→evaluate
   path with the fixed seed. The AE threshold is frozen on the normal validation split by the same helper the
   pipeline uses (`lae.calibrate_threshold_blocks`); never fit on test.
3. **Persist regenerated AE CSVs as a committed reproducibility input.** Verified: `lstmae/artifacts/lstm_ae_*/*.csv`
   is gitignored, so the regenerated AE CSVs cannot be committed in place. Copy them into the ensemble's own
   un-ignored inputs dir `ensemble/inputs/lstmae_v3_seed42/{val_scores.csv,test_scores.csv}` and commit them there,
   so the ensemble rebuilds WITHOUT another retrain. Document this choice in the spec. (lstmfc's `test_scores.csv`
   is NOT gitignored — verified — so it stays in place; sensorreg's two CSVs are already present.)
4. Everything else stands: inner-join all three members on timestamp (report aligned count), BOTH OR-vote and
   weighted-average strategies, honest validation-only freeze (default 95th percentile to match the project
   operating point, 99th recorded for reference), same `evaluation.json` schema as the existing models, honest
   verdict vs Ridge@95 (9/14 episodes, F1 0.46) on episodes-caught and F1 with the FPR cost. Do NOT edit the root
   README. No `git push`.

---

# Implementation Plan

- [ ] 1. Regenerate the three members' frozen score CSVs so every member has `val_scores.csv` + `test_scores.csv`.
      sensorreg already has both. lstmfc: run evaluate (no-grad forward pass, not training) to write `test_scores.csv`.
      lstmae: run the standard train→evaluate path at seed 42 to regenerate both CSVs (freeze on normal val only).
      Files: writes `lstmfc/artifacts/lstm_fc_unsupervised_v3/test_scores.csv` and
      `lstmae/artifacts/lstm_ae_unsupervised_v3/{val_scores.csv,test_scores.csv}` (+ regenerated checkpoint.pt/threshold.json).
      Commands (repo venv):
      `cd lstmfc && ../.venv/bin/python evaluate_lstm_forecaster.py --experiment lstm_fc_unsupervised_v3`
      `cd lstmae && ../.venv/bin/python train_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3 --seed 42 --device cpu`
      `cd lstmae && ../.venv/bin/python evaluate_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3 --seed 42 --device cpu`
      Note: `--seed 42` writes to `lstm_ae_unsupervised_v3_seed42/`; if the evaluate script's default (no seed) experiment
      dir is wanted, run train/evaluate without `--seed` (seed default is 42 per config.json). Confirm which dir the
      evaluate writes the CSVs to and use THAT dir as the copy source in item 3.
      Verify: lstmfc evaluate prints `episodes 7/14`; lstmae evaluate prints its window_metrics + `episodes N/14`
      (record N honestly — single-seed may differ from the 3-seed-mean 7/14). `head -1` of each new CSV shows
      `timestamp,label,score,err_...`.

- [ ] 2. Copy the regenerated AE CSVs into the ensemble's committed inputs dir (constraint 3) so rebuilds need no retrain.
      Files: `ensemble/inputs/lstmae_v3_seed42/val_scores.csv`, `ensemble/inputs/lstmae_v3_seed42/test_scores.csv`
      (copied from the dir item 1's evaluate wrote to), plus `ensemble/inputs/README.md` noting provenance (seed 42,
      regenerated, single-seed caveat) and the source paths.
      Verify: `git check-ignore ensemble/inputs/lstmae_v3_seed42/val_scores.csv` prints nothing (NOT ignored);
      both files parse as CSV with the `timestamp,label,score,err_...` header. Depends on item 1.

- [ ] 3. Create the ensemble folder skeleton mirroring sensorreg/lstmfc: `shared.py` (the lstmae bridge, copied from
      `lstmfc/shared.py` with `LSTMFC`→`ENSEMBLE` renamed), `conftest.py` (identical to `sensorreg/conftest.py`),
      `README.md`, and `specs/`, `tests/`, `artifacts/`, `models/` dirs.
      Files: `ensemble/shared.py`, `ensemble/conftest.py`, `ensemble/README.md`, `ensemble/models/__init__.py`,
      `ensemble/specs/.gitkeep`, `ensemble/tests/.gitkeep`, `ensemble/artifacts/.gitkeep`.
      Verify: `cd ensemble && ../.venv/bin/python -c "from shared import lae; print(lae.STEP_SECONDS)"` prints a number.

- [ ] 4. Create `ensemble/models/ensemble.py`:
      `MEMBERS` = sensorreg (`sensorreg/artifacts/sensorreg_unsupervised_v1/`), lstmfc
      (`lstmfc/artifacts/lstm_fc_unsupervised_v3/`), lstmae (val/test from `ensemble/inputs/lstmae_v3_seed42/`,
      threshold from the regenerated `lstmae/artifacts/.../threshold.json`), each with its frozen threshold;
      `load_member_scores(split)` reads each member's `{split}_scores.csv` (timestamp,label,score) + its frozen threshold;
      `align_by_timestamp(frames)` inner-joins all members on parsed `timestamp`, keeps one shared `label` (raise if
      labels disagree on the join), returns the frame + aligned row count;
      `or_vote(aligned, member_thresholds)` = OR over `score_i >= threshold_i`;
      `standardize(scores, stats)` z-score with mean/std fit on NORMAL val rows only (label==0 in aligned val);
      `weighted_average(aligned, weights, stats)` = single continuous ensemble score.
      Reuse `lae.window_metrics`, `lae.evaluate_episodes`, `lae.find_episodes`, `lae.calibrate_threshold`,
      `lae.calibrate_threshold_blocks` — do NOT reimplement metric/threshold math.
      Files: `ensemble/models/ensemble.py`.
      Verify: covered by item 7's unit tests — `cd ensemble && ../.venv/bin/python -m pytest tests`. Depends on item 3.

- [ ] 5. Create `ensemble/build_ensemble.py` (build+evaluate, analog of the members' evaluate script).
      Loads aligned VAL and TEST frames (item 4). For each strategy writes
      `ensemble/artifacts/<experiment>/evaluation.json` with the EXACT schema from
      `sensorreg/artifacts/sensorreg_unsupervised_v1/evaluation.json`: top-level `window_metrics` keys
      (windows, attack_windows, normal_windows, roc_auc, pr_auc, precision, recall, attack_window_recall, f1,
      false_positive_rate, alert_count, tp, fp, fn, tn, point_adjust) + the `episodes` block (labelled_episodes,
      detected, detection_rate, mean/median delay). Also records aligned window count and which 3 members were combined.
      Strategy A `ensemble_or_vote`: predictions = OR of members' frozen thresholds; derive tp/fp/fn/tn/precision/
      recall/f1/fpr directly; set roc_auc/pr_auc = null with a `"note"` (OR-vote has no continuous score);
      episodes via `lae.evaluate_episodes(labels, predictions, ends)`.
      Strategy B `ensemble_weighted_avg`: z-score stats fit on NORMAL val rows only; combine member z-scores with
      equal weights plus a light weight grid searched on VAL F1 only (never test); freeze the ensemble threshold on
      the NORMAL val combined score at 95th pct, 4-block block-max
      (`lae.calibrate_threshold_blocks(val_scores, 4, "percentile", 95.0, "max")`); also record the 99th-pct threshold
      + its metrics for reference; report roc_auc/pr_auc normally via `lae.window_metrics`.
      Files: `ensemble/build_ensemble.py`.
      Commands: `cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_or_vote` and
      `... --experiment ensemble_weighted_avg`.
      Verify: both `ensemble/artifacts/<exp>/evaluation.json` exist and parse; their `window_metrics` key set equals
      sensorreg's (one-off python set-diff); `windows` equals the aligned row count printed. Depends on items 2 and 4.

- [ ] 6. Write `ensemble/specs/ensemble.md`: both strategies; per-member z-score standardization fit on normal val only;
      weight search (equal default, val-only F1 grid); alignment by timestamp (inner join; lstmfc window size 21 vs 20
      drops a few edge windows; report aligned count); freeze protocol (OR-vote uses members' frozen thresholds;
      weighted-avg freezes one ensemble threshold at 95th pct 4-block block-max on normal val, 99th for reference);
      the single-seed AE caveat (constraint 1) prominently; the committed-inputs reproducibility choice (constraint 3);
      and the split-comparability finding (see Digest — all members derive from `lstm_ae_unsupervised_v3`; inner-join valid).
      Files: `ensemble/specs/ensemble.md`. Verify: human read; `ls` confirms it exists.

- [ ] 7. Write `ensemble/tests/test_ensemble.py` (synthetic data only, sensorreg/tests style): cover `align_by_timestamp`
      (inner join drops non-shared timestamps, keeps shared labels, raises on label disagreement), `or_vote`,
      `standardize` + `weighted_average` (z-score stats fit on normal rows reproduce expected combined score), and that
      z-score stats use the NORMAL val subset only. No real artifacts in unit tests.
      Files: `ensemble/tests/test_ensemble.py`.
      Verify: `cd ensemble && ../.venv/bin/python -m pytest tests` — all pass. Depends on item 4.

- [ ] 8. Add ensemble `.gitignore` entries matching repo convention. Append to root `.gitignore`:
      `ensemble/artifacts/**/*scores*.csv` (and `*.parquet`/`*.joblib` if produced) with `!ensemble/artifacts/**/episodes.csv`.
      Do NOT ignore `ensemble/artifacts/**/evaluation.json` and do NOT ignore `ensemble/inputs/**` (the committed AE CSVs).
      Files: `.gitignore`.
      Verify: `git check-ignore ensemble/artifacts/ensemble_or_vote/evaluation.json` and
      `git check-ignore ensemble/inputs/lstmae_v3_seed42/val_scores.csv` both print nothing;
      `git status --porcelain ensemble/` lists the two evaluation.json, the inputs CSVs, and the py/spec/README sources
      but not any large `ensemble/artifacts/**/*scores*.csv`.

- [ ] 9. Full regression check + comparison report.
      Run the ensemble suite and the four existing suites; then write the concise comparison report placing BOTH
      ensemble strategies' window_metrics and episodes-caught next to the single-model headline numbers
      (IForest 3/14; LSTM-AE v3 7/14; LSTM-Forecaster v3 7/14; Ridge@95 9/14, recall 0.53, precision 0.40, F1 0.46,
      FPR 0.064), stating HONESTLY whether either ensemble beats Ridge@95 on episodes-caught and on F1 and at what FPR
      cost, and restating the single-seed AE caveat. Numbers read from the two real `evaluation.json` files.
      Files: comparison report appended to `ensemble/README.md` (or `.agents/tasks/ensemble/comparison.md`).
      Commands: `cd ensemble && ../.venv/bin/python -m pytest`; and for each of sensorreg, lstmae, lstmfc, iforest:
      `cd <dir> && ../.venv/bin/python -m pytest`.
      Verify: ensemble suite passes; all four existing suites green (0 failures); report numbers come from the JSON,
      not typed. Do NOT edit root README. Do NOT `git push`; commit `ensemble/` + its JSON/episodes/inputs artifacts
      locally on `main`. Depends on items 5, 7, 8.

---

## Digest

Build/test commands (verified during exploration):
- Interpreter: `/Users/ongviviana/term7/50.020-WaDi/.venv/bin/python` (Python 3.13.11; pandas 3.1.1, numpy, sklearn, torch present).
- Per-folder tests: `cd <folder> && ../.venv/bin/python -m pytest` (each `conftest.py` puts its own dir on `sys.path`).
- No top-level build; "build" = running members' train/evaluate scripts + `ensemble/build_ensemble.py`.
- Processed splits present: `lstmae/data/processed/unsupervised/{train,val,test}.parquet` (needed by evaluate; AE retrain reads them too).

Split-comparability finding (the verification concern — RESOLVED, inner-join valid):
- `sensorreg/models/sensor_regressor.py:get_experiment` and `lstmfc/models/lstm_forecaster.py:get_experiment` both
  start from `lae.get_experiment("lstm_ae_unsupervised_v3", root)` and `dataclasses.replace(...)` ONLY `name` and
  `artifact_dir`. All three members share the SAME `processed_dir`, `feature_names_path`, `clip_sigma=5.0`, score
  settings, the same `val_threshold` freeze sub-split (`lae.split_validation`, same `val_early_stop_fraction`), and the
  same `test` parquet. => same normal-validation window for freezing and same test window for scoring.
- Only difference: window size. `sensorreg.WINDOW_SIZE=20`, lstmae=20, `lstmfc.WINDOW_SIZE=21` (`INPUT_STEPS+1`; the
  forecaster consumes one extra input step). Shifts the forecaster's first window-end per contiguous segment by one
  STEP, so its CSVs have a few fewer rows (val: lstmfc 7806 vs sensorreg 7808; test ~17261 vs 17262). Inner-join on
  `timestamp` aligns all three on shared windows and drops those edge windows; item 5 reports the aligned count.

Files and the blocks that touch them (coder opens each only to edit):
- `ensemble/shared.py` (NEW): copy of `lstmfc/shared.py` (24 lines), `LSTMFC`→`ENSEMBLE`; loads
  `lstmae/models/lstm_autoencoder.py` as `lstmae_lstm_autoencoder` via importlib, appends lstmae to `sys.path`.
  Covering: item 3 import check. Pattern source: `lstmfc/shared.py`, `sensorreg/shared.py`.
- `ensemble/conftest.py` (NEW): 4 lines, identical to `sensorreg/conftest.py`.
- `ensemble/models/ensemble.py` (NEW): `MEMBERS`, `load_member_scores`, `align_by_timestamp`, `or_vote`,
  `standardize`, `weighted_average`. Reuses `lae.window_metrics`/`evaluate_episodes`/`find_episodes`/
  `calibrate_threshold`/`calibrate_threshold_blocks` (defs at `lstmae/models/lstm_autoencoder.py:1140,1054,1018,860,884`).
  Covering: `ensemble/tests/test_ensemble.py`.
- `ensemble/build_ensemble.py` (NEW): CLI `--experiment {ensemble_or_vote,ensemble_weighted_avg}`; writes
  `evaluation.json` per experiment. Schema copied from `sensorreg/.../evaluation.json` window_metrics keys
  (windows, attack_windows, normal_windows, roc_auc, pr_auc, precision, recall, attack_window_recall, f1,
  false_positive_rate, alert_count, tp, fp, fn, tn, point_adjust) + `episodes`. OR-vote: roc_auc/pr_auc null + note.
  Pattern source: `sensorreg/evaluate_sensor_regressor.py`, `lstmfc/evaluate_lstm_forecaster.py`.
  Covering: item 5 schema-key diff + item 9 regression.
- `ensemble/tests/test_ensemble.py` (NEW): synthetic unit tests. Pattern: `sensorreg/tests/test_sensor_regressor.py`.
- `ensemble/specs/ensemble.md`, `ensemble/README.md`, `ensemble/inputs/README.md` (NEW): docs.
  Pattern: `sensorreg/specs/sensor-regressor.md`, `sensorreg/README.md`.
- `ensemble/inputs/lstmae_v3_seed42/{val_scores.csv,test_scores.csv}` (NEW, COMMITTED): regenerated AE scores,
  provenance recorded. These are the committed reproducibility inputs (constraint 3).
- `.gitignore` (MODIFY): append `ensemble/artifacts/**/*scores*.csv` (+ parquet/joblib if produced),
  `!ensemble/artifacts/**/episodes.csv`; leave `ensemble/inputs/**` and `evaluation.json` tracked. Mirrors the existing
  `sensorreg` block.
- Member artifacts (REGENERATE, not hand-edit): `lstmfc/.../test_scores.csv` via evaluate (no-grad forward pass,
  `lstmfc/models/lstm_forecaster.py:134 @torch.no_grad()`); lstmae val/test CSVs + checkpoint/threshold via the
  standard train→evaluate path at seed 42 (constraint 2).

What was verified today (state the coder inherits):
- Member CSVs present now: sensorreg `val_scores.csv` (7808 incl header) + `test_scores.csv` (17262);
  lstmfc `val_scores.csv` (7806). Missing now: lstmfc `test_scores.csv`, all lstmae CSVs, lstmae `checkpoint.pt`.
- CSV header for all: `timestamp,label,score,err_<feature>...`.
- Gitignore status: `lstmae/artifacts/lstm_ae_*/*.csv` IS ignored (so AE CSVs go to `ensemble/inputs/`, committed);
  `lstmfc/.../test_scores.csv` is NOT ignored (stays in place); lstmfc checkpoint.pt + val_scores.csv already tracked.
  Nothing for lstmae is tracked or in git history/stash/lfs.
- Member frozen thresholds (`threshold.json`): sensorreg percentile 95.0 (4-block block-max) = 3.3415;
  lstmae percentile 99.0 = 13.6573 (will be refrozen by the retrain — re-read after item 1);
  lstmfc percentile 99.0 = 21.4008. OR-vote uses each member's frozen threshold as-is.
- lstmae v3 committed evaluation.json (seed 42, pre-wipe) reports 17262 windows, recall 0.292, F1 0.357, 7/14 episodes —
  a reference for sanity-checking the regenerated single-seed numbers (expected close, not identical to the 3-seed mean).
- Existing suites: sensorreg/lstmae/lstmfc/iforest; must stay green after the ensemble is added (run in item 9;
  baseline not executed in this planning step).
