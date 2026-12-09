# Committed ensemble inputs

## `lstmae_v3_seed42/`

Frozen per-window scores and threshold for the **LSTM autoencoder v3** member of the ensemble.

- `val_scores.csv`, `test_scores.csv` — per-window scores (`timestamp,label,score,err_*`) on the
  normal-validation and test splits.
- `threshold.json` — the frozen threshold (99th percentile, 4-block block-max) the OR-vote strategy
  uses for this member.

**Provenance.** Regenerated through the standard lstmae train -> freeze -> evaluate path at the
default seed (seed 42):

```
cd lstmae && ../.venv/bin/python train_lstm_autoencoder.py   --experiment lstm_ae_unsupervised_v3 --seed 42 --device cpu
cd lstmae && ../.venv/bin/python evaluate_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3 --seed 42 --device cpu
```

The evaluate step writes to `lstmae/artifacts/lstm_ae_unsupervised_v3/` (seed 42 is the default, so
no `_seed42` suffix is added). Those files are then copied here.

**Why committed here.** `lstmae/artifacts/lstm_ae_*/*.csv` is gitignored, so the regenerated AE
scores cannot be committed in place. Copying them into this un-ignored inputs directory lets the
ensemble rebuild with `build_ensemble.py` **without** retraining the autoencoder.

**Single-seed caveat.** These are single-seed (seed 42) scores, not the README's 3-seed-mean
headline. At its frozen 99th-pct threshold this single-seed AE catches 2/14 episodes, vs the
3-seed-mean headline of 7/14. See `../specs/ensemble.md`.
