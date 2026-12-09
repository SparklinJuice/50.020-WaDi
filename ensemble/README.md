# Ensemble detector

Combines the project's three strong detectors into one, to catch more attacks than any single model.
Members: per-sensor Ridge (`../sensorreg`), LSTM autoencoder v3 (`../lstmae`), LSTM forecaster v3
(`../lstmfc`). The weak Isolation Forest baseline is **not** a member. Nothing is retrained — the
ensemble reads each member's frozen per-window score CSVs and combines them.

Two strategies (see `specs/ensemble.md` for the full protocol):

- **OR-vote** — flag a window if any member flags it at its own frozen threshold. Maximises recall.
- **Weighted score-average** — z-score each member's score (stats fit on normal validation only),
  combine into one continuous score, freeze a single ensemble threshold on normal validation (95th
  pct, 4-block block-max). Targets best F1.

## Layout

```
ensemble/
  shared.py            bridge to ../lstmae (reuses its metric/threshold/episode helpers)
  conftest.py          puts this folder on sys.path for the tests
  models/ensemble.py   alignment + OR-vote + z-score standardisation + weighted average
  build_ensemble.py    build+evaluate CLI; writes artifacts/<experiment>/evaluation.json
  specs/ensemble.md    strategies, alignment, freeze protocol, caveats
  tests/               synthetic-data unit tests
  inputs/              committed frozen AE scores (lstmae_v3_seed42/) so rebuilds need no retrain
  artifacts/           per-experiment evaluation.json + episodes.csv
```

## Build and test

```
cd ensemble
../.venv/bin/python build_ensemble.py --experiment ensemble_or_vote
../.venv/bin/python build_ensemble.py --experiment ensemble_weighted_avg
../.venv/bin/python -m pytest
```

## Results (test split, aligned to 17,261 shared windows)

| model | episodes | recall | precision | F1 | FPR |
|---|---|---|---|---|---|
| Ridge @95 (best single model) | 9/14 | 0.532 | 0.400 | **0.457** | 0.064 |
| ENSEMBLE OR-vote | **10/14** | 0.574 | 0.354 | 0.438 | 0.084 |
| ENSEMBLE weighted-avg @95 | **10/14** | 0.581 | 0.275 | 0.374 | 0.122 |

Both ensembles catch one more episode than the best single model (10/14 vs 9/14); neither beats
Ridge@95 on F1, and the extra episode costs a higher false-alarm rate. OR-vote is the better of the
two ensembles (higher F1, lower FPR). The full comparison, the single-seed AE caveat and the
uninformative weight search are documented in `.agents/tasks/ensemble/comparison.md` and
`specs/ensemble.md`. The root README is intentionally left unchanged.
