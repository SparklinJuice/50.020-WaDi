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

These numbers were re-evaluated against the current frozen **95th-percentile** LSTM-AE member
(threshold 7.9995). The previous table used the stale 99th-percentile AE member input (threshold
21.166); lowering the AE member's threshold makes it vote on more windows, which raises the vote
ensembles' episode recall.

| model | episodes | recall | precision | F1 | FPR |
|---|---|---|---|---|---|
| Ridge @95 (best single model) | 9/14 | 0.532 | 0.400 | **0.457** | 0.064 |
| ENSEMBLE OR-vote (k=1) | **11/14** | 0.621 | 0.236 | 0.342 | 0.161 |
| ENSEMBLE vote k=2 (majority) | 9/14 | 0.418 | 0.510 | **0.459** | 0.032 |
| ENSEMBLE vote k=3 (unanimous) | 5/14 | 0.215 | 0.759 | 0.335 | 0.005 |
| ENSEMBLE weighted-avg @95 | 10/14 | 0.581 | 0.275 | 0.374 | 0.122 |

Old vs new headline (99th-pct AE member -> 95th-pct AE member):

| variant | old episodes / F1 | new episodes / F1 |
|---|---|---|
| OR-vote (k=1) | 10/14 / 0.438 | **11/14 / 0.342** |
| vote k=2 | 8/14 / 0.416 | 9/14 / 0.459 |
| vote k=3 | 2/14 / 0.144 | 5/14 / 0.335 |
| weighted-avg | 10/14 / 0.374 | 10/14 / 0.374 |

**Chosen variant for the GUI 5th detector: OR-vote (k=1 of 3)** — it detects the most attack
episodes (11/14), the headline operational metric, matching the "prefer the better one" request.
Because a k-of-n vote has no single continuous score, its per-window series is the **member vote
count (0..3)** written to `artifacts/ensemble_or_vote/window_scores.csv`, and the GUI plots that
count against a threshold line at **k=1** (a window alerts when at least one member flags it). k=2
remains the best F1 (0.459, lowest FPR) if false-alarm rate is the priority. `demo/summary.py` reads
these `evaluation.json` files at startup, so the chat's best-by-episodes answer now reflects 11/14.
The full comparison, the single-seed AE caveat and the uninformative weight search are documented in
`.agents/tasks/ensemble/comparison.md` and `specs/ensemble.md`. The root README is intentionally
left unchanged.
