# Ensemble vs single-model comparison

Three strong members combined (no retraining): per-sensor Ridge (`sensorreg`), LSTM autoencoder v3
(`lstmae`, single seed 42), LSTM forecaster v3 (`lstmfc`). The weak Isolation Forest baseline is
excluded. All numbers below are read from the real frozen `evaluation.json` files, not typed by hand.

## Alignment

Members are inner-joined on `timestamp` so they are scored on **identical windows**. The forecaster's
21-step window (vs 20 for the others) drops a few edge windows, so the aligned set is **17,261 test
windows** (vs 17,262 for the size-20 models) and 7,806 val windows. On 14 of those windows the
members' own labels disagree (the forecaster's longer window labels an attack's trailing-edge window
as attack); this is a benign window-size artifact, and the ensemble uses the size-20 label as the
shared ground truth so its numbers are directly comparable to the single-model rows. See
`ensemble/specs/ensemble.md`.

## Per-member operating points used (read live from each member's threshold.json)

| member | method | threshold | aligned-test episodes | F1 | recall | precision | FPR |
|---|---|---|---|---|---|---|---|
| sensorreg (Ridge) | 95th pct, 4-block max | 3.3415 | **9/14** | **0.457** | 0.532 | 0.400 | 0.064 |
| lstmfc (Forecaster) | 95th pct, 4-block max | 12.1604 | 9/14 | 0.327 | 0.363 | 0.298 | 0.068 |
| lstmae (autoencoder, seed 42) | **99th** pct, 4-block max | 21.1663 | 2/14 | 0.163 | 0.100 | 0.434 | 0.010 |

Ridge and the Forecaster are at the project's 95th-percentile operating point. **The LSTM-AE p95
re-freeze was not committed when this ran** (a parallel workflow is producing it), so the AE member
uses the best available frozen LSTM-AE threshold present in `ensemble/inputs/lstmae_v3_seed42/` —
its **99th-percentile, single-seed (seed 42)** threshold. The per-member summary above is computed on
the *aligned* test set; `sensorreg` reproduces the Ridge@95 headline (9/14, F1 0.457) exactly, a
useful sanity check that alignment did not distort the single-model reference.

## k-of-n vote sweep (test split, each member at its own frozen threshold)

A window is flagged if **at least k of the n = 3 members** fire. k is the dial between recall (k = 1,
OR) and precision (k = 3, AND).

| k | rule | episodes | recall | precision | F1 | FPR | alerts |
|---|---|---|---|---|---|---|---|
| 1 | OR-vote (any member)        | **10/14** | 0.600 | 0.279 | 0.381 | 0.124 | 2,749 |
| 2 | majority (≥2 of 3)          | 8/14 | 0.315 | **0.614** | **0.416** | **0.016** | 655 |
| 3 | AND-vote (unanimous, 3 of 3) | 2/14 | 0.080 | 0.713 | 0.144 | 0.003 | 143 |

The majority vote (k = 2) does exactly what was hoped for false alarms: it cuts FPR from 0.124 to
**0.016** and alerts from 2,749 to 655, lifting precision from 0.279 to 0.614 — and it has the best
F1 of the three votes (0.416). But that precision gain costs recall (0.600 → 0.315) and two episodes
(10/14 → 8/14). k = 3 is too strict to be useful (2/14). A pure vote has no single continuous score,
so its ROC-AUC/PR-AUC are reported as `n/a` (null) rather than fabricated.

> Note on k = 1 vs the originally committed OR-vote. The OR-vote committed at `1a72c10` used the
> Forecaster's *then*-current 99th-pct threshold and reported 10/14, F1 0.438, FPR 0.084. Since then
> the Forecaster was re-frozen to 95th pct (commit `02a7943`), which fires more often. The regenerated
> k = 1 OR-vote here therefore reads 10/14 but F1 0.381 / FPR 0.124 — same episodes, lower F1, because
> the current member operating points are the intended fair set for the k-sweep. All three k values
> use the same current thresholds, so the sweep is internally consistent.

## Results (test split, frozen thresholds) — all strategies

| model | windows | episodes | recall | precision | F1 | FPR | ROC-AUC | PR-AUC | alerts |
|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest (baseline, excluded) | — | 3/14 | — | — | — | — | — | — | — |
| LSTM-AE v3 (single seed 42) @99 | 17,261 | 2/14 | 0.100 | 0.434 | 0.163 | 0.010 | n/a | n/a | — |
| LSTM-Forecaster v3 @95 | 17,261 | 9/14 | 0.363 | 0.298 | 0.327 | 0.068 | n/a | n/a | — |
| **Ridge @95 (best single model)** | 17,262 | **9/14** | 0.532 | 0.400 | **0.457** | 0.064 | 0.757 | 0.390 | 1,698 |
| ENSEMBLE vote k=1 (OR) | 17,261 | **10/14** | 0.600 | 0.279 | 0.381 | 0.124 | n/a | n/a | 2,749 |
| ENSEMBLE vote k=2 (majority) | 17,261 | 8/14 | 0.315 | 0.614 | 0.416 | 0.016 | n/a | n/a | 655 |
| ENSEMBLE vote k=3 (AND) | 17,261 | 2/14 | 0.080 | 0.713 | 0.144 | 0.003 | n/a | n/a | 143 |
| ENSEMBLE weighted-avg @95 | 17,261 | **10/14** | 0.581 | 0.275 | 0.374 | 0.122 | 0.771 | 0.374 | 2,691 |

(The per-member rows for AE@99 and Forecaster@95 are the *aligned-test* standalone numbers from the
vote evals' `per_member_summary`; Ridge@95 is its own committed `evaluation.json` row.)

## Honest verdict

**Does any k beat Ridge@95 on BOTH episodes and F1? No.**

- **Episodes.** Only k = 1 (OR) beats Ridge on episodes: 10/14 vs 9/14. k = 2 drops to 8/14 and k = 3
  to 2/14. So the one config that catches more distinct attacks (k = 1) is also the one with the worst
  F1 of the votes (0.381) and the highest false-alarm rate (FPR 0.124).
- **F1.** No vote reaches Ridge@95's F1 of 0.457. The best vote F1 is k = 2 at 0.416, and k = 2 catches
  fewer episodes (8/14 < 9/14). So k = 2 loses to Ridge on both axes; k = 1 wins on episodes but loses
  on F1.

There is **no k that is simultaneously ≥9/14 episodes and ≥0.457 F1.** The honest best achievable
trade-off is a dial, not a single winner:

- **(a) Max episodes caught:** ENSEMBLE **vote k = 1 (OR)** — 10/14 episodes, the most of any config
  (ties the weighted-average, but the vote needs no extra threshold freeze). Cost: F1 0.381, FPR 0.124.
- **(b) Best F1:** the single **Ridge@95** model — F1 0.457 at 9/14 episodes and FPR 0.064. No ensemble
  config matches it. Among *ensemble* configs the best F1 is vote k = 2 (0.416), which is the
  recommendation if you want an ensemble specifically tuned for fewer false alarms (FPR 0.016, the
  lowest useful operating point) and can accept 8/14 episodes.

**Bottom line.** The k-of-n dial confirms the earlier finding: the ensemble buys the extra episode
(10/14) only at a false-alarm cost that pushes F1 below Ridge@95. The majority vote is the honest
win for *precision / low false alarms* (FPR 0.016, F1 0.416) but it does not beat Ridge on episodes.
If the deployment goal is catching the most distinct attacks, use OR (k = 1); if it is best F1, the
single Ridge@95 model remains the top choice and no recombination of the frozen members beats it.

## Caveats

- **LSTM-AE member is at 99th-pct, single seed, p95 re-freeze pending.** The other two members are at
  p95; the AE member uses the only frozen LSTM-AE threshold committed in `ensemble/inputs/` (99th pct,
  seed 42). At that operating point the AE catches 2/14 and fires on only 1.0% of normal windows, so
  it rarely tips a majority vote — most vote recall comes from Ridge and the Forecaster. A stronger
  (multi-seed-mean, p95) AE member could shift the k = 2 trade-off and is worth re-running once the
  parallel p95 re-freeze lands; the builder will pick up the new threshold automatically.
- **No continuous vote score.** ROC-AUC/PR-AUC are `n/a` for all vote rows by construction (a count of
  binary votes is not a continuous score). The weighted-average row keeps real ROC/PR-AUC.

## Reproduce

```
cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_or_vote
cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_vote_k2
cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_vote_k3
cd ensemble && ../.venv/bin/python build_ensemble.py --experiment ensemble_weighted_avg
cd ensemble && ../.venv/bin/python -m pytest
```

The AE member's frozen scores are committed under `ensemble/inputs/lstmae_v3_seed42/`, so no retrain
is needed to rebuild.
