# Decision — LSTM-AE v3 checkpoint regeneration

## BRANCH = separate_path

A fresh seed-42 retrain (the in-place candidate) did NOT reproduce the committed headline
metrics within tolerance, so the headline v3 artifacts are kept byte-identical and the demo is
pointed at a separate seed-dir pair via `DEMO_SEED`.

## Seed-42 in-place candidate vs committed headline (DECISION RULE)

Headline tolerances: roc_auc/pr_auc/precision/recall/f1/fpr within ±0.01; alert_count within
±5%; episodes detected identical (7/14).

| metric | headline | seed-42 retrain | within tol? |
|---|---|---|---|
| roc_auc | 0.7235 | 0.703 | no (Δ 0.020) |
| pr_auc | 0.3024 | 0.264 | no (Δ 0.038) |
| precision | 0.4610 | 0.434 | no (Δ 0.027) |
| recall | 0.2915 | 0.100 | no (Δ 0.192) |
| f1 | 0.3572 | 0.163 | no (Δ 0.194) |
| fpr | 0.0272 | 0.010 | no |
| alert_count | 807 | 295 | no (−63%) |
| episodes detected | 7/14 | 2/14 | no |

The seed-42 retrain early-stopped at epoch 50 (headline `best_epoch` 103), confirming the
plan's note that CPU LSTM non-determinism prevents a byte/metric reproduction. ANY metric out of
tolerance ⇒ separate path.

## Chosen pair (served to the demo)

`artifacts/lstm_ae_unsupervised_v3_seed1/` — seed-1 retrain, freeze-consistent:
checkpoint_sha256 `1db10f1c...`, feature_list_sha256 `084bfe82...`, threshold 22.6849.
`verify_freeze` passes. Committed headline `artifacts/lstm_ae_unsupervised_v3/*` left
byte-identical (git status clean).
