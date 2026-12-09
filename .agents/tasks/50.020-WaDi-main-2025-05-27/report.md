# Report — regenerate consistent frozen checkpoint for LSTM-AE v3 demo

## Decision taken: SEPARATE DEMO PATH (option b)

A fresh seed-42 retrain did not reproduce the committed headline v3 metrics within tolerance
(it early-stopped at epoch 50 vs the headline `best_epoch` 103 — CPU LSTM non-determinism, exactly
as the plan anticipated). Per the DECISION RULE, the committed headline artifacts
(`evaluation.json`, `threshold.json`, `config.json`, `training_history.json`) are left
**byte-identical**, and the demo is wired to a separate, self-consistent seed-dir pair in
`artifacts/lstm_ae_unsupervised_v3_seed1/` via a new `DEMO_SEED` lever.

## Regenerated metrics vs headline v3

| metric | headline v3 (committed, unchanged) | seed-1 pair (demo loads) |
|---|---|---|
| roc_auc | 0.7235 | 0.6991 |
| pr_auc | 0.3024 | 0.2822 |
| precision | 0.4610 | 0.2272 |
| recall | 0.2915 | 0.2226 |
| f1 | 0.3572 | 0.2249 |
| false_positive_rate | 0.0272 | 0.0604 |
| alert_count | 807 | 1250 |
| episodes detected | 7/14 | 4/14 |
| threshold | 13.6573 | 22.6849 |

The seed-42 in-place candidate (rejected) scored roc_auc 0.703 / recall 0.100 / f1 0.163 /
2-of-14 episodes; see `decision.md` for the full tolerance table.

## verify_freeze + detector availability

- `verify_freeze` **passes** for the pair the demo loads: threshold.json freeze
  `checkpoint_sha256 = 1db10f1c...` matches the on-disk
  `artifacts/lstm_ae_unsupervised_v3_seed1/checkpoint.pt`;
  `feature_list_sha256 = 084bfe82...`. The check was not weakened.
- FastAPI TestClient with `DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1`:
  `GET /api/meta` → 200, `detector_available=true`; `POST /api/replay/start` → 200 with a
  `run_id` (no checkpoint-mismatch 503).

## Tests

- `lstmae`: 73 passed, 4 skipped (77 collected).
- `gui`: 13 passed.

## What was done (pipeline's way)

1. Baseline recorded; headline v3 dir confirmed git-clean.
2. `train_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3 --seed 42 --device cpu` →
   checkpoint regenerated in place; `evaluate_lstm_autoencoder.py` → metrics drifted.
3. Reverted the headline dir to pristine (`git checkout --`).
4. `train_lstm_autoencoder.py --seed 1` (background, ran to completion; best epoch 82, threshold
   frozen) + `evaluate_lstm_autoencoder.py --seed 1` into `artifacts/lstm_ae_unsupervised_v3_seed1/`.
5. Added `--seed` passthrough to `export_ui_outputs.py`; ran
   `export_ui_outputs.py --experiment lstm_ae_unsupervised_v3 --seed 1` so the seed-dir
   `ui/sensor_metadata.json` reflects that checkpoint's p99.
6. Wired the demo lever: `DEMO_SEED` in `demo/config.py`, threaded into
   `lae.get_experiment(..., seed=config.DEMO_SEED)` in `demo/detector.py`. Documented the run
   command in `demo/README.md`.

## Committed files (branch main, local only — not pushed)

New / modified (none under the headline `artifacts/lstm_ae_unsupervised_v3/`):

- `lstmae/demo/config.py` — `DEMO_SEED` env lever
- `lstmae/demo/detector.py` — pass `seed=config.DEMO_SEED` to `get_experiment`
- `lstmae/export_ui_outputs.py` — `--seed` passthrough
- `lstmae/demo/README.md` — `DEMO_SEED` run command note
- `lstmae/artifacts/lstm_ae_unsupervised_v3_seed1/{config,evaluation,threshold,training_history}.json`
  — regenerated, mutually consistent with the seed-1 checkpoint
- `lstmae/artifacts/lstm_ae_unsupervised_v3_seed1/ui/{alerts,model_summary,sensor_metadata}.json`
- `.agents/tasks/50.020-WaDi-main-2025-05-27/{decision,verification,report}.md`

Gitignored, NOT committed: `checkpoint.pt`, `*scores.csv`, `episodes.csv`,
`ui/timeseries.parquet`. `.env` never read/printed/committed; `git ls-files` shows no `.env`.

## Demo run command

```bash
cd lstmae
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1 uvicorn demo.server:app --port 8000
```

See `verification.md` for full command output.
