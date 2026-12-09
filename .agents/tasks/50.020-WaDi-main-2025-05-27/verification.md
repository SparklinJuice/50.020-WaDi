# Verification — regenerated consistent checkpoint for LSTM-AE v3 demo

All commands run from `/Users/ongviviana/term7/50.020-WaDi/lstmae` with the repo venv
`/Users/ongviviana/term7/50.020-WaDi/.venv/bin/python`, `MPLBACKEND=Agg`.

## 1. Training (seed-1 separate-path pair)

```
python train_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3 --seed 1 --device cpu
```
Result (exit 0):
```
Restored best checkpoint from epoch 82 (val loss 0.082543)
Threshold (percentile 99.0) = 22.684922 from 7,808 val_threshold windows; frozen in
  .../artifacts/lstm_ae_unsupervised_v3_seed1/threshold.json
```

(A seed-42 in-place candidate was also trained and evaluated; it drifted — see decision.md —
and its overwrites of the committed headline files were reverted with `git checkout --`.)

## 2. Evaluation (seed-1)

```
python evaluate_lstm_autoencoder.py --experiment lstm_ae_unsupervised_v3 --seed 1 --device cpu
```
Exit 0; evaluation.json `freeze_verified: true`. Metrics (window_metrics / episodes):

| metric | headline v3 | seed-1 (demo) |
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

## 3. verify_freeze — the pair the demo loads

```
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1 python -c \
  "from demo import config; from demo.detector import StreamingDetector; \
   d=StreamingDetector(config.EXPERIMENT, config.ROOT, 'cpu'); \
   print(d.exp.artifact_dir.name, d.summary())"
```
→ `detector OK lstm_ae_unsupervised_v3_seed1 {...threshold 22.6849...}` — no verify_freeze
exception. Direct check of the freeze block:

- checkpoint_sha256 (threshold.json freeze) = `1db10f1c6663ab4c578bead3c7d778790b67ab7fd9920d7f0c08891a56f345b1`
- SHA of on-disk `artifacts/lstm_ae_unsupervised_v3_seed1/checkpoint.pt` = **matches** (verify_freeze passed)
- feature_list_sha256 = `084bfe82b315e5930c751fec05c8aa876cc972568398ed6f1685154c114149ee`

`lae.verify_freeze` was NOT weakened — the server's try/except around detector construction is
unchanged and the check still raises on mismatch.

## 4. FastAPI TestClient against demo/server.py (headless)

```
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1 python -c "<TestClient script>"
```
Responses:
```
GET  /api/meta          -> 200   detector_available=True  experiment=lstm_ae_unsupervised_v3
                                  threshold=22.684922  rows=17281
POST /api/replay/start  -> 200   {"run_id": 1, "start_timestamp": "2017-10-09 19:10:00", "speed": 40.0}
```
No 503 on `/api/meta` (detector_available true) and no checkpoint-mismatch 503 on
`/api/replay/start`.

## 5. Committed headline v3 artifacts stay byte-identical

```
git -C /Users/ongviviana/term7/50.020-WaDi status --short lstmae/artifacts/lstm_ae_unsupervised_v3/
```
→ empty (no modifications to the headline dir).

## 6. Per-folder pytest (repo venv, MPLBACKEND=Agg)

- `cd lstmae && python -m pytest -q` → **73 passed, 4 skipped** (77 collected)
- `cd gui   && python -m pytest -q` → **13 passed**

## 7. No secrets tracked

```
git -C /Users/ongviviana/term7/50.020-WaDi ls-files | grep -c '\.env$'   -> 0
```
`.env` is not tracked and was never read, printed, or committed.
