# lstmfc: LSTM forecaster for WaDi anomaly detection

Sibling of `../lstmae`. Read `specs/lstm-forecaster.md` for what it does and how it differs from the
autoencoder. Quick start:

```bash
cd lstmfc
python train_lstm_forecaster.py    --experiment lstm_fc_unsupervised_v3
python evaluate_lstm_forecaster.py --experiment lstm_fc_unsupervised_v3
```
