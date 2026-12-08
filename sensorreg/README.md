# sensorreg: per-sensor Ridge regression detector for WaDi anomaly detection

Sibling of `../lstmae` and `../lstmfc`. A lightweight linear baseline: one `sklearn.linear_model.Ridge`
per sensor, each predicting its sensor from the others at the same timestep. Read
`specs/sensor-regressor.md` for the method and how it reuses the autoencoder's scoring/threshold/metrics
stack. Quick start:

```bash
cd sensorreg
python train_sensor_regressor.py    --experiment sensorreg_unsupervised_v1
python evaluate_sensor_regressor.py --experiment sensorreg_unsupervised_v1
```
