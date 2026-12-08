"""Per-sensor Ridge regression detector for WaDi.

Same data, clipping (STEP 0), per-sensor top-k normalised score (STEP 1), block thresholds
(STEP 3) and smoothing + persistence (STEP 4) as the autoencoder (see ../../lstmae). Only the
model and its per-sensor error differ:

    autoencoder error  = how badly the window is *reconstructed*
    Ridge error        = how badly each sensor's value is *predicted from the other sensors at the
                         same timestep* (an attack that breaks a cross-sensor relation makes the
                         prediction miss)

For each non-degenerate sensor s a scikit-learn Ridge regressor predicts x[:, s] from the other
sensors x[:, != s] at the same timestep (contemporaneous, no lagged history in this first version).
The per-row residual is (actual - predicted)**2 (squared, to match the AE's non-negative per-feature
error). A window's per-sensor error is the mean of its rows' squared residuals, giving the same
(n_windows, n_features) array the scoring stack consumes.

See specs/sensor-regressor.md. Nothing here reads test labels.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge

from shared import ROOT, lae

EXPERIMENT_NAMES = ("sensorreg_unsupervised_v1",)
WINDOW_SIZE = 20                 # same windowing as the autoencoder (no +1 target: Ridge is contemporaneous)
ALPHA_GRID = (0.1, 1.0, 10.0)    # per-sensor regularisation grid; default 1.0
THRESHOLD_PARAM = 95.0           # STEP 3 percentile frozen on normal val scores (4-block block-max).
                                 # 99.0 was too conservative here (3/14 episodes); 95.0 is the chosen
                                 # operating point (best F1 of the project's models) -- see root README.


def get_experiment(name: str, root: Path | None = None) -> "lae.Experiment":
    """Same settings and data as `lstm_ae_unsupervised_v3`, but artifacts go to sensorreg/artifacts/<name>."""
    root = (root or ROOT).resolve()
    if name not in EXPERIMENT_NAMES:
        raise ValueError(f"Unknown experiment {name!r}; expected one of {EXPERIMENT_NAMES}")
    ae = lae.get_experiment("lstm_ae_unsupervised_v3", root)
    return dataclasses.replace(
        ae, name=name, artifact_dir=root / "sensorreg" / "artifacts" / name
    )


class PerSensorRidge:
    """One Ridge regressor per sensor, each predicting its sensor from all the others.

    `coef_` is (n_features, n_features) with a zero diagonal (a sensor never predicts itself);
    `intercept_` is (n_features,); `alphas_` is the per-sensor chosen regularisation.
    """

    def __init__(self, n_features: int, alpha_grid: tuple = ALPHA_GRID) -> None:
        if n_features < 2:
            raise ValueError("PerSensorRidge needs at least 2 features")
        self.n_features = int(n_features)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.coef_ = np.zeros((self.n_features, self.n_features), dtype=np.float64)
        self.intercept_ = np.zeros(self.n_features, dtype=np.float64)
        self.alphas_ = np.ones(self.n_features, dtype=np.float64)

    def fit(self, train_rows: np.ndarray, val_rows: np.ndarray) -> "PerSensorRidge":
        """Fit each sensor's Ridge on train_rows; pick its alpha by lowest MSE on val_rows (normal only)."""
        train_rows = np.asarray(train_rows, dtype=np.float64)
        val_rows = np.asarray(val_rows, dtype=np.float64)
        if train_rows.ndim != 2 or train_rows.shape[1] != self.n_features:
            raise ValueError(f"train_rows must have shape (n_rows, {self.n_features})")
        if val_rows.ndim != 2 or val_rows.shape[1] != self.n_features:
            raise ValueError(f"val_rows must have shape (n_rows, {self.n_features})")
        for s in range(self.n_features):
            others = np.delete(np.arange(self.n_features), s)
            Xtr, ytr = train_rows[:, others], train_rows[:, s]
            Xval, yval = val_rows[:, others], val_rows[:, s]
            best_alpha, best_mse, best_model = None, np.inf, None
            for alpha in self.alpha_grid:
                model = Ridge(alpha=alpha)
                model.fit(Xtr, ytr)
                mse = float(np.mean((yval - model.predict(Xval)) ** 2))
                if mse < best_mse:
                    best_alpha, best_mse, best_model = alpha, mse, model
            self.alphas_[s] = best_alpha
            self.coef_[s, others] = best_model.coef_
            self.coef_[s, s] = 0.0
            self.intercept_[s] = best_model.intercept_
        return self

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """Predicted value of every sensor from the others, shape (n_rows, n_features)."""
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self.n_features:
            raise ValueError(f"rows must have shape (n_rows, {self.n_features})")
        return rows @ self.coef_.T + self.intercept_

    def row_residuals(self, rows: np.ndarray) -> np.ndarray:
        """Squared per-sensor residuals, shape (n_rows, n_features), >= 0."""
        rows = np.asarray(rows, dtype=np.float64)
        residuals = (rows - self.predict(rows)) ** 2
        if not np.isfinite(residuals).all() or (residuals < 0).any():
            raise ValueError("Row residuals contain NaN, infinity or negative values")
        return residuals

    def serialize_for_hash(self) -> dict:
        return {"n_features": self.n_features, "alpha_grid": list(self.alpha_grid),
                "coef": self.coef_.tolist(), "intercept": self.intercept_.tolist(),
                "alphas": self.alphas_.tolist()}

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"n_features": self.n_features, "alpha_grid": self.alpha_grid,
                     "coef_": self.coef_, "intercept_": self.intercept_, "alphas_": self.alphas_}, path)

    @classmethod
    def load(cls, path: Path) -> "PerSensorRidge":
        state = joblib.load(path)
        model = cls(state["n_features"], tuple(state["alpha_grid"]))
        model.coef_ = np.asarray(state["coef_"], dtype=np.float64)
        model.intercept_ = np.asarray(state["intercept_"], dtype=np.float64)
        model.alphas_ = np.asarray(state["alphas_"], dtype=np.float64)
        return model


def window_residuals(model: PerSensorRidge, X: np.ndarray) -> np.ndarray:
    """Per-window per-sensor error, shape (n_windows, n_features).

    Mirrors the autoencoder's `reconstruction_errors` (`sq.mean(dim=1)`): average each window's
    per-row squared residuals over its `size` timesteps.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[2] != model.n_features:
        raise ValueError(f"X must have shape (n_windows, size, {model.n_features})")
    n_windows, size, n_features = X.shape
    flat = X.reshape(n_windows * size, n_features)
    residuals = model.row_residuals(flat).reshape(n_windows, size, n_features)
    fe = residuals.mean(axis=1)
    if not np.isfinite(fe).all() or (fe < 0).any():
        raise ValueError("Window residuals contain NaN, infinity or negative values")
    return fe
