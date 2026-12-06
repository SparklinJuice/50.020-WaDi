"""LSTM forecaster for WaDi: predict the next 10-second reading from the previous 20.

Same pipeline as the autoencoder (see ../../lstmae): same data, same clipping (STEP 0), binary
on/off handling (STEP 2), top-k per-sensor score (STEP 1), block thresholds (STEP 3) and
smoothing + persistence (STEP 4). Only the model and its error differ:

    autoencoder error  = how badly the window is *reconstructed*
    forecaster error   = how badly the *next step* is predicted from the past
                         (an attack that breaks cause and effect makes the prediction miss)

See specs/lstm-forecaster.md. Nothing here reads test labels.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from shared import ROOT, lae

EXPERIMENT_NAMES = ("lstm_fc_unsupervised_v3",)
INPUT_STEPS = 20          # past readings the model sees
WINDOW_SIZE = INPUT_STEPS + 1   # windows are cut one step longer: 20 inputs + 1 target


def get_experiment(name: str, root: Path | None = None) -> "lae.Experiment":
    """Same settings and data as `lstm_ae_unsupervised_v3`, but artifacts go to lstmfc/artifacts/<name>."""
    root = (root or ROOT).resolve()
    if name not in EXPERIMENT_NAMES:
        raise ValueError(f"Unknown experiment {name!r}; expected one of {EXPERIMENT_NAMES}")
    ae = lae.get_experiment("lstm_ae_unsupervised_v3", root)
    return dataclasses.replace(
        ae, name=name, artifact_dir=root / "lstmfc" / "artifacts" / name, encoder_hidden=(128, 64)
    )


class LSTMForecaster(nn.Module):
    """Stacked LSTM over the past `seq_len` steps -> linear head -> next step (all sensors)."""

    def __init__(
        self,
        n_features: int,
        seq_len: int = INPUT_STEPS,
        hidden: Sequence[int] = (128, 64),
        dropout: float = 0.3,
        binary_idx: Sequence[int] = (),
        binary_levels: Sequence[Sequence[float]] = (),
    ) -> None:
        super().__init__()
        if n_features < 1 or seq_len < 1 or len(hidden) < 1:
            raise ValueError("n_features, seq_len and hidden must be non-empty / positive")
        if len(binary_idx) != len(binary_levels):
            raise ValueError("binary_idx and binary_levels must have the same length")
        self.n_features, self.seq_len = n_features, seq_len
        self.hidden = tuple(int(h) for h in hidden)
        self.dropout_p = float(dropout)
        self.layers = nn.ModuleList()
        size = n_features
        for h in self.hidden:
            self.layers.append(nn.LSTM(size, h, batch_first=True))
            size = h
        self.dropout = nn.Dropout(self.dropout_p)
        self.head = nn.Linear(size, n_features)
        # STEP 2: two-valued features are predicted as probabilities (head outputs are logits)
        self.binary_idx = tuple(int(i) for i in binary_idx)
        self.binary_levels = tuple((float(lo), float(hi)) for lo, hi in binary_levels)
        levels = torch.tensor(self.binary_levels, dtype=torch.float32).reshape(-1, 2)
        self.register_buffer("_bin_idx", torch.tensor(self.binary_idx, dtype=torch.long), persistent=False)
        self.register_buffer("_bin_lo", levels[:, 0].clone(), persistent=False)
        self.register_buffer("_bin_hi", levels[:, 1].clone(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, features) -> raw prediction of the next step, (batch, features)."""
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.n_features:
            raise ValueError(f"Expected input (batch, {self.seq_len}, {self.n_features}), got {tuple(x.shape)}")
        h = x
        for i, layer in enumerate(self.layers):
            h, (h_n, _) = layer(h)
            if i < len(self.layers) - 1:
                h = self.dropout(h)
        return self.head(self.dropout(h_n[-1]))

    # ---- loss, errors, decoding (binary-aware, STEP 2)
    def _target(self, y: torch.Tensor) -> torch.Tensor:
        mid = ((self._bin_lo + self._bin_hi) / 2).to(y.dtype)
        return (y[:, self._bin_idx] > mid).to(y.dtype)

    def forecast_loss(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = (pred - y) ** 2
        if self.binary_idx:
            bce = nn.functional.binary_cross_entropy_with_logits(
                pred[:, self._bin_idx], self._target(y), reduction="none"
            )
            loss = loss.clone()
            loss[:, self._bin_idx] = bce
        return loss.mean()

    def feature_errors(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Per-sensor error (batch, features): squared error, or Brier error for binary sensors."""
        err = (pred - y) ** 2
        if self.binary_idx:
            err = err.clone()
            err[:, self._bin_idx] = (torch.sigmoid(pred[:, self._bin_idx]) - self._target(y)) ** 2
        return err

    def decode(self, pred: torch.Tensor) -> torch.Tensor:
        """Prediction in the standardised data space (binary logits -> expected value)."""
        if not self.binary_idx:
            return pred
        out = pred.clone()
        out[:, self._bin_idx] = self._bin_lo + torch.sigmoid(pred[:, self._bin_idx]) * (self._bin_hi - self._bin_lo)
        return out

    def architecture(self) -> dict:
        arch = {"n_features": self.n_features, "seq_len": self.seq_len, "hidden": list(self.hidden),
                "dropout": self.dropout_p}
        if self.binary_idx:
            arch["binary_idx"] = list(self.binary_idx)
            arch["binary_levels"] = [list(level) for level in self.binary_levels]
        return arch


def model_from_checkpoint(checkpoint: dict) -> LSTMForecaster:
    model = LSTMForecaster(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


@torch.no_grad()
def forecast_errors(
    model: LSTMForecaster, X: np.ndarray, batch_size: int = 512, device: torch.device | str = "cpu"
) -> dict[str, np.ndarray]:
    """X: windows of WINDOW_SIZE steps (n, 21, F). Returns per-sensor next-step errors, shape (n, F)."""
    if X.ndim != 3 or X.shape[1] != model.seq_len + 1:
        raise ValueError(f"X must have shape (n_windows, {model.seq_len + 1}, n_features)")
    device = torch.device(device)
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
        out.append(model.feature_errors(model(batch[:, :-1]), batch[:, -1]).cpu().numpy())
    fe = np.concatenate(out).astype(np.float64) if out else np.zeros((0, model.n_features))
    if not np.isfinite(fe).all() or (fe < 0).any():
        raise ValueError("Forecast errors contain NaN, infinity or negative values")
    return {"feature_errors": fe, "score": fe.mean(axis=1)}
