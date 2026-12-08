"""LSTM autoencoder for WaDi window reconstruction, plus the helpers the
training and evaluation scripts share (data checks, scoring, thresholds,
episodes, export, checkpoints).

See specs/lstm-autoencoder.md. Nothing here reads test labels; evaluation-only
helpers (episodes, metrics, catalogue matching) take labels as arguments and are
called only after the freeze by evaluate_lstm_autoencoder.py.
"""

from __future__ import annotations

import hashlib
import json
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

import preprocess

ROOT = Path(__file__).resolve().parents[2]
META_COLUMNS = ("timestamp", "label", "segment_id")
STEP_SECONDS = 10


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Experiment:
    name: str
    processed_dir: Path
    artifact_dir: Path
    feature_names_path: Path
    scaler_path: Path
    attack_informed: bool
    version: str = "v1"
    max_epochs: int = 100
    score_method: str = "mean_mse"
    score_cap: float | None = None
    score_eps: float = 1e-8
    # ---- v3 settings (all inert for v1/v2: the defaults reproduce the old behaviour)
    clip_sigma: float | None = None        # STEP 0: clip standardised inputs to +/- clip_sigma
    score_topk: int | None = None          # STEP 1: score = mean of the k largest per-sensor errors
    score_norm_quantile: float | None = None  # STEP 1: normalise per-sensor errors by this val quantile
    score_norm_floor: float = 1e-3            # STEP 1: ...but never by less than this (flat sensors)
    binary_actuators: bool = False         # STEP 2: BCE head for two-valued (on/off) sensors
    threshold_blocks: int = 1              # STEP 3: calibrate on several chronological blocks
    threshold_block_agg: str = "max"       # STEP 3: how block thresholds are combined
    val_early_stop_fraction: float = 0.7   # STEP 3: smaller => longer threshold-calibration window
    val_split: str = "chronological"       # "interleaved": early-stop + calibration blocks spread over all 14 days
    smooth_windows: int = 1                # STEP 4: trailing mean over this many windows
    persist_windows: int = 1               # STEP 4: score must stay high for this many windows
    dropout: float = 0.1                   # STEP 5
    encoder_hidden: tuple = (128, 64)      # STEP 5
    decoder_hidden: tuple = (64, 128)      # STEP 5
    latent_dim: int = 64                   # STEP 5
    weight_decay: float = 0.0              # STEP 5
    input_noise: float = 0.0               # STEP 5: denoising-style Gaussian noise on training inputs

    def score_settings(self) -> dict:
        settings = {"method": self.score_method, "cap": self.score_cap, "eps": self.score_eps}
        if self.score_topk:
            settings["topk"] = int(self.score_topk)  # STEP 1
        if self.score_norm_quantile:
            settings["norm_quantile"] = float(self.score_norm_quantile)  # STEP 1
            settings["norm_floor"] = float(self.score_norm_floor)
        if self.smooth_windows > 1:
            settings["smooth_windows"] = int(self.smooth_windows)  # STEP 4
        if self.persist_windows > 1:
            settings["persist_windows"] = int(self.persist_windows)  # STEP 4
        return settings

    def config_overrides(self) -> dict:
        """Training-config values this experiment changes relative to the v1 defaults."""
        if self.version != "v3":
            return {}
        return {
            "clip_sigma": self.clip_sigma,
            "binary_actuators": self.binary_actuators,
            "threshold_blocks": self.threshold_blocks,
            "threshold_block_agg": self.threshold_block_agg,
            "val_early_stop_fraction": self.val_early_stop_fraction,
            "val_split": self.val_split,
            "dropout": self.dropout,
            "encoder_hidden": list(self.encoder_hidden),
            "decoder_hidden": list(self.decoder_hidden),
            "latent_dim": self.latent_dim,
            "weight_decay": self.weight_decay,
            "input_noise": self.input_noise,
        }


BASE_EXPERIMENTS = ("lstm_ae_unsupervised", "lstm_ae_attack_informed")
# Training-side ablations of v3 (each switches ONE of STEPs 0/2/5 back to its v1/v2 behaviour).
# Scoring-side steps (1, 3, 4) are ablated on a fixed checkpoint by ablation.py instead.
ABLATIONS = {
    "no_clip": {"clip_sigma": None},                                           # STEP 0 off
    "no_binary": {"binary_actuators": False},                                  # STEP 2 off
    "no_reg": {"dropout": 0.1, "encoder_hidden": (128, 64), "decoder_hidden": (64, 128),
               "weight_decay": 0.0, "input_noise": 0.0},                       # STEP 5 off
    # not an ablation of a step: same model and score, but the held-out normal data (early stopping and
    # threshold calibration) is spread across all 14 days instead of sitting at the end
    "wide_cal": {"val_split": "interleaved"},
}
EXPERIMENT_NAMES = (
    BASE_EXPERIMENTS
    + tuple(f"{n}_v2" for n in BASE_EXPERIMENTS)
    + tuple(f"{n}_v3" for n in BASE_EXPERIMENTS)
    + tuple(f"lstm_ae_unsupervised_v3_{a}" for a in ABLATIONS)
)

# Version 2 settings, fixed before any v2 run (specs/lstm-autoencoder.md, "Version 2").
V2_SETTINGS = {
    "version": "v2",
    "max_epochs": 200,
    "score_method": "normalized_clipped_mean",
    "score_cap": 100.0,
    "score_eps": 1e-8,
}


# Version 3: the five fixes agreed after the v2 diagnosis (see specs/lstm-autoencoder.md, "Version 3").
V3_SETTINGS = {
    "version": "v3",
    "max_epochs": 200,
    # STEP 1: per-sensor normalised error, mean of the top-k sensors (not all ~85)
    "score_method": "topk_normalized",
    "score_cap": 100.0,
    "score_eps": 1e-8,
    "score_topk": 5,
    # The first v3 run normalised by the validation MEDIAN error. For on/off alarm sensors that median
    # is ~0, so any flip, and even normal noise, hit the cap of 100 and the top-5 score saturated
    # (threshold == 100, FPR 84%). A high quantile with a floor keeps normal windows near 1.
    "score_norm_quantile": 0.99,
    "score_norm_floor": 1e-3,
    # STEP 0: clip every standardised sensor (train statistics) to +/- 5
    "clip_sigma": 5.0,
    # STEP 2: on/off sensors get their own BCE head and Brier-style error
    "binary_actuators": True,
    # STEP 3: 4 chronological calibration blocks, take the largest block threshold;
    #         50/50 early-stop/threshold split gives a longer calibration window
    "threshold_blocks": 4,
    "threshold_block_agg": "max",
    "val_early_stop_fraction": 0.5,
    # STEP 4: 1-minute trailing mean, then 30 s of consecutive high scores before alerting
    "smooth_windows": 6,
    "persist_windows": 3,
    # STEP 5: smaller network, more dropout, weight decay, denoising noise
    "dropout": 0.3,
    "encoder_hidden": (96, 64),
    "decoder_hidden": (64, 96),
    "latent_dim": 64,
    "weight_decay": 1e-4,
    "input_noise": 0.05,
}


DEFAULT_SEED = 42


def get_experiment(name: str, root: Path | None = None, seed: int | None = None) -> Experiment:
    """`seed` other than 42 writes to artifacts/<name>_seed<seed>/ so repeated runs never overwrite each other."""
    exp = _get_experiment(name, root)
    if seed is not None and seed != DEFAULT_SEED:
        exp = dataclasses.replace(exp, artifact_dir=exp.artifact_dir.with_name(f"{exp.name}_seed{seed}"))
    return exp


def _get_experiment(name: str, root: Path | None = None) -> Experiment:
    root = (root or ROOT).resolve()
    if name not in EXPERIMENT_NAMES:
        raise ValueError(f"Unknown experiment {name!r}; expected one of {EXPERIMENT_NAMES}")
    ablation = next((a for a in ABLATIONS if name.endswith(f"_v3_{a}")), None)
    if ablation:
        base = name.removesuffix(f"_v3_{ablation}")
        extra = {**V3_SETTINGS, **ABLATIONS[ablation]}
    else:
        base = name.removesuffix("_v3").removesuffix("_v2")
        extra = V3_SETTINGS if name.endswith("_v3") else V2_SETTINGS if name.endswith("_v2") else {}
    if base == "lstm_ae_unsupervised":
        processed_dir, prep_artifacts = preprocess.output_paths(root, "unsupervised")
        attack_informed = False
    else:
        processed_dir, prep_artifacts = preprocess.output_paths(root, "default")
        attack_informed = True
    return Experiment(
        name=name,
        processed_dir=processed_dir,
        artifact_dir=root / "lstmae" / "artifacts" / name,
        feature_names_path=prep_artifacts / "feature_names.json",
        scaler_path=prep_artifacts / "scaler.joblib",
        attack_informed=attack_informed,
        **extra,
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class LSTMAutoencoder(nn.Module):
    """Two-layer LSTM encoder -> latent vector -> two-layer LSTM decoder.

    The latent vector is repeated across the sequence and fed as the decoder
    input; a time-distributed linear layer maps every decoder step back to the
    feature space.
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int = 20,
        encoder_hidden: Sequence[int] = (128, 64),
        latent_dim: int = 64,
        decoder_hidden: Sequence[int] = (64, 128),
        dropout: float = 0.1,
        binary_idx: Sequence[int] = (),
        binary_levels: Sequence[Sequence[float]] = (),
    ) -> None:
        super().__init__()
        if n_features < 1 or seq_len < 1:
            raise ValueError("n_features and seq_len must be positive")
        if len(encoder_hidden) < 1 or len(decoder_hidden) < 1:
            raise ValueError("encoder_hidden and decoder_hidden need at least one layer")
        self.n_features = n_features
        self.seq_len = seq_len
        self.encoder_hidden = tuple(int(h) for h in encoder_hidden)
        self.decoder_hidden = tuple(int(h) for h in decoder_hidden)
        self.latent_dim = int(latent_dim)
        self.dropout_p = float(dropout)

        self.encoder = nn.ModuleList()
        in_size = n_features
        for hidden in self.encoder_hidden:
            self.encoder.append(nn.LSTM(in_size, hidden, batch_first=True))
            in_size = hidden
        self.to_latent = nn.Linear(in_size, self.latent_dim)

        self.decoder = nn.ModuleList()
        in_size = self.latent_dim
        for hidden in self.decoder_hidden:
            self.decoder.append(nn.LSTM(in_size, hidden, batch_first=True))
            in_size = hidden
        self.dropout = nn.Dropout(self.dropout_p)
        self.output = nn.Linear(in_size, n_features)

        # STEP 2: two-valued (on/off) features are modelled as probabilities. Their decoder
        # outputs are logits; `binary_levels[i] = (low, high)` are the two standardised values.
        if len(binary_idx) != len(binary_levels):
            raise ValueError("binary_idx and binary_levels must have the same length")
        if any(not 0 <= int(i) < n_features for i in binary_idx):
            raise ValueError("binary_idx contains an out-of-range feature index")
        self.binary_idx = tuple(int(i) for i in binary_idx)
        self.binary_levels = tuple((float(lo), float(hi)) for lo, hi in binary_levels)
        levels = torch.tensor(self.binary_levels, dtype=torch.float32).reshape(-1, 2)
        self.register_buffer("_bin_idx", torch.tensor(self.binary_idx, dtype=torch.long), persistent=False)
        self.register_buffer("_bin_lo", levels[:, 0].clone(), persistent=False)
        self.register_buffer("_bin_hi", levels[:, 1].clone(), persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.encoder):
            h, (h_n, _) = layer(h)
            if i < len(self.encoder) - 1:
                h = self.dropout(h)
        return self.to_latent(h_n[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.n_features:
            raise ValueError(
                f"Expected input (batch, {self.seq_len}, {self.n_features}), got {tuple(x.shape)}"
            )
        latent = self.encode(x)
        h = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        for i, layer in enumerate(self.decoder):
            h, _ = layer(h)
            if i < len(self.decoder) - 1:
                h = self.dropout(h)
        reconstruction = self.output(h)  # applied to every timestep
        if reconstruction.shape != x.shape:
            raise RuntimeError(
                f"Reconstruction shape {tuple(reconstruction.shape)} differs from input {tuple(x.shape)}"
            )
        return reconstruction

    # ---- STEP 2: loss, errors and decoding that understand binary features ----------
    def _binary_target(self, x: torch.Tensor) -> torch.Tensor:
        mid = ((self._bin_lo + self._bin_hi) / 2).to(x.dtype)
        return (x[:, :, self._bin_idx] > mid).to(x.dtype)

    def reconstruction_loss(self, recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """MSE on continuous features, BCE-with-logits on binary ones; equal weight per feature."""
        loss = (recon - x) ** 2
        if self.binary_idx:
            bce = nn.functional.binary_cross_entropy_with_logits(
                recon[:, :, self._bin_idx], self._binary_target(x), reduction="none"
            )
            loss = loss.clone()
            loss[:, :, self._bin_idx] = bce
        return loss.mean()

    def timestep_errors(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Squared error (b, T, F); for binary features the Brier error (p - target)^2 in [0, 1]."""
        err = (x - recon) ** 2
        if self.binary_idx:
            prob = torch.sigmoid(recon[:, :, self._bin_idx])
            err = err.clone()
            err[:, :, self._bin_idx] = (prob - self._binary_target(x)) ** 2
        return err

    def decode(self, recon: torch.Tensor) -> torch.Tensor:
        """Map raw decoder outputs to the standardised data space (binary logits -> expected value)."""
        if not self.binary_idx:
            return recon
        out = recon.clone()
        prob = torch.sigmoid(recon[:, :, self._bin_idx])
        out[:, :, self._bin_idx] = self._bin_lo + prob * (self._bin_hi - self._bin_lo)
        return out

    def architecture(self) -> dict:
        arch = {
            "n_features": self.n_features,
            "seq_len": self.seq_len,
            "encoder_hidden": list(self.encoder_hidden),
            "latent_dim": self.latent_dim,
            "decoder_hidden": list(self.decoder_hidden),
            "dropout": self.dropout_p,
        }
        if self.binary_idx:  # only written when used, so v1/v2 checkpoints are unchanged
            arch["binary_idx"] = list(self.binary_idx)
            arch["binary_levels"] = [list(level) for level in self.binary_levels]
        return arch


def resolve_device(name: str = "cpu") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- #
# Data loading and validation
# --------------------------------------------------------------------------- #
def load_feature_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Feature list not found: {path}")
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path} must contain a non-empty list of feature names")
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"Duplicate feature names in {path}: {duplicates}")
    return names


def check_feature_columns(df: pd.DataFrame, feature_names: Sequence[str], split: str) -> None:
    """Fail unless the split's feature columns equal the frozen list, in order."""
    missing_meta = [c for c in META_COLUMNS if c not in df.columns]
    if missing_meta:
        raise ValueError(f"{split}: missing required columns {missing_meta}")
    columns = [c for c in df.columns if c not in META_COLUMNS]
    if columns == list(feature_names):
        return
    missing = [c for c in feature_names if c not in columns]
    extra = [c for c in columns if c not in feature_names]
    raise ValueError(
        f"{split}: feature columns do not match the frozen feature list "
        f"(missing={missing}, extra={extra}, same_set_wrong_order={not missing and not extra})"
    )


def clip_frame(df: pd.DataFrame, feature_names: Sequence[str], sigma: float | None) -> pd.DataFrame:
    """STEP 0: clip standardised features to +/- sigma (the scaler was fit on train only).

    The same rule is applied to every sensor and every split; no limit is learned from
    validation or test data. Returns a copy; `sigma=None` returns the frame unchanged.
    """
    if sigma is None:
        return df
    if sigma <= 0:
        raise ValueError("clip sigma must be positive")
    out = df.copy()
    out[list(feature_names)] = out[list(feature_names)].clip(lower=-sigma, upper=sigma)
    return out


def clipped_fraction(df: pd.DataFrame, feature_names: Sequence[str], sigma: float) -> float:
    values = df[list(feature_names)].to_numpy()
    return float(np.mean(np.abs(values) > sigma))


def detect_binary_features(values: np.ndarray, max_levels: int = 2) -> tuple[list[int], list[list[float]]]:
    """STEP 2: columns of (clipped, standardised) *train* data with exactly two distinct values."""
    idx, levels = [], []
    for j in range(values.shape[1]):
        uniq = np.unique(np.round(values[:, j].astype(np.float64), 6))
        if len(uniq) == max_levels:
            idx.append(j)
            levels.append([float(uniq[0]), float(uniq[-1])])
    return idx, levels


def load_split(
    processed_dir: Path, split: str, feature_names: Sequence[str], clip_sigma: float | None = None
) -> pd.DataFrame:
    path = processed_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Processed split not found: {path}. Run preprocess.py (with --mode unsupervised for Model 1)."
        )
    df = pd.read_parquet(path)
    check_feature_columns(df, feature_names, split)
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{split}: timestamps are not sorted")
    if df["timestamp"].isna().any():
        raise ValueError(f"{split}: timestamps contain NaT")
    if not set(pd.unique(df["label"])).issubset({0, 1}):
        raise ValueError(f"{split}: labels must be 0/1")
    return clip_frame(df, feature_names, clip_sigma)  # STEP 0 (no-op when clip_sigma is None)


def assert_windows_within_segments(df: pd.DataFrame, ends: pd.DatetimeIndex, size: int) -> None:
    """Every window must span exactly `size` contiguous rows of one segment."""
    if len(ends) == 0:
        return
    position = pd.Series(np.arange(len(df)), index=pd.DatetimeIndex(df["timestamp"]))
    if not position.index.is_unique:
        raise ValueError("Duplicate timestamps in split")
    end_pos = position.loc[ends].to_numpy()
    start_pos = end_pos - (size - 1)
    if (start_pos < 0).any():
        raise ValueError("Window starts before the split")
    seg = df["segment_id"].to_numpy()
    ts = df["timestamp"].to_numpy()
    span = (ts[end_pos] - ts[start_pos]) / np.timedelta64(1, "s")
    if (seg[start_pos] != seg[end_pos]).any() or (span != (size - 1) * STEP_SECONDS).any():
        raise ValueError("A window crosses a segment boundary or a timestamp gap")


@dataclass
class Windows:
    X: np.ndarray
    labels: np.ndarray
    ends: pd.DatetimeIndex


def build_windows(df: pd.DataFrame, feature_names: Sequence[str], size: int, stride: int, split: str) -> Windows:
    """Window one split with preprocess.make_windows and validate the result."""
    check_feature_columns(df, feature_names, split)
    df = df[["timestamp", "label", "segment_id", *feature_names]]
    X, y, ends = preprocess.make_windows(df, size=size, stride=stride)
    if len(X) == 0:
        raise ValueError(f"{split}: no usable windows (size={size})")
    if X.shape[1:] != (size, len(feature_names)):
        raise ValueError(f"{split}: window tensor has shape {X.shape}, expected (n, {size}, {len(feature_names)})")
    if not np.isfinite(X).all():
        raise ValueError(f"{split}: window values contain NaN or infinity")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{split}: window labels must be 0/1")
    assert_windows_within_segments(df, ends, size)
    return Windows(X=X, labels=y, ends=ends)


def interleaved_split(
    train: pd.DataFrame,
    val: pd.DataFrame,
    size: int = 20,
    n_periods: int = 10,
    fractions: tuple[float, float, float] = (0.65, 0.12, 0.23),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Re-cut ALL normal data so that held-out blocks come from every part of the 14 days.

    The normal rows (train + val, in time order) are divided into `n_periods` equal periods. In each
    period the first 65% is training data, then 12% early-stopping data, then 23% threshold-calibration
    data, with `size - 1` rows dropped between parts so that no window overlaps two parts. Returns
    (train, early_stop, calibration, info); calibration windows then span the whole recording, so the
    threshold has seen every operating period, not just the last day and a half.
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    full = pd.concat([train, val]).sort_values("timestamp").reset_index(drop=True)
    if (full["label"] != 0).any():
        raise ValueError("Normal data contains attack-labelled rows")
    n, buf = len(full), size - 1
    bounds = np.linspace(0, n, n_periods + 1).astype(int)
    parts: list[list[pd.DataFrame]] = [[], [], []]
    spans = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        length = b - a
        c1 = a + int(length * fractions[0])
        c2 = c1 + int(length * fractions[1])
        cuts = [(a, c1), (c1 + buf, c2), (c2 + buf, b)]
        for k, (lo, hi) in enumerate(cuts):
            if hi - lo > 0:
                parts[k].append(full.iloc[lo:hi])
        spans.append({"period_start": str(full["timestamp"].iloc[a]), "period_end": str(full["timestamp"].iloc[b - 1])})
    frames = []
    for chunks in parts:
        frame = pd.concat(chunks).reset_index(drop=True)
        frame, _, _ = preprocess.drop_short_segments(frame, size)
        frames.append(frame)
    info = {"split": "interleaved", "n_periods": n_periods, "fractions": list(fractions), "buffer_rows": buf,
            "rows": {"train": len(frames[0]), "val_early_stop": len(frames[1]), "val_threshold": len(frames[2])},
            "periods": spans}
    return frames[0], frames[1], frames[2], info


def split_validation(
    val: pd.DataFrame,
    size: int = 20,
    early_stop_fraction: float = 0.7,
    snap_tolerance: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split validation rows chronologically into val_early_stop / val_threshold.

    If a segment boundary lies within `snap_tolerance` of the target split point,
    split there (no buffer needed: windows never cross segments). Otherwise split
    mid-segment and discard `size - 1` rows between the two parts. Short segments
    left at either edge are dropped before windowing.
    """
    if not 0 < early_stop_fraction < 1:
        raise ValueError("early_stop_fraction must be in (0, 1)")
    if (val["label"] != 0).any():
        raise ValueError("Validation split contains attack-labelled rows")
    val = val.sort_values("timestamp").reset_index(drop=True)
    n = len(val)
    target = int(n * early_stop_fraction)
    seg = val["segment_id"].to_numpy()
    boundaries = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    snapped = False
    if len(boundaries):
        nearest = int(boundaries[np.argmin(np.abs(boundaries - target))])
        if abs(nearest - target) <= int(n * snap_tolerance):
            target, snapped = nearest, True
    buffer_rows = 0 if snapped else size - 1
    early = val.iloc[:target]
    threshold = val.iloc[target + buffer_rows:]
    early, _, _ = preprocess.drop_short_segments(early, size)
    threshold, _, _ = preprocess.drop_short_segments(threshold, size)
    if early.empty or threshold.empty:
        raise ValueError("Validation sub-split left no usable rows in one part")
    info = {
        "early_stop_fraction": early_stop_fraction,
        "split_at_segment_boundary": snapped,
        "buffer_rows": buffer_rows,
        "val_early_stop": {
            "start": str(early["timestamp"].iloc[0]),
            "end": str(early["timestamp"].iloc[-1]),
            "rows": int(len(early)),
        },
        "val_threshold": {
            "start": str(threshold["timestamp"].iloc[0]),
            "end": str(threshold["timestamp"].iloc[-1]),
            "rows": int(len(threshold)),
        },
    }
    if early["timestamp"].iloc[-1] >= threshold["timestamp"].iloc[0]:
        raise RuntimeError("Validation sub-splits overlap in time")
    return early, threshold, info


# --------------------------------------------------------------------------- #
# Reconstruction scores
# --------------------------------------------------------------------------- #
@torch.no_grad()
def reconstruction_errors(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Return per-window score and per-feature errors (timestamp order preserved)."""
    if X.ndim != 3:
        raise ValueError("X must have shape (n_windows, size, n_features)")
    device = torch.device(device)
    model.eval()
    feature_errors, last_step, max_timestep = [], [], []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
        recon = model(batch)
        if recon.shape != batch.shape:
            raise RuntimeError(f"Reconstruction shape {tuple(recon.shape)} != input {tuple(batch.shape)}")
        if hasattr(model, "timestep_errors"):  # STEP 2: Brier error for binary features
            sq = model.timestep_errors(batch, recon)  # (b, T, F)
        else:
            sq = (batch - recon) ** 2  # (b, T, F)
        feature_errors.append(sq.mean(dim=1).cpu().numpy())
        last_step.append(sq[:, -1, :].mean(dim=1).cpu().numpy())
        max_timestep.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    fe = np.concatenate(feature_errors).astype(np.float64)
    result = {
        "score": fe.mean(axis=1),  # == mean over all timesteps and features
        "feature_errors": fe,
        "last_step_error": np.concatenate(last_step).astype(np.float64),
        "max_feature_error": fe.max(axis=1),
        "max_timestep_error": np.concatenate(max_timestep).astype(np.float64),
    }
    for key, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Reconstruction {key} contains NaN or infinity")
        if (values < 0).any():
            raise ValueError(f"Reconstruction {key} is negative")
    return result


SCORE_METHODS = ("mean_mse", "normalized_clipped_mean", "topk_normalized", "stage_topk_max")


def stage_of(tag: str) -> str:
    """Plant stage from a WaDi tag prefix: '2B_AIT_002_PV' -> '2B', '1_P_001_STATUS' -> '1', else 'other'."""
    import re
    m = re.match(r"^(\d+[A-Z]?)_", tag)
    return m.group(1) if m else "other"


def stage_groups(feature_names: Sequence[str]) -> tuple[list[str], list[list[int]]]:
    """Feature indices per plant stage (sorted stage names)."""
    stages: dict[str, list[int]] = {}
    for i, tag in enumerate(feature_names):
        stages.setdefault(stage_of(tag), []).append(i)
    names = sorted(stages)
    return names, [stages[n] for n in names]


def _stage_scores(feature_errors: np.ndarray, spec: dict) -> np.ndarray:
    """Per-stage score = mean of that stage's k largest normalised sensor errors, shape (n, n_stages)."""
    normalised = np.minimum(np.asarray(feature_errors, dtype=np.float64) / _scales(spec), spec["cap"])
    k = int(spec["stage_topk"])
    cols = []
    for idx in spec["groups"]:
        sub = normalised[:, idx]
        kk = min(k, sub.shape[1])
        cols.append(np.sort(sub, axis=1)[:, -kk:].mean(axis=1))
    return np.stack(cols, axis=1)


def _scales(spec: dict) -> np.ndarray:
    """Per-sensor normalisers: quantile scales when the spec has them, else validation medians."""
    return np.asarray(spec.get("feature_scales", spec["feature_medians"]), dtype=np.float64)


def fit_score_spec(settings: dict, early_stop_feature_errors: np.ndarray | None = None) -> dict:
    """Freeze the score definition. Normalisers come from val_early_stop only."""
    method = settings["method"]
    if method not in SCORE_METHODS:
        raise ValueError(f"Unknown score method {method!r}; expected one of {SCORE_METHODS}")
    spec = {"method": method}
    if method in ("normalized_clipped_mean", "topk_normalized", "stage_topk_max"):
        if early_stop_feature_errors is None or len(early_stop_feature_errors) == 0:
            raise ValueError("normalized_clipped_mean needs val_early_stop feature errors")
        eps = float(settings["eps"])
        medians = np.maximum(np.median(early_stop_feature_errors, axis=0), eps)
        spec.update(
            {
                "cap": float(settings["cap"]),
                "eps": eps,
                "median_source": "val_early_stop",
                "feature_medians": [float(m) for m in medians],
            }
        )
        q = settings.get("norm_quantile")
        if method == "stage_topk_max":  # needs the quantile scales: force them on
            q = q or 0.99
        if method in ("topk_normalized", "stage_topk_max") and q:  # STEP 1: robust per-sensor scale (see V3_SETTINGS note)
            floor = float(settings.get("norm_floor", eps))
            scales = np.maximum(np.quantile(early_stop_feature_errors, float(q), axis=0), floor)
            spec.update({"norm_quantile": float(q), "norm_floor": floor,
                         "feature_scales": [float(v) for v in scales]})
    if method == "topk_normalized":  # STEP 1
        k = int(settings.get("topk") or 0)
        if k < 1:
            raise ValueError("topk_normalized needs settings['topk'] >= 1")
        spec["topk"] = k
    if method == "stage_topk_max":  # subsystem score: worst plant stage, each stage scaled to ~1 on normal data
        groups = settings.get("groups")
        if not groups or int(settings.get("stage_topk") or 0) < 1:
            raise ValueError("stage_topk_max needs settings['groups'] and settings['stage_topk'] >= 1")
        spec.update({"stage_topk": int(settings["stage_topk"]), "groups": [list(map(int, g)) for g in groups],
                     "stage_names": list(settings.get("stage_names", range(len(groups))))})
        ss = _stage_scores(early_stop_feature_errors, spec)
        floor = float(settings.get("stage_norm_floor", 0.1))
        spec["stage_scales"] = [float(v) for v in np.maximum(np.quantile(ss, float(q), axis=0), floor)]
    for key in ("smooth_windows", "persist_windows"):  # STEP 4
        if settings.get(key, 1) > 1:
            spec[key] = int(settings[key])
    return spec


def aggregate_scores(feature_errors: np.ndarray, spec: dict | None = None) -> np.ndarray:
    """Window score from per-feature errors under a frozen score spec."""
    spec = spec or {"method": "mean_mse"}
    feature_errors = np.asarray(feature_errors, dtype=np.float64)
    if spec["method"] == "mean_mse":
        scores = feature_errors.mean(axis=1)
    elif spec["method"] == "normalized_clipped_mean":
        medians = np.asarray(spec["feature_medians"], dtype=np.float64)
        if medians.shape != (feature_errors.shape[1],):
            raise ValueError("Score normalisers do not match the feature count")
        scores = feature_contributions(feature_errors, spec).mean(axis=1)
    elif spec["method"] == "topk_normalized":  # STEP 1
        medians = _scales(spec)
        if medians.shape != (feature_errors.shape[1],):
            raise ValueError("Score normalisers do not match the feature count")
        normalised = np.minimum(feature_errors / medians, spec["cap"])
        k = min(int(spec["topk"]), normalised.shape[1])
        scores = np.sort(normalised, axis=1)[:, -k:].mean(axis=1)
    elif spec["method"] == "stage_topk_max":  # subsystem score
        scores = (_stage_scores(feature_errors, spec) / np.asarray(spec["stage_scales"])).max(axis=1)
    else:
        raise ValueError(f"Unknown score method {spec['method']!r}")
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinity")
    return scores


def feature_contributions(feature_errors: np.ndarray, spec: dict | None = None) -> np.ndarray:
    """Per-feature terms whose mean is the window score (for attribution)."""
    spec = spec or {"method": "mean_mse"}
    feature_errors = np.asarray(feature_errors, dtype=np.float64)
    if spec["method"] == "mean_mse":
        return feature_errors
    medians = _scales(spec)
    normalised = np.minimum(feature_errors / medians, spec["cap"])
    if spec["method"] == "stage_topk_max":  # attribute the score to the worst stage's top sensors
        ss = _stage_scores(feature_errors, spec) / np.asarray(spec["stage_scales"])
        score, worst = ss.max(axis=1), ss.argmax(axis=1)
        n_feat, k = normalised.shape[1], int(spec["stage_topk"])
        out = np.zeros_like(normalised)
        for r in range(len(normalised)):
            idx = np.asarray(spec["groups"][worst[r]])
            top = idx[np.argsort(normalised[r, idx])[-min(k, len(idx)):]]
            w = normalised[r, top]
            out[r, top] = (w / w.sum() if w.sum() > 0 else 1 / len(top)) * score[r] * n_feat
        return out
    if spec["method"] == "topk_normalized":  # STEP 1: keep only the top-k sensors, rescaled so that
        k = min(int(spec["topk"]), normalised.shape[1])  # the mean over features equals the score
        keep = np.zeros_like(normalised, dtype=bool)
        top = np.argpartition(normalised, -k, axis=1)[:, -k:]
        np.put_along_axis(keep, top, True, axis=1)
        return np.where(keep, normalised, 0.0) * (normalised.shape[1] / k)
    return normalised


def describe_score(spec: dict) -> str:
    if spec["method"] == "mean_mse":
        return "mean squared error over all timesteps and features"
    if "feature_scales" in spec:
        base = (f"min(feature_error / max(p{spec['norm_quantile'] * 100:g}_val_early_stop, "
                f"{spec['norm_floor']:g}), {spec['cap']:g})")
    else:
        base = f"min(feature_error / max(median_val_early_stop, {spec['eps']:g}), {spec['cap']:g})"
    if spec["method"] == "stage_topk_max":
        text = (f"max over plant stages of (mean of the stage's {spec['stage_topk']} largest per-sensor values of "
                f"{base}, divided by its validation p99)")
    elif spec["method"] == "topk_normalized":
        text = f"mean of the {spec['topk']} largest per-sensor values of {base}"
    else:
        text = f"mean over features of {base}"
    if spec.get("smooth_windows", 1) > 1:
        text += f"; trailing mean over {spec['smooth_windows']} windows"
    if spec.get("persist_windows", 1) > 1:
        text += f"; trailing minimum over {spec['persist_windows']} windows (persistence)"
    return text


def temporal_scores(
    scores: np.ndarray,
    ends: pd.DatetimeIndex,
    smooth: int = 1,
    persist: int = 1,
    step_seconds: int = STEP_SECONDS,
) -> np.ndarray:
    """STEP 4: smooth the score, then require it to stay high.

    Trailing mean over `smooth` windows, then trailing minimum over `persist` windows,
    both restricted to runs of consecutive windows (no averaging across data gaps).
    Because the minimum of the smoothed score is >= t exactly when every one of the last
    `persist` smoothed scores is >= t, thresholding the result *is* "alert only after N
    consecutive high windows", so thresholds and ROC/PR metrics need no changes.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if smooth <= 1 and persist <= 1:
        return scores.copy()
    ends = pd.DatetimeIndex(ends)
    if len(ends) != len(scores):
        raise ValueError("ends and scores must have the same length")
    if len(scores) == 0:
        return scores.copy()
    ns = ends.values.astype("datetime64[ns]").astype(np.int64)  # unit-independent (pandas 3 may use us)
    gap = np.diff(ns) != int(step_seconds) * 1_000_000_000
    run_id = np.concatenate([[0], np.cumsum(gap)])
    out = np.empty_like(scores)
    for run in np.unique(run_id):
        idx = np.flatnonzero(run_id == run)
        series = pd.Series(scores[idx])
        series = series.rolling(max(smooth, 1), min_periods=1).mean()
        series = series.rolling(max(persist, 1), min_periods=1).min()
        out[idx] = series.to_numpy()
    return out


def score_windows(feature_errors: np.ndarray, ends: pd.DatetimeIndex, spec: dict | None = None) -> np.ndarray:
    """Final per-window alert score: aggregate sensors (STEP 1), then smooth/persist (STEP 4)."""
    spec = spec or {"method": "mean_mse"}
    raw = aggregate_scores(feature_errors, spec)
    return temporal_scores(raw, ends, spec.get("smooth_windows", 1), spec.get("persist_windows", 1))


@torch.no_grad()
def reconstruct_last_step(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Reconstruction of each window's final timestep, shape (n_windows, n_features)."""
    device = torch.device(device)
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
        recon = model(batch)
        if hasattr(model, "decode"):  # STEP 2: binary logits -> expected standardised value
            recon = model.decode(recon)
        out.append(recon[:, -1, :].cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
THRESHOLD_METHODS = ("percentile", "mean_plus_std", "median_plus_mad")
DEFAULT_THRESHOLD_PARAMS = {"percentile": 99.0, "mean_plus_std": 3.0, "median_plus_mad": 3.0}
MAD_NORMAL_SCALE = 1.4826


def score_statistics(scores: np.ndarray) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    median = float(np.median(scores))
    return {
        "count": int(len(scores)),
        "mean": float(scores.mean()),
        "std": float(scores.std(ddof=0)),
        "median": median,
        "mad": float(np.median(np.abs(scores - median))),
        "min": float(scores.min()),
        "max": float(scores.max()),
    }


def calibrate_threshold(scores: np.ndarray, method: str = "percentile", param: float | None = None) -> float:
    """Threshold from normal validation scores only."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Threshold calibration received empty validation scores")
    if not np.isfinite(scores).all():
        raise ValueError("Validation scores contain NaN or infinity")
    if method not in THRESHOLD_METHODS:
        raise ValueError(f"Unknown threshold method {method!r}; expected one of {THRESHOLD_METHODS}")
    param = DEFAULT_THRESHOLD_PARAMS[method] if param is None else float(param)
    if method == "percentile":
        if not 0 < param < 100:
            raise ValueError("percentile must be in (0, 100)")
        return float(np.percentile(scores, param))
    if method == "mean_plus_std":
        return float(scores.mean() + param * scores.std(ddof=0))
    median = np.median(scores)
    mad = np.median(np.abs(scores - median)) * MAD_NORMAL_SCALE
    return float(median + param * mad)


BLOCK_AGGREGATIONS = ("max", "median", "mean")


def calibrate_threshold_blocks(
    scores: np.ndarray,
    n_blocks: int,
    method: str = "percentile",
    param: float | None = None,
    aggregate: str = "max",
) -> tuple[float, list[float]]:
    """STEP 3: one threshold per chronological block of normal scores, then combine.

    A single slice can miss an operating mode; with several blocks the threshold has to
    cover the noisiest one (`max`). Returns (threshold, per-block thresholds).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if aggregate not in BLOCK_AGGREGATIONS:
        raise ValueError(f"Unknown block aggregation {aggregate!r}; expected one of {BLOCK_AGGREGATIONS}")
    if n_blocks < 1 or n_blocks > len(scores):
        raise ValueError("n_blocks must be between 1 and the number of validation scores")
    per_block = [calibrate_threshold(b, method, param) for b in np.array_split(scores, n_blocks)]
    combine = {"max": np.max, "median": np.median, "mean": np.mean}[aggregate]
    return float(combine(per_block)), [float(t) for t in per_block]


# --------------------------------------------------------------------------- #
# Hashing / freeze
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_list_hash(feature_names: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(feature_names)).encode("utf-8")).hexdigest()


def verify_freeze(threshold_info: dict, checkpoint_path: Path, feature_names: Sequence[str]) -> None:
    """Fail if threshold.json is not paired with this checkpoint and feature list."""
    freeze = threshold_info.get("freeze", {})
    actual_ckpt = sha256_file(checkpoint_path)
    actual_features = feature_list_hash(feature_names)
    if freeze.get("checkpoint_sha256") != actual_ckpt:
        raise ValueError(
            "threshold.json was not produced from the current checkpoint.pt "
            "(checkpoint SHA-256 mismatch); re-run training/calibration"
        )
    if freeze.get("feature_list_sha256") != actual_features:
        raise ValueError("threshold.json feature-list SHA-256 does not match the current feature list")


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: Path,
    model: LSTMAutoencoder,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
    epochs_without_improvement: int,
    config: dict,
    feature_names: Sequence[str],
    experiment: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "experiment": experiment,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_loss": float(best_val_loss),
            "epoch": int(epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
            "architecture": model.architecture(),
            "config": config,
            "feature_names": list(feature_names),
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, feature_names: Sequence[str], experiment: str | None = None) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if list(checkpoint.get("feature_names", [])) != list(feature_names):
        raise ValueError("Checkpoint feature names do not match the current frozen feature list")
    if checkpoint.get("architecture", {}).get("n_features") != len(feature_names):
        raise ValueError("Checkpoint configuration does not match the current feature count")
    if experiment is not None and checkpoint.get("experiment") != experiment:
        raise ValueError(
            f"Checkpoint belongs to experiment {checkpoint.get('experiment')!r}, not {experiment!r}"
        )
    return checkpoint


def model_from_checkpoint(checkpoint: dict) -> LSTMAutoencoder:
    model = LSTMAutoencoder(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def scores_frame(
    ends: pd.DatetimeIndex,
    labels: np.ndarray,
    scores: np.ndarray,
    feature_errors: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    if feature_errors.shape != (len(scores), len(feature_names)):
        raise ValueError("feature_errors shape does not match scores and feature names")
    frame = pd.DataFrame(feature_errors, columns=[f"err_{f}" for f in feature_names])
    frame.insert(0, "score", scores)
    frame.insert(0, "label", np.asarray(labels, dtype=np.int8))
    frame.insert(0, "timestamp", pd.DatetimeIndex(ends))
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("Score export is not timestamp-ordered")
    numeric = frame.drop(columns=["timestamp"]).to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Score export contains NaN or infinity")
    return frame


# --------------------------------------------------------------------------- #
# Evaluation (post-freeze only)
# --------------------------------------------------------------------------- #
def find_episodes(labels: np.ndarray, ends: pd.DatetimeIndex) -> list[dict]:
    """Group contiguous attack-labelled windows into episodes.

    Contiguity also requires consecutive window-end timestamps, so a run broken
    by a segment gap counts as two episodes.
    """
    labels = np.asarray(labels).astype(int)
    ends = pd.DatetimeIndex(ends)
    episodes = []
    start = None
    for i, value in enumerate(labels):
        contiguous = (
            i > 0 and (ends[i] - ends[i - 1]) == pd.Timedelta(seconds=STEP_SECONDS)
        )
        if value == 1 and (start is None or not contiguous):
            if start is not None:
                episodes.append((start, i - 1))
            start = i
        elif value != 1 and start is not None:
            episodes.append((start, i - 1))
            start = None
    if start is not None:
        episodes.append((start, len(labels) - 1))
    return [
        {
            "episode": k + 1,
            "first_index": int(a),
            "last_index": int(b),
            "first_window_end": ends[a],
            "last_window_end": ends[b],
            "windows": int(b - a + 1),
        }
        for k, (a, b) in enumerate(episodes)
    ]


def evaluate_episodes(
    labels: np.ndarray, predictions: np.ndarray, ends: pd.DatetimeIndex
) -> list[dict]:
    predictions = np.asarray(predictions).astype(bool)
    ends = pd.DatetimeIndex(ends)
    results = []
    for ep in find_episodes(labels, ends):
        hits = np.flatnonzero(predictions[ep["first_index"]: ep["last_index"] + 1])
        detected = bool(len(hits))
        delay = None
        first_alert = None
        if detected:
            first_alert = ends[ep["first_index"] + int(hits[0])]
            delay = float((first_alert - ep["first_window_end"]).total_seconds())
        results.append(
            {
                **ep,
                "detected": detected,
                "first_alert": first_alert,
                "detection_delay_s": delay,
                "alerted_windows": int(len(hits)),
            }
        )
    return results


def match_catalogue(
    episodes: Sequence[dict],
    catalogue: pd.DataFrame,
    test_timestamps: pd.DatetimeIndex,
    size: int,
) -> list[dict]:
    """Report every catalogue attack against the observed labelled episodes.

    An episode's attacked rows span [first_window_end, last_window_end - (size-1)*10s].
    Overlap is reported as-is: no merging or reconciling of counts.
    """
    test_timestamps = pd.DatetimeIndex(test_timestamps)
    present = set(test_timestamps)
    rows = []
    for _, attack in catalogue.iterrows():
        start = pd.Timestamp(attack["start"])
        end = start + pd.Timedelta(minutes=float(attack["duration_min"]))
        matched = []
        for ep in episodes:
            ep_start = ep["first_window_end"]
            ep_end = ep["last_window_end"] - pd.Timedelta(seconds=(size - 1) * STEP_SECONDS)
            if ep_start <= end and ep_end >= start:
                matched.append(ep)
        bins = pd.date_range(start.floor(f"{STEP_SECONDS}s"), end.floor(f"{STEP_SECONDS}s"), freq=f"{STEP_SECONDS}s")
        missing_bins = int(sum(b not in present for b in bins))
        delays = [ep["detection_delay_s"] for ep in matched if ep.get("detected")]
        rows.append(
            {
                "attack": attack["attack"],
                "catalogue_start": str(start),
                "catalogue_end": str(end),
                "matched_episodes": [ep["episode"] for ep in matched],
                "detected": any(ep.get("detected") for ep in matched) if matched else False,
                "detection_delay_s": min(delays) if delays else None,
                "rows_missing_from_test_split": missing_bins,
                "note": (
                    "no labelled episode overlaps this catalogue interval" if not matched
                    else "several labelled episodes overlap this catalogue interval" if len(matched) > 1
                    else ""
                ),
            }
        )
    matched_ids = {e for r in rows for e in r["matched_episodes"]}
    for ep in episodes:
        if ep["episode"] not in matched_ids:
            rows.append(
                {
                    "attack": None,
                    "catalogue_start": None,
                    "catalogue_end": None,
                    "matched_episodes": [ep["episode"]],
                    "detected": bool(ep.get("detected")),
                    "detection_delay_s": ep.get("detection_delay_s"),
                    "rows_missing_from_test_split": None,
                    "note": "labelled episode with no catalogue entry",
                }
            )
    return rows


def window_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    predictions = scores >= threshold
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    fn = int(np.sum(~predictions & (labels == 1)))
    tn = int(np.sum(~predictions & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both_classes = len(np.unique(labels)) == 2
    return {
        "windows": int(len(labels)),
        "attack_windows": int(labels.sum()),
        "normal_windows": int((labels == 0).sum()),
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "pr_auc": float(average_precision_score(labels, scores)) if both_classes else None,
        "precision": precision,
        "recall": recall,
        "attack_window_recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "alert_count": int(predictions.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "point_adjust": False,
    }
