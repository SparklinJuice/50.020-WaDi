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

    def score_settings(self) -> dict:
        return {"method": self.score_method, "cap": self.score_cap, "eps": self.score_eps}


BASE_EXPERIMENTS = ("lstm_ae_unsupervised", "lstm_ae_attack_informed")
EXPERIMENT_NAMES = BASE_EXPERIMENTS + tuple(f"{n}_v2" for n in BASE_EXPERIMENTS)

# Version 2 settings, fixed before any v2 run (specs/lstm-autoencoder.md, "Version 2").
V2_SETTINGS = {
    "version": "v2",
    "max_epochs": 200,
    "score_method": "normalized_clipped_mean",
    "score_cap": 100.0,
    "score_eps": 1e-8,
}


def get_experiment(name: str, root: Path | None = None) -> Experiment:
    root = (root or ROOT).resolve()
    if name not in EXPERIMENT_NAMES:
        raise ValueError(f"Unknown experiment {name!r}; expected one of {EXPERIMENT_NAMES}")
    base = name.removesuffix("_v2")
    extra = V2_SETTINGS if name.endswith("_v2") else {}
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

    def architecture(self) -> dict:
        return {
            "n_features": self.n_features,
            "seq_len": self.seq_len,
            "encoder_hidden": list(self.encoder_hidden),
            "latent_dim": self.latent_dim,
            "decoder_hidden": list(self.decoder_hidden),
            "dropout": self.dropout_p,
        }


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


def load_split(processed_dir: Path, split: str, feature_names: Sequence[str]) -> pd.DataFrame:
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
    return df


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


SCORE_METHODS = ("mean_mse", "normalized_clipped_mean")


def fit_score_spec(settings: dict, early_stop_feature_errors: np.ndarray | None = None) -> dict:
    """Freeze the score definition. Normalisers come from val_early_stop only."""
    method = settings["method"]
    if method not in SCORE_METHODS:
        raise ValueError(f"Unknown score method {method!r}; expected one of {SCORE_METHODS}")
    spec = {"method": method}
    if method == "normalized_clipped_mean":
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
    medians = np.asarray(spec["feature_medians"], dtype=np.float64)
    return np.minimum(feature_errors / medians, spec["cap"])


def describe_score(spec: dict) -> str:
    if spec["method"] == "mean_mse":
        return "mean squared error over all timesteps and features"
    return (
        f"mean over features of min(feature_error / max(median_val_early_stop, {spec['eps']:g}), {spec['cap']:g})"
    )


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
        out.append(model(batch)[:, -1, :].cpu().numpy())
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
