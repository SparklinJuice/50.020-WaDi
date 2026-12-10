"""Train an LSTM autoencoder and freeze its threshold (no test data is read).

    python train_lstm_autoencoder.py --experiment lstm_ae_unsupervised
    python train_lstm_autoencoder.py --experiment lstm_ae_attack_informed
    python train_lstm_autoencoder.py --experiment lstm_ae_unsupervised --resume

Outputs (artifacts/<experiment>/): config.json, checkpoint.pt,
training_history.json, threshold.json, val_scores.csv.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models import lstm_autoencoder as lae

DEFAULTS = {
    "framework": "pytorch",
    "seed": 42,
    "window_size": 20,
    "window_stride": 1,
    "encoder_hidden": [128, 64],
    "latent_dim": 64,
    "decoder_hidden": [64, 128],
    "dropout": 0.1,
    "learning_rate": 1e-3,
    "batch_size": 128,
    "max_epochs": 100,
    "early_stopping_patience": 10,
    "lr_scheduler": {"type": "ReduceLROnPlateau", "factor": 0.5, "patience": 5},
    "grad_clip_max_norm": 1.0,
    "threshold_method": "percentile",
    "threshold_param": 99.0,
    "val_early_stop_fraction": 0.7,
    "loss": "mse",
    "rare_discrete_std_cutoff": 0.05,
    # v3 knobs; the defaults below reproduce v1/v2 exactly
    "clip_sigma": None,             # STEP 0
    "binary_actuators": False,      # STEP 2
    "threshold_blocks": 1,          # STEP 3
    "threshold_block_agg": "max",   # STEP 3
    "weight_decay": 0.0,            # STEP 5
    "input_noise": 0.0,             # STEP 5
}

FREEZE_DEPENDENT_FILES = ("threshold.json", "val_scores.csv", "test_scores.csv", "evaluation.json", "episodes.csv")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rare_discrete_features(experiment: lae.Experiment, feature_names: list[str], cutoff: float, root: Path) -> list[dict]:
    """Retained discrete features whose raw train std is below `cutoff`.

    Uses the structural `discrete` key (derived from tag suffixes) and the
    experiment's train-fitted scaler (StandardScaler.scale_ = raw train std).
    """
    config = json.loads((root / "data_exploration" / "wadi_feature_config.json").read_text(encoding="utf-8"))
    discrete = set(config.get("discrete", []))
    scaler_path = experiment.scaler_path
    scaler = joblib.load(scaler_path)
    if len(scaler.scale_) != len(feature_names):
        raise ValueError(f"Scaler at {scaler_path} does not match the feature list")
    return [
        {"feature": f, "train_std": float(s)}
        for f, s in zip(feature_names, scaler.scale_)
        if f in discrete and s < cutoff
    ]


def run_epoch(model, loader, device, optimizer=None, clip=None, input_noise=0.0) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for (batch,) in loader:
            batch = batch.to(device)
            # STEP 5: denoising-style regularisation (training only): reconstruct the clean
            # window from a noisy copy, so the model cannot just copy its input.
            noisy = batch + input_noise * torch.randn_like(batch) if training and input_noise > 0 else batch
            recon = model(noisy)
            # STEP 2: MSE on continuous features, BCE on binary ones (== plain MSE if none).
            loss = model.reconstruction_loss(recon, batch)  # labels never used
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
                optimizer.step()
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss became NaN or infinite")
            total += float(loss.item()) * len(batch)
            count += len(batch)
    return total / count


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train an LSTM autoencoder on normal WaDi windows")
    parser.add_argument("--experiment", choices=lae.EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=lae.ROOT)
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint.pt (invalidates the freeze)")
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda or auto")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threshold-param", type=float, default=None,
                        help="override the freeze percentile/param (default: the config value)")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    experiment = lae.get_experiment(args.experiment, root, args.seed)
    out = experiment.artifact_dir
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "checkpoint.pt"
    history_path = out / "training_history.json"

    cfg = dict(DEFAULTS)
    cfg["max_epochs"] = experiment.max_epochs
    cfg.update(experiment.config_overrides())  # v3: STEPs 0, 2, 3, 5 (empty for v1/v2)
    for key, value in (
        ("max_epochs", args.max_epochs),
        ("batch_size", args.batch_size),
        ("seed", args.seed),
        ("threshold_param", args.threshold_param),
    ):
        if value is not None:
            cfg[key] = value
    set_seeds(cfg["seed"])
    device = lae.resolve_device(args.device)

    # ---- data (train + validation only; the test split is never opened here)
    feature_names = lae.load_feature_names(experiment.feature_names_path)
    # STEP 0: clipping is applied on load, with the same +/- sigma for every sensor and split.
    train_df = lae.load_split(experiment.processed_dir, "train", feature_names, cfg["clip_sigma"])
    val_df = lae.load_split(experiment.processed_dir, "val", feature_names, cfg["clip_sigma"])
    if (train_df["label"] != 0).any():
        raise ValueError("Train split contains attack-labelled rows")
    size, stride = cfg["window_size"], cfg["window_stride"]
    if cfg.get("val_split") == "interleaved":  # wide_cal: held-out blocks spread over all 14 normal days
        train_df, early_df, thresh_df, split_info = lae.interleaved_split(train_df, val_df, size=size)
        split_info.update({"val_early_stop": {"rows": len(early_df)}, "val_threshold": {"rows": len(thresh_df)}})
    else:
        early_df, thresh_df, split_info = lae.split_validation(
            val_df, size=size, early_stop_fraction=cfg["val_early_stop_fraction"]
        )
    train_w = lae.build_windows(train_df, feature_names, size, stride, "train")
    early_w = lae.build_windows(early_df, feature_names, size, stride, "val_early_stop")
    thresh_w = lae.build_windows(thresh_df, feature_names, size, stride, "val_threshold")
    for name, w in (("val_early_stop", early_w), ("val_threshold", thresh_w)):
        if w.labels.any():
            raise ValueError(f"{name} contains attack windows")
    split_info["val_early_stop"]["windows"] = int(len(early_w.X))
    split_info["val_threshold"]["windows"] = int(len(thresh_w.X))
    # STEP 2: two-valued train columns (on/off status, alarms) get a probability head.
    binary_idx, binary_levels = [], []
    if cfg["binary_actuators"]:
        binary_idx, binary_levels = lae.detect_binary_features(train_df[feature_names].to_numpy())
        print(f"STEP 2: {len(binary_idx)} binary features modelled with BCE: "
              + ", ".join(feature_names[i] for i in binary_idx))
    clip_report = None
    if cfg["clip_sigma"] is not None:  # STEP 0: how much did the rule actually touch?
        raw_train = lae.load_split(experiment.processed_dir, "train", feature_names)
        raw_val = lae.load_split(experiment.processed_dir, "val", feature_names)
        clip_report = {
            "sigma": cfg["clip_sigma"],
            "train_clipped_fraction": lae.clipped_fraction(raw_train, feature_names, cfg["clip_sigma"]),
            "val_clipped_fraction": lae.clipped_fraction(raw_val, feature_names, cfg["clip_sigma"]),
        }
        del raw_train, raw_val
    del train_df, val_df, early_df, thresh_df

    n_features = len(feature_names)
    cfg.update(
        {
            "experiment": experiment.name,
            "version": experiment.version,
            "attack_informed": experiment.attack_informed,
            "score": experiment.score_settings(),
            "feature_count": n_features,
            "feature_names": feature_names,
            "feature_names_path": str(experiment.feature_names_path.relative_to(root)),
            "processed_dir": str(experiment.processed_dir.relative_to(root)),
            "device": str(device),
            "torch_version": torch.__version__,
            "train_windows": int(len(train_w.X)),
            "validation_split": split_info,
            "clip_report": clip_report,
            "binary_features": [feature_names[i] for i in binary_idx],
            "rare_discrete_features": rare_discrete_features(
                experiment, feature_names, cfg["rare_discrete_std_cutoff"], root
            ),
        }
    )

    model = lae.LSTMAutoencoder(
        n_features=n_features,
        seq_len=size,
        encoder_hidden=cfg["encoder_hidden"],
        latent_dim=cfg["latent_dim"],
        decoder_hidden=cfg["decoder_hidden"],
        dropout=cfg["dropout"],
        binary_idx=binary_idx,
        binary_levels=binary_levels,
    ).to(device)
    if cfg["weight_decay"] > 0:  # STEP 5
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg["lr_scheduler"]["factor"], patience=cfg["lr_scheduler"]["patience"]
    )
    if cfg["lr_scheduler"]["patience"] >= cfg["early_stopping_patience"]:
        raise ValueError("Scheduler patience must be smaller than early-stopping patience")

    start_epoch, best_val, stale = 0, float("inf"), 0
    history: list[dict] = []
    if args.resume:
        # Resuming invalidates the freeze: remove anything paired with the old checkpoint.
        for name in FREEZE_DEPENDENT_FILES:
            (out / name).unlink(missing_ok=True)
        checkpoint = lae.load_checkpoint(checkpoint_path, feature_names, experiment.name)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_val = checkpoint["best_val_loss"]
        stale = checkpoint.get("epochs_without_improvement", 0)
        if history_path.exists():
            history = json.loads(history_path.read_text())["epochs"]
            history = [h for h in history if h["epoch"] <= start_epoch]
        print(f"Resumed from epoch {start_epoch} (best val loss {best_val:.6f})")
    else:
        for name in FREEZE_DEPENDENT_FILES:
            (out / name).unlink(missing_ok=True)

    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_w.X)), batch_size=cfg["batch_size"], shuffle=True, generator=generator
    )
    early_loader = DataLoader(TensorDataset(torch.from_numpy(early_w.X)), batch_size=512, shuffle=False)

    print(
        f"Training {experiment.name}: {len(train_w.X):,} train windows, "
        f"{len(early_w.X):,} val_early_stop windows, {n_features} features, device={device}"
    )
    t0 = time.perf_counter()
    elapsed_before = history[-1]["elapsed_s"] if history else 0.0
    for epoch in range(start_epoch + 1, cfg["max_epochs"] + 1):
        if stale >= cfg["early_stopping_patience"]:
            break
        e0 = time.perf_counter()
        train_loss = run_epoch(
            model, train_loader, device, optimizer, cfg["grad_clip_max_norm"], cfg["input_noise"]
        )
        val_loss = run_epoch(model, early_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        improved = val_loss < best_val
        if improved:
            best_val, stale = val_loss, 0
        else:
            stale += 1
        if improved:
            lae.save_checkpoint(
                checkpoint_path, model, optimizer, scheduler, epoch, best_val, stale, cfg, feature_names, experiment.name
            )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": lr,
            "checkpoint_updated": improved,
            "epoch_s": time.perf_counter() - e0,
            "elapsed_s": elapsed_before + time.perf_counter() - t0,
        }
        history.append(record)
        history_path.write_text(
            json.dumps({"experiment": experiment.name, "epochs": history}, indent=2), encoding="utf-8"
        )
        print(
            f"epoch {epoch:3d}  train {train_loss:.6f}  val {val_loss:.6f}  lr {lr:.2e}  "
            f"{'*' if improved else ' '}  {record['epoch_s']:.1f}s"
        )

    stopped_early = stale >= cfg["early_stopping_patience"]
    # ---- restore best checkpoint, then (and only then) score val_threshold
    checkpoint = lae.load_checkpoint(checkpoint_path, feature_names, experiment.name)
    model = lae.model_from_checkpoint(checkpoint).to(device)
    print(f"Restored best checkpoint from epoch {checkpoint['epoch']} (val loss {checkpoint['best_val_loss']:.6f})")

    settings = experiment.score_settings()
    early_errors = None
    if settings["method"] != "mean_mse":
        early_errors = lae.reconstruction_errors(model, early_w.X, device=device)["feature_errors"]
    score_spec = lae.fit_score_spec(settings, early_errors)
    errors = lae.reconstruction_errors(model, thresh_w.X, device=device)
    # STEPs 1 + 4: top-k sensor score, then smoothing/persistence over consecutive windows
    scores = lae.score_windows(errors["feature_errors"], thresh_w.ends, score_spec)
    # STEP 3: one threshold per chronological block of normal windows, combined conservatively
    block_thresholds = None
    if cfg["threshold_blocks"] > 1:
        threshold, block_thresholds = lae.calibrate_threshold_blocks(
            scores, cfg["threshold_blocks"], cfg["threshold_method"], cfg["threshold_param"],
            cfg["threshold_block_agg"],
        )
    else:
        threshold = lae.calibrate_threshold(scores, cfg["threshold_method"], cfg["threshold_param"])
    stats = lae.score_statistics(scores)
    reference = None
    if score_spec["method"] != "mean_mse":
        ref_scores = lae.aggregate_scores(errors["feature_errors"], {"method": "mean_mse"})
        ref_threshold = lae.calibrate_threshold(ref_scores, cfg["threshold_method"], cfg["threshold_param"])
        reference = {
            "method": "mean_mse",
            "threshold": ref_threshold,
            "validation_alert_rate": float(np.mean(ref_scores >= ref_threshold)),
            "purpose": "attribution only: same checkpoint, version 1 score",
        }
    threshold_info = {
        "experiment": experiment.name,
        "method": cfg["threshold_method"],
        "param": cfg["threshold_param"],
        "threshold": threshold,
        "calibration_split": "val_threshold",
        "validation_scores": stats,
        "validation_alert_rate": float(np.mean(scores >= threshold)),
        "window_size": size,
        "window_stride": stride,
        "feature_count": n_features,
        "version": experiment.version,
        "score_aggregation": lae.describe_score(score_spec),
        "score": score_spec,
        "reference_mean_mse": reference,
        "threshold_blocks": (
            {"n_blocks": cfg["threshold_blocks"], "aggregate": cfg["threshold_block_agg"],
             "block_thresholds": block_thresholds}
            if block_thresholds else None
        ),
        "validation_split": split_info,
        "best_epoch": int(checkpoint["epoch"]),
        "best_val_early_stop_loss": float(checkpoint["best_val_loss"]),
        "stopped_early": stopped_early,
        "freeze": {
            "checkpoint_sha256": lae.sha256_file(checkpoint_path),
            "feature_list_sha256": lae.feature_list_hash(feature_names),
        },
    }
    (out / "threshold.json").write_text(json.dumps(threshold_info, indent=2), encoding="utf-8")
    lae.scores_frame(thresh_w.ends, thresh_w.labels, scores, errors["feature_errors"], feature_names).to_csv(
        out / "val_scores.csv", index=False
    )
    print(
        f"Threshold ({cfg['threshold_method']} {cfg['threshold_param']}) = {threshold:.6f} "
        f"from {stats['count']:,} val_threshold windows; frozen in {out / 'threshold.json'}"
    )
    return threshold_info


if __name__ == "__main__":
    main()
