"""Train the LSTM forecaster on normal WaDi windows and freeze its threshold (no test data is read).

    python train_lstm_forecaster.py --experiment lstm_fc_unsupervised_v3

Outputs (artifacts/<experiment>/): config.json, checkpoint.pt, training_history.json,
threshold.json, val_scores.csv  -- the same files, with the same meaning, as lstmae.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models import lstm_forecaster as lfc
from shared import ROOT, lae

DEFAULTS = {
    "framework": "pytorch", "seed": 42, "model": "lstm_forecaster",
    "input_steps": lfc.INPUT_STEPS, "window_size": lfc.WINDOW_SIZE, "window_stride": 1,
    "hidden": [128, 64], "learning_rate": 1e-3, "batch_size": 128, "max_epochs": 200,
    "early_stopping_patience": 10, "lr_scheduler": {"type": "ReduceLROnPlateau", "factor": 0.5, "patience": 5},
    "grad_clip_max_norm": 1.0, "threshold_method": "percentile", "threshold_param": 99.0, "loss": "mse+bce",
}
FREEZE_DEPENDENT_FILES = ("threshold.json", "val_scores.csv", "test_scores.csv", "evaluation.json", "episodes.csv")


def run_epoch(model, loader, device, optimizer=None, clip=None, input_noise=0.0) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for (batch,) in loader:
            batch = batch.to(device)
            x, y = batch[:, :-1], batch[:, -1]
            if training and input_noise > 0:  # STEP 5: noisy past, clean target
                x = x + input_noise * torch.randn_like(x)
            loss = model.forecast_loss(model(x), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
                optimizer.step()
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss became NaN or infinite")
            total += float(loss.item()) * len(batch)
            count += len(batch)
    return total / count


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train an LSTM forecaster on normal WaDi windows")
    parser.add_argument("--experiment", choices=lfc.EXPERIMENT_NAMES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint.pt (invalidates the freeze)")
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda or auto")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    exp = lfc.get_experiment(args.experiment, root)
    out = exp.artifact_dir
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path, history_path = out / "checkpoint.pt", out / "training_history.json"

    cfg = dict(DEFAULTS)
    cfg.update(exp.config_overrides())  # clip_sigma, binary_actuators, threshold_blocks, dropout, ... (STEPs 0,2,3,5)
    cfg["hidden"] = list(cfg.pop("encoder_hidden"))
    for unused in ("decoder_hidden", "latent_dim"):  # autoencoder-only settings
        cfg.pop(unused, None)
    for key, value in (("max_epochs", args.max_epochs), ("seed", args.seed)):
        if value is not None:
            cfg[key] = value
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = lae.resolve_device(args.device)

    # ---- data: train + validation only
    features = lae.load_feature_names(exp.feature_names_path)
    train_df = lae.load_split(exp.processed_dir, "train", features, cfg["clip_sigma"])   # STEP 0
    val_df = lae.load_split(exp.processed_dir, "val", features, cfg["clip_sigma"])
    if (train_df["label"] != 0).any():
        raise ValueError("Train split contains attack-labelled rows")
    size = cfg["window_size"]
    early_df, thresh_df, split_info = lae.split_validation(val_df, size=size,
                                                           early_stop_fraction=cfg["val_early_stop_fraction"])
    train_w = lae.build_windows(train_df, features, size, 1, "train")
    early_w = lae.build_windows(early_df, features, size, 1, "val_early_stop")
    thresh_w = lae.build_windows(thresh_df, features, size, 1, "val_threshold")
    split_info["val_early_stop"]["windows"], split_info["val_threshold"]["windows"] = len(early_w.X), len(thresh_w.X)
    binary_idx, binary_levels = [], []
    if cfg["binary_actuators"]:  # STEP 2
        binary_idx, binary_levels = lae.detect_binary_features(train_df[features].to_numpy())
        print(f"STEP 2: {len(binary_idx)} binary features modelled with BCE")
    del train_df, val_df, early_df, thresh_df

    cfg.update({"experiment": exp.name, "version": exp.version, "score": exp.score_settings(),
                "feature_count": len(features), "feature_names": features,
                "feature_names_path": str(exp.feature_names_path.relative_to(root)),
                "processed_dir": str(exp.processed_dir.relative_to(root)), "device": str(device),
                "torch_version": torch.__version__, "train_windows": int(len(train_w.X)),
                "validation_split": split_info, "binary_features": [features[i] for i in binary_idx]})

    model = lfc.LSTMForecaster(len(features), cfg["input_steps"], cfg["hidden"], cfg["dropout"],
                               binary_idx, binary_levels).to(device)
    optimizer = (torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
                 if cfg["weight_decay"] > 0 else torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg["lr_scheduler"]["factor"], patience=cfg["lr_scheduler"]["patience"])

    start_epoch, best_val, stale, history = 0, float("inf"), 0, []
    for name in FREEZE_DEPENDENT_FILES:
        (out / name).unlink(missing_ok=True)
    if args.resume:
        ckpt = lae.load_checkpoint(checkpoint_path, features, exp.name)
        model.load_state_dict(ckpt["model_state_dict"]); optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch, best_val, stale = ckpt["epoch"], ckpt["best_val_loss"], ckpt.get("epochs_without_improvement", 0)
        if history_path.exists():
            history = [h for h in json.loads(history_path.read_text())["epochs"] if h["epoch"] <= start_epoch]
        print(f"Resumed from epoch {start_epoch}")
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_w.X)), batch_size=cfg["batch_size"],
                              shuffle=True, generator=gen)
    early_loader = DataLoader(TensorDataset(torch.from_numpy(early_w.X)), batch_size=512, shuffle=False)
    print(f"Training {exp.name}: {len(train_w.X):,} train windows, {len(early_w.X):,} val_early_stop, "
          f"{len(features)} features, device={device}")
    t0, elapsed_before = time.perf_counter(), (history[-1]["elapsed_s"] if history else 0.0)
    for epoch in range(start_epoch + 1, cfg["max_epochs"] + 1):
        if stale >= cfg["early_stopping_patience"]:
            break
        e0 = time.perf_counter()
        train_loss = run_epoch(model, train_loader, device, optimizer, cfg["grad_clip_max_norm"], cfg["input_noise"])
        val_loss = run_epoch(model, early_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        improved = val_loss < best_val
        best_val, stale = (val_loss, 0) if improved else (best_val, stale + 1)
        if improved:
            lae.save_checkpoint(checkpoint_path, model, optimizer, scheduler, epoch, best_val, stale, cfg,
                                features, exp.name)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "learning_rate": lr,
                        "checkpoint_updated": improved, "epoch_s": time.perf_counter() - e0,
                        "elapsed_s": elapsed_before + time.perf_counter() - t0})
        history_path.write_text(json.dumps({"experiment": exp.name, "epochs": history}, indent=2), encoding="utf-8")
        print(f"epoch {epoch:3d}  train {train_loss:.6f}  val {val_loss:.6f}  lr {lr:.2e}  {'*' if improved else ' '}")

    # ---- restore best checkpoint, then (and only then) calibrate on val_threshold
    stopped_early = stale >= cfg["early_stopping_patience"]
    ckpt = lae.load_checkpoint(checkpoint_path, features, exp.name)
    model = lfc.model_from_checkpoint(ckpt).to(device)
    early_err = lfc.forecast_errors(model, early_w.X, device=device)["feature_errors"]
    spec = lae.fit_score_spec(exp.score_settings(), early_err)
    errors = lfc.forecast_errors(model, thresh_w.X, device=device)
    scores = lae.score_windows(errors["feature_errors"], thresh_w.ends, spec)        # STEPs 1 + 4
    if cfg["threshold_blocks"] > 1:                                                   # STEP 3
        threshold, block_thresholds = lae.calibrate_threshold_blocks(
            scores, cfg["threshold_blocks"], cfg["threshold_method"], cfg["threshold_param"], cfg["threshold_block_agg"])
    else:
        threshold, block_thresholds = lae.calibrate_threshold(scores, cfg["threshold_method"], cfg["threshold_param"]), None
    info = {"experiment": exp.name, "method": cfg["threshold_method"], "param": cfg["threshold_param"],
            "threshold": threshold, "calibration_split": "val_threshold",
            "validation_scores": lae.score_statistics(scores),
            "validation_alert_rate": float(np.mean(scores >= threshold)),
            "window_size": size, "input_steps": cfg["input_steps"], "window_stride": 1,
            "feature_count": len(features), "version": exp.version,
            "score_aggregation": lae.describe_score(spec), "score": spec, "reference_mean_mse": None,
            "validation_split": split_info, "best_epoch": int(ckpt["epoch"]),
            "best_val_early_stop_loss": float(ckpt["best_val_loss"]), "stopped_early": stopped_early,
            "threshold_blocks": ({"n_blocks": cfg["threshold_blocks"], "aggregate": cfg["threshold_block_agg"],
                                  "block_thresholds": block_thresholds} if block_thresholds else None),
            "freeze": {"checkpoint_sha256": lae.sha256_file(checkpoint_path),
                       "feature_list_sha256": lae.feature_list_hash(features)}}
    (out / "threshold.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    lae.scores_frame(thresh_w.ends, thresh_w.labels, scores, errors["feature_errors"], features).to_csv(
        out / "val_scores.csv", index=False)
    print(f"Threshold ({cfg['threshold_method']} {cfg['threshold_param']}, {cfg['threshold_blocks']} blocks) = "
          f"{threshold:.6f}; frozen in {out / 'threshold.json'}")
    return info


if __name__ == "__main__":
    main()
