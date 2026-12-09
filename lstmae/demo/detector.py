"""Streaming detector: one 10-second row in, one scored window out.

Uses the frozen checkpoint, score spec and threshold of an experiment, and reproduces the offline
pipeline exactly: clip (STEP 0) -> window -> per-sensor errors incl. binary Brier error (STEP 2)
-> top-k score (STEP 1) -> trailing mean + trailing minimum (STEP 4). Labels are never seen here.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from models import lstm_autoencoder as lae

from . import config

EPS = 1e-8


class StreamingDetector:
    def __init__(self, experiment: str, root: Path, device: str = "cpu"):
        self.exp = lae.get_experiment(experiment, root, seed=config.DEMO_SEED)
        out = self.exp.artifact_dir
        self.features = lae.load_feature_names(self.exp.feature_names_path)
        info = json.loads((out / "threshold.json").read_text())
        lae.verify_freeze(info, out / "checkpoint.pt", self.features)
        ckpt = lae.load_checkpoint(out / "checkpoint.pt", self.features, self.exp.name)
        self.device = lae.resolve_device(device)
        self.model = lae.model_from_checkpoint(ckpt).to(self.device).eval()
        self.threshold = float(info["threshold"])
        self.spec = info.get("score", {"method": "mean_mse"})
        self.size = int(info["window_size"])
        self.smooth = int(self.spec.get("smooth_windows", 1))
        self.persist = int(self.spec.get("persist_windows", 1))
        self.clip_sigma = self.exp.clip_sigma
        self.scaler = joblib.load(self.exp.scaler_path)
        meta_path = out / "ui" / "sensor_metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else []
        self.meta = {m["tag"]: m for m in meta}
        self.err_p99 = np.array(
            [max(self.meta.get(f, {}).get("normal_error_p99", 1.0), EPS) for f in self.features]
        )
        self.reset()

    def reset(self) -> None:
        self.buffer: deque = deque(maxlen=self.size)
        self.raw_hist: deque = deque(maxlen=max(self.smooth, 1))
        self.smooth_hist: deque = deque(maxlen=max(self.persist, 1))
        self.last_ts: pd.Timestamp | None = None

    def summary(self) -> dict:
        return {
            "experiment": self.exp.name, "threshold": self.threshold, "window_size": self.size,
            "feature_count": len(self.features), "score": lae.describe_score(self.spec),
            "clip_sigma": self.clip_sigma,
        }

    @torch.no_grad()
    def push(self, ts: pd.Timestamp, row: np.ndarray) -> dict | None:
        """`row` is one standardised, unclipped 10-s reading (feature order = self.features)."""
        ts = pd.Timestamp(ts)
        if self.last_ts is not None and (ts - self.last_ts).total_seconds() != lae.STEP_SECONDS:
            self.reset()  # data gap: windows never span it (same rule as offline)
        self.last_ts = ts
        clipped = np.clip(row, -self.clip_sigma, self.clip_sigma) if self.clip_sigma else row
        self.buffer.append(clipped.astype(np.float32))
        if len(self.buffer) < self.size:
            return None
        x = torch.from_numpy(np.stack(self.buffer)[None]).to(self.device)
        recon = self.model(x)
        fe = self.model.timestep_errors(x, recon).mean(dim=1)[0].cpu().numpy().astype(np.float64)
        expected_std = self.model.decode(recon)[0, -1].cpu().numpy()
        raw = float(lae.aggregate_scores(fe[None], self.spec)[0])
        self.raw_hist.append(raw)
        smoothed = float(np.mean(self.raw_hist))
        self.smooth_hist.append(smoothed)
        score = float(np.min(self.smooth_hist))
        actual = self.scaler.inverse_transform(row[None].astype(np.float64))[0]
        expected = self.scaler.inverse_transform(expected_std[None].astype(np.float64))[0]
        contrib = lae.feature_contributions(fe[None], self.spec)[0]
        return {
            "ts": ts, "score": score, "raw_score": raw, "threshold": self.threshold,
            "alerted": bool(score >= self.threshold), "severity": score / self.threshold,
            "feature_errors": fe, "contributions": contrib, "actual": actual, "expected": expected,
        }

    def top_sensors(self, res: dict, k: int = 5) -> list[dict]:
        """Sensors that drive the window score, in the shape the UI's `llm_context` uses."""
        order = np.argsort(res["contributions"])[::-1][:k]
        out = []
        for i in order:
            tag = self.features[i]
            m = self.meta.get(tag, {})
            lo_hi = m.get("typical_range")
            a, e = float(res["actual"][i]), float(res["expected"][i])
            outside = None
            if lo_hi and m.get("kind") == "continuous":
                width = lo_hi[1] - lo_hi[0]
                outside = bool(a < lo_hi[0] - 0.05 * width or a > lo_hi[1] + 0.05 * width)
            out.append({
                "tag": tag, "stage": m.get("stage"), "instrument_name": m.get("instrument_name"),
                "signal_name": m.get("signal_name"), "kind": m.get("kind"),
                "error_vs_normal_p99": float(res["feature_errors"][i] / self.err_p99[i]),
                "actual_at_peak": a, "expected_at_peak": e,
                "typical_range": lo_hi, "outside_typical_range": outside,
            })
        return out
