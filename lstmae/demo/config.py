"""Demo settings. Secrets come from the repo-root .env (never committed, never logged)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

LSTMAE = Path(__file__).resolve().parents[1]
ROOT = LSTMAE.parent
if str(LSTMAE) not in sys.path:
    sys.path.insert(0, str(LSTMAE))
load_dotenv(ROOT / ".env")

EXPERIMENT = os.getenv("DEMO_EXPERIMENT", "lstm_ae_unsupervised_v3")
# The default (no DEMO_SEED) loads the in-place headline checkpoint, which is a consistent
# checkpoint/threshold pair since the seed-42 retrain. DEMO_SEED stays as an optional lever to point
# the demo at an alternate artifacts/<exp>_seed<N>/ run; it is not needed for the headline demo.
DEMO_SEED = int(os.getenv("DEMO_SEED")) if os.getenv("DEMO_SEED") else None
DEVICE = os.getenv("DEMO_DEVICE", "cpu")
DB_PATH = Path(os.getenv("DEMO_DB", str(LSTMAE / "demo" / "demo.sqlite")))
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "").strip() or "openai/gpt-4o-mini"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_SPEED = float(os.getenv("DEMO_SPEED", "40"))  # replay speed-up vs. real time (10 s per row)
EXPLAIN_AFTER_WINDOWS = int(os.getenv("DEMO_EXPLAIN_AFTER", "3"))
