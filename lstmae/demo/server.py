"""Live-replay demo backend.

    cd lstmae && uvicorn demo.server:app --port 8000      # dashboard at http://localhost:8000

Replays the recorded WaDi test split as if it were a live feed, scores it with the frozen detector,
stores windows and alerts in SQLite, asks OpenRouter to explain alerts, and pushes everything to
browsers over a WebSocket. This is a REPLAY of recorded data and the UI says so.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import chat as chat_mod
from . import config
from .alerts import AlertTracker
from .chat import chat
from .db import Store
from .detector import StreamingDetector
from .explain import explain
from models import lstm_autoencoder as lae

STATIC = Path(__file__).parent / "static"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatBody(BaseModel):
    # Either a single user message, or a full multi-turn history (messages wins when both are set).
    message: str | None = None
    messages: list[ChatMessage] = []
    context: dict | None = None  # the selected alert's llm_context, used to ground the reply


class StartBody(BaseModel):
    lead_seconds: int = 900          # begin this long before the first labelled attack
    start_timestamp: str | None = None
    speed: float = config.DEFAULT_SPEED
    eval_mode: bool = False


class Demo:
    def __init__(self):
        self.store = Store(config.DB_PATH)
        self.clients: set[WebSocket] = set()
        self.idx, self.running, self.speed, self.eval_mode = 0, False, config.DEFAULT_SPEED, False
        self.run_id, self.tracker, self.task = 0, None, None
        self.recent: list[dict] = []
        # The detector needs a frozen checkpoint whose SHA matches threshold.json. If that check
        # fails (e.g. the gitignored checkpoint is being regenerated), we still start the server so
        # /api/chat, /api/meta and the UI work; detector-dependent endpoints return 503 until the
        # checkpoint is restored. verify_freeze stays intact — we only avoid crashing startup.
        self.detector: StreamingDetector | None = None
        self.detector_error: str | None = None
        try:
            self.detector = StreamingDetector(config.EXPERIMENT, config.ROOT, config.DEVICE)
            feats = self.detector.features
            df = lae.load_split(self.detector.exp.processed_dir, "test", feats)  # raw, unclipped
            self.ts = pd.DatetimeIndex(df["timestamp"])
            self.labels = df["label"].to_numpy()
            self.values = df[feats].to_numpy(np.float64)
            self.first_attack = int(np.argmax(self.labels == 1))
        except Exception as exc:
            self.detector = None
            self.detector_error = f"{type(exc).__name__}: {exc}"
            self.ts = pd.DatetimeIndex([])
            print(
                "WARNING: streaming detector unavailable — chat and UI still work, but replay/"
                f"streaming endpoints are disabled. Reason: {self.detector_error}"
            )

    def require_detector(self) -> StreamingDetector:
        """Return the live detector or raise 503 so a missing checkpoint never crashes the app."""
        if self.detector is None:
            raise HTTPException(
                503,
                "detector unavailable: checkpoint/threshold mismatch — regenerate the checkpoint. "
                f"({self.detector_error})",
            )
        return self.detector

    # ---------------- messaging
    async def broadcast(self, msg: dict) -> None:
        dead = []
        for ws in self.clients:
            try:
                await ws.send_text(json.dumps(msg, default=str))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def explain_alert(self, alert_id: int, context: dict) -> None:
        text, source = await explain(context)
        self.store.update_alert(alert_id, explanation=text, explanation_source=source)
        await self.broadcast({"type": "explanation", "alert_id": alert_id, "text": text, "source": source})

    # ---------------- replay
    def begin(self, body: StartBody) -> dict:
        detector = self.require_detector()
        if body.start_timestamp:
            start = int(self.ts.searchsorted(pd.Timestamp(body.start_timestamp)))
        else:
            start = max(0, self.first_attack - body.lead_seconds // lae.STEP_SECONDS)
        self.idx, self.speed, self.eval_mode = start, body.speed, body.eval_mode
        detector.reset()
        self.run_id = self.store.new_run(detector.exp.name, str(self.ts[start]), body.speed)
        self.tracker = AlertTracker(self.store, detector, self.run_id)
        self.running = True
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.loop())
        return {"run_id": self.run_id, "start_timestamp": str(self.ts[start]), "speed": self.speed}

    async def loop(self) -> None:
        while self.idx < len(self.ts):
            if not self.running:
                await asyncio.sleep(0.1)
                continue
            i = self.idx
            res = await asyncio.to_thread(self.detector.push, self.ts[i], self.values[i])
            self.idx += 1
            gt = int(self.labels[i])
            if res is not None:
                self.store.add_window(self.run_id, str(res["ts"]), res["score"], res["raw_score"],
                                      res["threshold"], res["alerted"], gt)
                events = self.tracker.update(res, gt)
                msg = {"type": "reading", "ts": str(res["ts"]), "score": res["score"],
                       "threshold": res["threshold"], "severity": res["severity"], "alerted": res["alerted"],
                       "top": [{"tag": s["tag"], "x": round(s["error_vs_normal_p99"], 1)}
                               for s in self.detector.top_sensors(res, 5)]}
                if self.eval_mode:
                    msg["gt_label"] = gt  # evaluation overlay only; never sent to the LLM
                await self.broadcast(msg)
                for ev in events:
                    if ev["type"] == "explain_due":
                        asyncio.create_task(self.explain_alert(ev["alert_id"], ev["context"]))
                    else:
                        await self.broadcast(ev)
            await asyncio.sleep(lae.STEP_SECONDS / max(self.speed, 0.1))
        if self.tracker:
            for ev in self.tracker.close():
                if ev["type"] == "explain_due":
                    asyncio.create_task(self.explain_alert(ev["alert_id"], ev["context"]))
                else:
                    await self.broadcast(ev)
        self.running = False
        await self.broadcast({"type": "finished"})


demo: Demo | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global demo
    demo = Demo()
    # Warm the dataset/evaluation summary cache so the chat's analytical scope is ready without a
    # per-request disk read. Never fatal: if artifacts are missing the chat just has no dataset scope.
    chat_mod.get_evaluation_summary()
    yield
    if demo.task:
        demo.task.cancel()


app = FastAPI(title="WaDi LSTM-AE live replay demo", lifespan=lifespan)


@app.get("/api/meta")
def meta():
    """Serve metadata even when the detector is down, so chat/UI can report status and run offline."""
    common = {"openrouter_configured": bool(config.OPENROUTER_API_KEY),
              "openrouter_model": config.OPENROUTER_MODEL, "replay": True}
    if demo.detector is None:
        return {**common, "detector_available": False, "detector_error": demo.detector_error,
                "features": [], "rows": 0}
    return {**demo.detector.summary(), "features": demo.detector.features,
            "rows": len(demo.ts), "first_attack_ts": str(demo.ts[demo.first_attack]),
            "detector_available": True, **common}


@app.get("/api/state")
def state():
    demo.require_detector()
    return {"running": demo.running, "speed": demo.speed, "run_id": demo.run_id, "eval_mode": demo.eval_mode,
            "position": str(demo.ts[min(demo.idx, len(demo.ts) - 1)]), "progress": demo.idx / len(demo.ts)}


@app.post("/api/replay/start")
async def start(body: StartBody = StartBody()):
    return demo.begin(body)


@app.post("/api/replay/pause")
def pause():
    demo.running = False
    return state()


@app.post("/api/replay/resume")
def resume():
    demo.running = True
    return state()


class SpeedBody(BaseModel):
    speed: float


@app.post("/api/replay/speed")
def set_speed(body: SpeedBody):
    demo.speed = max(0.1, body.speed)
    return state()


class EvalBody(BaseModel):
    enabled: bool


@app.post("/api/eval_mode")
def set_eval(body: EvalBody):
    demo.eval_mode = body.enabled
    return state()


@app.get("/api/alerts")
def list_alerts(run_id: int | None = None):
    alerts = demo.store.alerts(run_id or demo.run_id or None)
    if not demo.eval_mode:  # hide the answer key unless evaluation mode is on
        for a in alerts:
            a.pop("gt_overlap", None)
    return alerts


@app.get("/api/alerts/{alert_id}")
def get_alert(alert_id: int):
    a = demo.store.alert(alert_id)
    if not a:
        raise HTTPException(404, "no such alert")
    if not demo.eval_mode:
        a.pop("gt_overlap", None)
    return a


@app.post("/api/chat")
async def chat_endpoint(body: ChatBody):
    """Interactive LLM chat for the GUI. Grounds the reply in the selected alert context when given.

    Does not touch the replay detector, so the GUI can chat about static alerts.json exports while
    the backend runs. Works offline (template reply) when no OPENROUTER_API_KEY is configured.
    """
    messages = [m.model_dump() for m in body.messages]
    if not messages and body.message:
        messages = [{"role": "user", "content": body.message}]
    if not messages:
        raise HTTPException(400, "provide 'message' or a non-empty 'messages' list")
    text, source = await chat(messages, body.context)
    return {"reply": text, "source": source}


@app.get("/api/windows")
def windows(limit: int = 500):
    return demo.store.windows(demo.run_id, limit) if demo.run_id else []


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    demo.clients.add(socket)
    try:
        while True:
            await socket.receive_text()  # keep-alive; the server only pushes
    except WebSocketDisconnect:
        demo.clients.discard(socket)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
