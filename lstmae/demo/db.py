"""SQLite store for the demo: one row per scored window, one row per alert."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    run_id INTEGER NOT NULL, ts TEXT NOT NULL, score REAL NOT NULL, raw_score REAL NOT NULL,
    threshold REAL NOT NULL, alerted INTEGER NOT NULL, gt_label INTEGER,
    PRIMARY KEY (run_id, ts)
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL, status TEXT NOT NULL,
    start_ts TEXT NOT NULL, end_ts TEXT, peak_ts TEXT, peak_score REAL, peak_severity REAL,
    window_count INTEGER DEFAULT 0, context_json TEXT, explanation TEXT, explanation_source TEXT,
    gt_overlap INTEGER
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT DEFAULT CURRENT_TIMESTAMP,
    experiment TEXT, start_ts TEXT, speed REAL
);
"""


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def _exec(self, sql: str, args: tuple = ()):
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur

    def new_run(self, experiment: str, start_ts: str, speed: float) -> int:
        return int(self._exec("INSERT INTO runs(experiment,start_ts,speed) VALUES (?,?,?)",
                              (experiment, start_ts, speed)).lastrowid)

    def add_window(self, run_id, ts, score, raw, threshold, alerted, gt_label=None) -> None:
        self._exec("INSERT OR REPLACE INTO windows VALUES (?,?,?,?,?,?,?)",
                   (run_id, ts, score, raw, threshold, int(alerted), gt_label))

    def open_alert(self, run_id: int, start_ts: str) -> int:
        return int(self._exec("INSERT INTO alerts(run_id,status,start_ts,window_count) VALUES (?,?,?,0)",
                              (run_id, "open", start_ts)).lastrowid)

    def update_alert(self, alert_id: int, **fields) -> None:
        if "context_json" in fields and not isinstance(fields["context_json"], str):
            fields["context_json"] = json.dumps(fields["context_json"])
        cols = ", ".join(f"{k}=?" for k in fields)
        self._exec(f"UPDATE alerts SET {cols} WHERE id=?", (*fields.values(), alert_id))

    def alerts(self, run_id: int | None = None) -> list[dict]:
        with self._lock:
            q = "SELECT * FROM alerts" + (" WHERE run_id=?" if run_id else "") + " ORDER BY id"
            rows = self._db.execute(q, (run_id,) if run_id else ()).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["context"] = json.loads(d.pop("context_json")) if d.get("context_json") else None
            out.append(d)
        return out

    def alert(self, alert_id: int) -> dict | None:
        found = [a for a in self.alerts() if a["id"] == alert_id]
        return found[0] if found else None

    def windows(self, run_id: int, limit: int = 500) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT ts,score,threshold,alerted FROM windows WHERE run_id=? ORDER BY ts DESC LIMIT ?",
                (run_id, limit)).fetchall()
        return [dict(r) for r in rows][::-1]
