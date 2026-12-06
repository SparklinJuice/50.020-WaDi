"""Group consecutive alerted windows into alerts and keep their peak context."""

from __future__ import annotations

from . import config


class AlertTracker:
    def __init__(self, store, detector, run_id: int, quiet_to_close: int = 3):
        self.store, self.detector, self.run_id = store, detector, run_id
        self.quiet_to_close = quiet_to_close
        self.current: dict | None = None

    def update(self, res: dict, gt_label: int | None = None) -> list[dict]:
        """Return events: alert_open / alert_update / alert_close / explain_due (dict with alert id)."""
        events = []
        ts = str(res["ts"])
        if res["alerted"]:
            if self.current is None:
                aid = self.store.open_alert(self.run_id, ts)
                self.current = {"id": aid, "start": ts, "peak": -1.0, "n": 0, "quiet": 0,
                                "explained": False, "gt": 0}
                events.append({"type": "alert_open", "alert_id": aid, "start_ts": ts})
            c = self.current
            c["n"] += 1
            c["quiet"] = 0
            c["gt"] = max(c["gt"], int(gt_label or 0))
            if res["score"] > c["peak"]:
                c["peak"] = res["score"]
                c["context"] = {
                    "detector": self.detector.exp.name, "start_timestamp": c["start"],
                    "peak_timestamp": ts, "peak_score": res["score"], "peak_severity": res["severity"],
                    "top_sensors": self.detector.top_sensors(res),
                }
                self.store.update_alert(c["id"], peak_ts=ts, peak_score=res["score"],
                                        peak_severity=res["severity"], context_json=c["context"],
                                        window_count=c["n"], end_ts=ts)
            else:
                self.store.update_alert(c["id"], window_count=c["n"], end_ts=ts)
            events.append({"type": "alert_update", "alert_id": c["id"], "severity": res["severity"]})
            if not c["explained"] and c["n"] >= config.EXPLAIN_AFTER_WINDOWS:
                c["explained"] = True
                events.append({"type": "explain_due", "alert_id": c["id"], "context": c["context"]})
        elif self.current is not None:
            c = self.current
            c["quiet"] += 1
            if c["quiet"] >= self.quiet_to_close:
                events += self.close()
        return events

    def close(self) -> list[dict]:
        c, self.current = self.current, None
        if c is None:
            return []
        self.store.update_alert(c["id"], status="closed", gt_overlap=c["gt"])
        events = [{"type": "alert_close", "alert_id": c["id"]}]
        if not c["explained"] and c.get("context"):
            events.append({"type": "explain_due", "alert_id": c["id"], "context": c["context"]})
        return events
