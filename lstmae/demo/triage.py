"""Operator-facing triage line for alert explanations and grounded chat.

A triage line is a single leading line of the form ``<SEVERITY> — <recommended action>`` where
SEVERITY is one of LOW / MEDIUM / HIGH / CRITICAL. It turns the explainer from a description into a
decision aid: the operator sees, at a glance, how urgent the alert is and one concrete thing to do.

Two users of this module:
- The LLM prompts (``explain.py`` / ``chat.py``) embed :data:`TRIAGE_INSTRUCTION` so the model begins
  its reply with such a line, choosing the band from the detector's own severity/score signals.
- The offline template fallback calls :func:`triage_line` to derive the line deterministically from
  the context fields, so the feature still degrades gracefully with no API key.

Both paths use the *same* banding rules (:func:`severity_band`), so the deterministic fallback and the
guidance given to the model agree. Only the detector's ``llm_context`` is ever used; no ground-truth
labels are involved.
"""

from __future__ import annotations

# Severity banding guidance shared by the prompt text and the deterministic fallback.
# Primary signal is the detector's own ``peak_severity`` (peak score as a multiple of the alert
# threshold). It is nudged up when several sensors deviate, an actuator state change is present, or
# the possible-sensor-fault heuristic fired, because those raise the operational urgency.
SEVERITY_BANDS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# peak_severity (x threshold) -> base band index. The detector alerts at >=1.0x, so even a bare alert
# is at least LOW; higher multiples move up the bands. These lean on the detector's scale rather than
# inventing an independent numeric scheme.
_BASE_THRESHOLDS = [
    (3.0, 3),  # >=3.0x threshold -> CRITICAL
    (2.0, 2),  # >=2.0x          -> HIGH
    (1.5, 1),  # >=1.5x          -> MEDIUM
]

TRIAGE_INSTRUCTION = (
    "BEGIN your reply with a single triage line of the exact form '<SEVERITY> \u2014 <recommended "
    "action>'. SEVERITY is one of LOW, MEDIUM, HIGH or CRITICAL. Choose it from the alert's own "
    "signals: use peak_severity (the peak score as a multiple of the alert threshold) as the primary "
    "guide \u2014 roughly <1.5x is LOW, >=1.5x MEDIUM, >=2.0x HIGH, >=3.0x CRITICAL \u2014 and raise "
    "the band by one when several sensors deviate strongly, an actuator (status) change is reported, "
    "or a possible sensor fault is flagged, since those raise operational urgency. Do not invent a "
    "numeric threshold scheme that contradicts these detector signals. When the context DOES list top "
    "sensors or an actuator change, the recommended action must be concrete and name the actual top "
    "sensor tag(s) and/or actuator tag(s) from the context (e.g. 'verify 1_MV_001_STATUS valve "
    "position; confirm whether maintenance was scheduled'). When the context has NO per-sensor "
    "attribution (no top sensors, no actuator change, no sensor-fault flag), you MUST NOT name any "
    "sensor or actuator tag: say plainly that no per-sensor attribution is available for this alert "
    "and recommend a generic check of the flagged window against the current process state. Never "
    "invent or guess a tag you were not given. After the triage line, continue with the explanatory "
    "text as instructed below."
)


def severity_band(context: dict) -> str:
    """Map an alert ``llm_context`` to a severity band using the shared rules.

    Primary signal is ``peak_severity`` (falls back to ``mean_severity``); the band is nudged up one
    level when several sensors deviate strongly, an actuator state change is present, or a possible
    sensor fault was flagged.
    """
    sev = context.get("peak_severity")
    if sev is None:
        sev = context.get("mean_severity", 0.0)
    try:
        sev = float(sev)
    except (TypeError, ValueError):
        sev = 0.0

    base = 0
    for threshold, idx in _BASE_THRESHOLDS:
        if sev >= threshold:
            base = idx
            break

    bump = 0
    top = context.get("top_sensors") or []
    strong = sum(1 for s in top if _as_float(s.get("error_vs_normal_p99")) >= 10.0)
    if strong >= 2:
        bump = 1
    if context.get("actuator_changes"):
        bump = 1
    fault = context.get("possible_sensor_fault") or {}
    if fault.get("flag"):
        bump = 1

    return SEVERITY_BANDS[min(base + bump, len(SEVERITY_BANDS) - 1)]


def _as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def recommended_action(context: dict) -> str:
    """A concrete, context-referencing action string for the deterministic fallback."""
    changes = context.get("actuator_changes") or []
    fault = context.get("possible_sensor_fault") or {}
    top = context.get("top_sensors") or []

    if changes:
        ch = changes[0]
        tag = ch.get("tag", "the actuator")
        frm, to = ch.get("from", "?"), ch.get("to", "?")
        return (
            f"verify actuator {tag} ({frm}\u2192{to}); confirm whether this change was commanded or "
            "scheduled maintenance"
        )
    if fault.get("flag") and fault.get("sensor"):
        return (
            f"check sensor {fault['sensor']} for a fault \u2014 it dominates the error and reads far "
            "outside its training range; cross-check against a redundant reading"
        )
    if top:
        tags = ", ".join(s.get("tag", "?") for s in top[:2])
        return f"verify readings for {tags} against the process state"
    return "review the flagged window against the current process state"


def triage_line(context: dict) -> str:
    """Deterministic ``<SEVERITY> — <action>`` line from the context (offline fallback)."""
    return f"{severity_band(context)} \u2014 {recommended_action(context)}"
