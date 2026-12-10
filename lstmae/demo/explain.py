"""Plain-English alert explanations via OpenRouter.

Only the detector's `llm_context` is sent (sensor tags, error ratios, actual vs expected values).
Ground-truth attack labels are never part of the prompt. Falls back to a template when no API key
is set or the request fails, so the demo still runs offline.
"""

from __future__ import annotations

from . import config, openrouter, triage

SYSTEM = (
    "You are an industrial-control-system security analyst assisting an operator of a water "
    "distribution plant. You get the output of an anomaly detector (an LSTM autoencoder): which "
    "sensors deviated most from what the model expected. "
    + triage.TRIAGE_INSTRUCTION
    + " After the triage line, explain in at most 110 words, in plain "
    "English: what looks wrong, which stage/equipment it concerns, what could plausibly cause it "
    "(attack, sensor fault, process upset) and one concrete thing to check. Do not claim an attack is "
    "confirmed; state uncertainty. Use only the data given. "
    "If the context lists NO top deviating sensors, you MUST state explicitly that no per-sensor "
    "attribution is available for this alert and name NO specific sensor, actuator, stage or "
    "equipment tag; base the explanation only on the fields present (score, severity, timestamp, "
    "duration). Do not invent or guess a tag you were not given."
)


def build_prompt(context: dict) -> str:
    lines = [
        f"Alert window: {context['start_timestamp']} (peak {context['peak_timestamp']}), "
        f"peak severity {context['peak_severity']:.2f}x the alert threshold.",
    ]
    top_sensors = context.get("top_sensors") or []
    if not top_sensors:
        lines.append(
            "No per-sensor attribution is available for this alert: the detector did not provide "
            "per-sensor error details. Do NOT name any specific sensor, actuator, stage or equipment "
            "tag; base the explanation only on the fields above (score, severity, timestamp)."
        )
        return "\n".join(lines)
    lines.append(
        "Top deviating sensors (error is a multiple of the normal 99th-percentile error):")
    for s in top_sensors:
        rng = f", typical range {s['typical_range'][0]:.2f}-{s['typical_range'][1]:.2f}" if s.get("typical_range") else ""
        outside = " (outside typical range)" if s.get("outside_typical_range") else ""
        lines.append(
            f"- {s['tag']} [{s.get('instrument_name')}, stage {s.get('stage')}]: "
            f"{s['error_vs_normal_p99']:.0f}x normal error; actual {s['actual_at_peak']:.2f} vs "
            f"expected {s['expected_at_peak']:.2f}{rng}{outside}"
        )
    return "\n".join(lines)


def fallback(context: dict) -> str:
    top = (context.get("top_sensors") or [])[:3]
    if not top:
        return (
            f"{triage.triage_line(context)}\n"
            f"Detector flagged unusual behaviour peaking at {context['peak_timestamp']} "
            f"({context['peak_severity']:.1f}x threshold). No per-sensor attribution is available "
            "for this alert, so no specific sensor or actuator can be named; review the flagged "
            "window against the current process state. The cause could be an attack, a sensor fault "
            "or a process upset."
        )
    names = ", ".join(f"{s['tag']} ({s.get('instrument_name') or 'sensor'})" for s in top)
    return (
        f"{triage.triage_line(context)}\n"
        f"Detector flagged unusual behaviour peaking at {context['peak_timestamp']} "
        f"({context['peak_severity']:.1f}x threshold). Most deviating: {names}. "
        "Check these readings against the process state; the cause could be an attack, a sensor fault or a process upset."
    )


async def explain(context: dict) -> tuple[str, str]:
    """Return (text, source) where source is the model id, or 'template' on fallback."""
    if not openrouter.configured():
        return fallback(context), "template (no OPENROUTER_API_KEY)"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_prompt(context)},
    ]
    try:
        text = await openrouter.complete(messages, max_tokens=260, temperature=0.2)
        return text, config.OPENROUTER_MODEL
    except Exception as exc:  # network, auth, quota, bad model id ...
        return fallback(context), f"template (OpenRouter error: {type(exc).__name__})"
