"""Plain-English alert explanations via OpenRouter.

Only the detector's `llm_context` is sent (sensor tags, error ratios, actual vs expected values).
Ground-truth attack labels are never part of the prompt. Falls back to a template when no API key
is set or the request fails, so the demo still runs offline.
"""

from __future__ import annotations

import httpx

from . import config

SYSTEM = (
    "You are an industrial-control-system security analyst assisting an operator of a water "
    "distribution plant. You get the output of an anomaly detector (an LSTM autoencoder): which "
    "sensors deviated most from what the model expected. Explain in at most 110 words, in plain "
    "English: what looks wrong, which stage/equipment it concerns, what could plausibly cause it "
    "(attack, sensor fault, process upset) and one concrete thing to check. Do not claim an attack is "
    "confirmed; state uncertainty. Use only the data given."
)


def build_prompt(context: dict) -> str:
    lines = [
        f"Alert window: {context['start_timestamp']} (peak {context['peak_timestamp']}), "
        f"peak severity {context['peak_severity']:.2f}x the alert threshold.",
        "Top deviating sensors (error is a multiple of the normal 99th-percentile error):",
    ]
    for s in context["top_sensors"]:
        rng = f", typical range {s['typical_range'][0]:.2f}-{s['typical_range'][1]:.2f}" if s.get("typical_range") else ""
        outside = " (outside typical range)" if s.get("outside_typical_range") else ""
        lines.append(
            f"- {s['tag']} [{s.get('instrument_name')}, stage {s.get('stage')}]: "
            f"{s['error_vs_normal_p99']:.0f}x normal error; actual {s['actual_at_peak']:.2f} vs "
            f"expected {s['expected_at_peak']:.2f}{rng}{outside}"
        )
    return "\n".join(lines)


def fallback(context: dict) -> str:
    top = context["top_sensors"][:3]
    names = ", ".join(f"{s['tag']} ({s.get('instrument_name') or 'sensor'})" for s in top)
    return (
        f"Detector flagged unusual behaviour peaking at {context['peak_timestamp']} "
        f"({context['peak_severity']:.1f}x threshold). Most deviating: {names}. "
        "Check these readings against the process state; the cause could be an attack, a sensor fault or a process upset."
    )


async def explain(context: dict) -> tuple[str, str]:
    """Return (text, source) where source is the model id, or 'template' on fallback."""
    if not config.OPENROUTER_API_KEY:
        return fallback(context), "template (no OPENROUTER_API_KEY)"
    body = {
        "model": config.OPENROUTER_MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(context)}],
        "max_tokens": 260,
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {config.OPENROUTER_API_KEY}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(config.OPENROUTER_URL, json=body, headers=headers)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
        return text, config.OPENROUTER_MODEL
    except Exception as exc:  # network, auth, quota, bad model id ...
        return fallback(context), f"template (OpenRouter error: {type(exc).__name__})"
