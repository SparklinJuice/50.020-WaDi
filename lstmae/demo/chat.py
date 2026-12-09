"""Interactive, multi-turn chat with the LLM, optionally grounded in a selected alert.

Unlike `explain.py` (one-shot alert explanation), this keeps a running message list so the operator
can ask follow-up questions. It reuses the shared OpenRouter POST helper and the same offline
template fallback, so the GUI still works without an API key. Only the detector's `llm_context` is
ever sent to the model; ground-truth attack labels are never included.
"""

from __future__ import annotations

from . import config, explain, openrouter, triage

SYSTEM = (
    "You are an industrial-control-system security analyst assisting an operator of a water "
    "distribution plant. You are chatting with the operator about an anomaly detector (an LSTM "
    "autoencoder and an isolation forest). Answer concisely and in plain English, state uncertainty, "
    "and never claim an attack is confirmed. If alert data is provided, ground your answers in it and "
    "use only the data given. When the operator's message is about a selected alert (what is wrong, "
    "how bad is it, what should I do), " + triage.TRIAGE_INSTRUCTION
)


def _grounding(context: dict | None) -> str:
    """A system-level description of the currently selected alert, or empty string when none."""
    if not context:
        return ""
    try:
        return "The operator has selected this alert:\n" + explain.build_prompt(context)
    except (KeyError, TypeError):
        # Context that does not match the full alert schema: pass it through as-is rather than fail.
        return f"The operator has selected this alert context:\n{context}"


def build_messages(messages: list[dict], context: dict | None = None) -> list[dict]:
    """Prepend the system prompt (and alert grounding, if any) to the caller's message list."""
    out: list[dict] = [{"role": "system", "content": SYSTEM}]
    grounding = _grounding(context)
    if grounding:
        out.append({"role": "system", "content": grounding})
    out.extend({"role": m["role"], "content": m["content"]} for m in messages)
    return out


def fallback(messages: list[dict], context: dict | None = None) -> str:
    """Offline reply used when no API key is set or the request fails."""
    last_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
    )
    if context and context.get("top_sensors"):
        top = context["top_sensors"][:3]
        names = ", ".join(f"{s['tag']} ({s.get('instrument_name') or 'sensor'})" for s in top)
        ctx_note = (
            f" For the selected alert (peak {context.get('peak_timestamp', 'n/a')}), the most "
            f"deviating sensors are {names}. Check these readings against the process state."
        )
        # Lead with the deterministic triage line so the offline reply is also a decision aid.
        prefix = triage.triage_line(context) + "\n"
    else:
        ctx_note = ""
        prefix = ""
    return (
        prefix
        + "LLM chat is running in offline template mode (no OPENROUTER_API_KEY configured). "
        + f'You asked: "{last_user}".{ctx_note}'
    ).strip()


async def chat(messages: list[dict], context: dict | None = None) -> tuple[str, str]:
    """Return (reply_text, source); source is the model id, or a template note on fallback.

    `messages` is an interactive history of {"role": "user"|"assistant", "content": str} items.
    `context` is the selected alert's `llm_context` (optional) used to ground the reply.
    """
    if not messages:
        return "Ask a question about the detected anomalies.", "template (empty message list)"
    if not openrouter.configured():
        return fallback(messages, context), "template (no OPENROUTER_API_KEY)"
    try:
        text = await openrouter.complete(build_messages(messages, context), max_tokens=400, temperature=0.3)
        return text, config.OPENROUTER_MODEL
    except Exception as exc:  # network, auth, quota, bad model id ...
        return fallback(messages, context), f"template (OpenRouter error: {type(exc).__name__})"
