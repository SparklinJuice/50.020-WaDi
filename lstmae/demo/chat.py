"""Interactive, multi-turn chat with the LLM, with two clearly-separated context scopes.

Unlike `explain.py` (one-shot alert explanation), this keeps a running message list so the operator
can ask follow-up questions. It reuses the shared OpenRouter POST helper and the same offline
template fallback, so the GUI still works without an API key.

Two scopes, kept conceptually separate in the prompt:

1. PER-ALERT (operator-realistic, ground-truth-free): when an alert is selected, its detector
   `llm_context` grounds alert-specific answers. Ground-truth attack labels are never part of this
   context — exactly as before.
2. DATASET / EVALUATION (analytical): an evaluation summary (see `summary.py`) that DOES draw on
   ground truth and metrics is also supplied, clearly labelled as evaluation/analysis data. It lets
   the model answer "how many attacks in total", "what types", "which model caught the most", etc.,
   while staying honest that these use information a deployed operator model would not have.
"""

from __future__ import annotations

from . import config, explain, openrouter, summary, triage

SYSTEM = (
    "You are an industrial-control-system security analyst assisting an operator of a water "
    "distribution plant. You are chatting with the operator about an anomaly detector ensemble "
    "(a sensor regressor, an LSTM forecaster, an LSTM autoencoder and an isolation forest). "
    "Answer concisely and in plain English, state uncertainty, and never claim an attack is "
    "confirmed. You are given context in two clearly-separated scopes. "
    "(1) The SELECTED ALERT (detector context only): use it for alert-specific questions (what is "
    "wrong, how bad, what to check); it is the realistic operator view and contains NO ground-truth "
    "attack labels, so do not assert whether a given alert was a real attack. "
    "(2) The EVALUATION SUMMARY (includes ground truth; for analysis, not the operator view): use it "
    "for dataset-level and model-performance questions (how many/what types of attacks, which model "
    "detected the most, false-alarm rates). Say plainly when an answer relies on this evaluation "
    "data a deployed operator would not have. Keep the two scopes distinct: do not use evaluation "
    "ground truth to label the selected operator alert. "
    "If the selected alert has NO per-sensor attribution (no top sensors, no actuator change, no "
    "sensor-fault flag), you MUST state that no per-sensor attribution is available for that alert "
    "and name NO specific sensor, actuator, stage or equipment tag; answer only from the fields "
    "present (score, severity, timestamp, duration) and never invent or guess a tag. "
    "When the operator's message is about a "
    "selected alert (what is wrong, how bad is it, what should I do), " + triage.TRIAGE_INSTRUCTION
)

# Lazily-built, cached evaluation summary (dict). The server warms this at startup; tests and the
# offline fallback can also build it on demand. Kept module-level so it is assembled once.
_EVAL_SUMMARY: dict | None = None


def get_evaluation_summary() -> dict | None:
    """Return the cached evaluation summary, building it from committed artifacts on first use.

    Returns None if the artifacts cannot be read (the chat then simply has no dataset scope rather
    than crashing). Never raises into the request path.
    """
    global _EVAL_SUMMARY
    if _EVAL_SUMMARY is None:
        try:
            _EVAL_SUMMARY = summary.build_evaluation_summary(config.ROOT, config.EXPERIMENT)
        except Exception:
            _EVAL_SUMMARY = None
    return _EVAL_SUMMARY


def _grounding(context: dict | None) -> str:
    """A system-level description of the currently selected alert, or empty string when none."""
    if not context:
        return ""
    try:
        body = explain.build_prompt(context)
    except (KeyError, TypeError):
        # Context that does not match the full alert schema: pass it through as-is rather than fail.
        body = str(context)
    return (
        "SELECTED ALERT (detector context only; no ground truth). The operator has selected this "
        "alert:\n" + body
    )


def build_messages(messages: list[dict], context: dict | None = None) -> list[dict]:
    """Prepend the system prompt, evaluation summary and alert grounding to the caller's messages.

    Two system blocks are added when available: the dataset/evaluation summary (always, for
    analytical questions) and the selected alert grounding (only when an alert is selected).
    """
    out: list[dict] = [{"role": "system", "content": SYSTEM}]
    eval_summary = get_evaluation_summary()
    if eval_summary:
        out.append(
            {"role": "system", "content": summary.format_summary_for_prompt(eval_summary)}
        )
    grounding = _grounding(context)
    if grounding:
        out.append({"role": "system", "content": grounding})
    out.extend({"role": m["role"], "content": m["content"]} for m in messages)
    return out


def _dataset_summary_line() -> str:
    """A short deterministic dataset summary built from real committed numbers (offline mode).

    Used by the template fallback for dataset-level questions so they still return real facts with no
    API key. Returns an empty string if the summary cannot be built.
    """
    s = get_evaluation_summary()
    if not s:
        return ""
    model_bits = []
    for m in s["models"][:3]:  # keep the offline line short: the strongest few models
        ep = m["episodes"]
        model_bits.append(f"{m['name']} {ep['detected']}/{ep['labelled_episodes']} episodes "
                          f"F1 {m['window_metrics']['f1']}")
    best = s.get("best_by_episodes_detected")
    best_bit = (
        f" Most episodes detected: {best['name']} {best['detected']}/{best['labelled_episodes']}."
        if best else ""
    )
    return (
        f"Dataset (evaluation summary, includes ground truth): "
        f"{s['dataset']['labelled_attacks']} labelled attacks in "
        f"{s['dataset']['labelled_episodes']} episodes. "
        + "; ".join(model_bits)
        + "."
        + best_bit
    )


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
        dataset_note = ""
    elif context:
        # An alert is selected but carries NO per-sensor attribution (e.g. Isolation Forest, or a
        # thin replay alert). Stay grounded: lead with the triage line but name no sensor, and state
        # plainly that no attribution is available rather than guessing a plausible-sounding tag.
        ctx_note = (
            f" For the selected alert (peak {context.get('peak_timestamp', 'n/a')}), no per-sensor "
            "attribution is available, so no specific sensor or actuator can be named; review the "
            "flagged window against the current process state."
        )
        prefix = triage.triage_line(context) + "\n"
        dataset_note = ""
    else:
        ctx_note = ""
        prefix = ""
        # No alert selected: answer dataset/performance questions from the evaluation summary.
        ds = _dataset_summary_line()
        dataset_note = f" {ds}" if ds else ""
    return (
        prefix
        + "LLM chat is running in offline template mode (no OPENROUTER_API_KEY configured). "
        + f'You asked: "{last_user}".{ctx_note}{dataset_note}'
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
