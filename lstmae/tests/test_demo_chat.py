"""Tests for the interactive chat module and the /api/chat endpoint.

These run fully offline: no OpenRouter key and no network are needed (the key is forced empty so the
template fallback is exercised), and no dataset or model artifacts are loaded. The endpoint is tested
through FastAPI's TestClient without starting the replay detector.
"""

import re

import pytest

from demo import chat as chat_mod
from demo import config, openrouter


@pytest.fixture
def offline(monkeypatch):
    """Force the no-API-key path so the chat uses its template fallback deterministically."""
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    return config


ALERT_CONTEXT = {
    "detector": "lstm_ae_unsupervised_v3",
    "peak_timestamp": "2017-10-10 11:11:50",
    "peak_severity": 1.19,
    "start_timestamp": "2017-10-10 11:09:10",
    "top_sensors": [
        {
            "tag": "2_PIT_001_PV",
            "instrument_name": "pressure transmitter",
            "stage": "2",
            "error_vs_normal_p99": 11.5,
            "actual_at_peak": 138.5,
            "expected_at_peak": 148.3,
            "typical_range": [147.5, 155.6],
            "outside_typical_range": True,
        }
    ],
}


# A low-urgency alert: a bare-threshold peak, one modestly deviating sensor, no actuator change,
# no sensor-fault flag -> should land in the LOW/MEDIUM band.
LOW_CONTEXT = {
    "detector": "lstm_ae_unsupervised_v3",
    "peak_timestamp": "2017-10-10 11:11:50",
    "peak_severity": 1.05,
    "mean_severity": 1.01,
    "start_timestamp": "2017-10-10 11:09:10",
    "top_sensors": [
        {"tag": "2_PIT_001_PV", "instrument_name": "pressure transmitter", "stage": "2",
         "error_vs_normal_p99": 2.3, "actual_at_peak": 146.5, "expected_at_peak": 148.3},
    ],
    "actuator_changes": [],
    "possible_sensor_fault": {"flag": False, "sensor": None},
}

# A high-urgency alert: peak well above threshold, several strongly deviating sensors, an actuator
# state change and a possible sensor fault -> should land in the HIGH/CRITICAL band.
HIGH_CONTEXT = {
    "detector": "lstm_ae_unsupervised_v3",
    "peak_timestamp": "2017-10-10 12:30:00",
    "peak_severity": 3.4,
    "mean_severity": 2.1,
    "start_timestamp": "2017-10-10 12:25:00",
    "top_sensors": [
        {"tag": "1_MV_001_STATUS", "instrument_name": "motorised valve", "stage": "1",
         "error_vs_normal_p99": 45.0, "actual_at_peak": 1.0, "expected_at_peak": 2.0},
        {"tag": "1_FIT_001_PV", "instrument_name": "flow transmitter", "stage": "1",
         "error_vs_normal_p99": 22.0, "actual_at_peak": 0.1, "expected_at_peak": 1.8},
    ],
    "actuator_changes": [
        {"timestamp": "2017-10-10 12:28:00", "tag": "1_MV_001_STATUS", "from": "open", "to": "closed"},
    ],
    "possible_sensor_fault": {"flag": True, "sensor": "1_FIT_001_PV", "share_of_error": 0.72},
}

TRIAGE_RE = re.compile(r"^(LOW|MEDIUM|HIGH|CRITICAL)\s*[\u2014-]\s*(\S.*)$")


def _first_line_triage(reply: str):
    """Parse (severity, action) from the first line, asserting it matches the triage pattern."""
    first = reply.splitlines()[0]
    m = TRIAGE_RE.match(first)
    assert m, f"first line is not a triage line: {first!r}"
    severity, action = m.group(1), m.group(2).strip()
    assert action, "triage action must be non-empty"
    return severity, action


# An alert with NO per-sensor attribution (e.g. Isolation Forest, or a thin replay alert built off
# the aligned timeline). The explainer/chat must NOT fabricate a sensor/actuator tag for it.
NO_ATTRIBUTION_CONTEXT = {
    "detector": "iforest_unsupervised",
    "model": "Isolation Forest",
    "peak_timestamp": "2017-10-10 11:11:50",
    "start_timestamp": "2017-10-10 11:09:10",
    "peak_severity": 1.8,
    "threshold": 0.12,
    "peak_score": 0.21,
    "top_sensors": [],
}

# Any WaDi tag looks like <stage>_<instrument>_<nnn>[_PV|_STATUS], e.g. 1_LT_001, 2_FIT_003,
# 1_MV_001_STATUS. This matches the specific fabricated tags Claude flagged.
WADI_TAG_RE = re.compile(r"\b[123]_[A-Z]{2,4}_\d{3}(?:_(?:PV|STATUS|CO|SP))?\b")


def _assert_no_wadi_tag(text: str):
    found = WADI_TAG_RE.findall(text)
    assert not found, f"reply fabricated sensor/actuator tag(s) despite empty top_sensors: {found}"


def test_explain_fallback_no_attribution_names_no_tag(offline):
    import asyncio

    from demo import explain as explain_mod

    reply, source = asyncio.run(explain_mod.explain(NO_ATTRIBUTION_CONTEXT))
    assert "template" in source
    _first_line_triage(reply)  # still a valid triage-led reply
    _assert_no_wadi_tag(reply)
    assert "no per-sensor attribution" in reply.lower()


def test_explain_build_prompt_empty_sensors_states_no_attribution():
    from demo import explain as explain_mod

    prompt = explain_mod.build_prompt(NO_ATTRIBUTION_CONTEXT)
    assert "no per-sensor attribution" in prompt.lower()
    _assert_no_wadi_tag(prompt)


def test_chat_fallback_no_attribution_names_no_tag(offline):
    import asyncio

    reply, source = asyncio.run(
        chat_mod.chat([{"role": "user", "content": "what is wrong with this alert?"}],
                      NO_ATTRIBUTION_CONTEXT)
    )
    assert "template" in source
    _first_line_triage(reply)
    _assert_no_wadi_tag(reply)
    assert "no per-sensor attribution" in reply.lower()


def test_chat_endpoint_no_attribution_names_no_tag(monkeypatch):
    """Backend TestClient, offline template: an empty-top_sensors alert names no tag."""
    with _client(monkeypatch) as client:
        r = client.post(
            "/api/chat",
            json={"message": "what should I check?", "context": NO_ATTRIBUTION_CONTEXT},
        )
    assert r.status_code == 200
    reply = r.json()["reply"]
    _assert_no_wadi_tag(reply)
    assert "no per-sensor attribution" in reply.lower()


def test_chat_endpoint_with_attribution_still_names_real_tag(monkeypatch):
    """The populated-attribution path still names the real tag and leads with a triage line."""
    with _client(monkeypatch) as client:
        r = client.post(
            "/api/chat",
            json={"message": "what should I check?", "context": ALERT_CONTEXT},
        )
    assert r.status_code == 200
    reply = r.json()["reply"]
    _first_line_triage(reply)
    assert "2_PIT_001_PV" in reply


def test_system_prompts_carry_no_attribution_rule():
    from demo import chat as c
    from demo import explain as e
    from demo import triage as t

    assert "no per-sensor attribution" in e.SYSTEM.lower()
    assert "no per-sensor attribution" in c.SYSTEM.lower()
    assert "no per-sensor attribution" in t.TRIAGE_INSTRUCTION.lower()


def test_explain_fallback_starts_with_triage_line(offline):
    import asyncio

    from demo import explain as explain_mod

    reply, source = asyncio.run(explain_mod.explain(HIGH_CONTEXT))
    assert "template" in source
    severity, action = _first_line_triage(reply)
    assert severity in {"HIGH", "CRITICAL"}
    # action references a real tag/actuator from the context
    assert "1_MV_001_STATUS" in action or "1_FIT_001_PV" in action


def test_chat_fallback_starts_with_triage_line(offline):
    import asyncio

    reply, source = asyncio.run(
        chat_mod.chat([{"role": "user", "content": "how bad is it?"}], HIGH_CONTEXT)
    )
    assert "template" in source
    severity, action = _first_line_triage(reply)
    assert severity in {"HIGH", "CRITICAL"}
    assert "1_MV_001_STATUS" in action or "1_FIT_001_PV" in action
    assert "how bad is it?" in reply  # existing explanatory text preserved after the triage line


def test_triage_severity_varies_with_context(offline):
    import asyncio

    low_reply, _ = asyncio.run(
        chat_mod.chat([{"role": "user", "content": "status?"}], LOW_CONTEXT)
    )
    high_reply, _ = asyncio.run(
        chat_mod.chat([{"role": "user", "content": "status?"}], HIGH_CONTEXT)
    )
    low_sev, low_action = _first_line_triage(low_reply)
    high_sev, _ = _first_line_triage(high_reply)
    assert low_sev in {"LOW", "MEDIUM"}
    assert high_sev in {"HIGH", "CRITICAL"}
    bands = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert bands.index(high_sev) > bands.index(low_sev)
    assert "2_PIT_001_PV" in low_action  # low-context action still names its top sensor


def test_triage_instruction_in_prompts():
    from demo import chat as c
    from demo import explain as e

    assert "triage line" in e.SYSTEM
    assert "LOW, MEDIUM, HIGH or CRITICAL" in e.SYSTEM
    assert "triage line" in c.SYSTEM


def test_openrouter_configured_reflects_key(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    assert openrouter.configured() is False
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-xxx")
    assert openrouter.configured() is True


def test_chat_returns_nonempty_string_offline(offline):
    import asyncio

    reply, source = asyncio.run(chat_mod.chat([{"role": "user", "content": "What is wrong?"}]))
    assert isinstance(reply, str) and reply.strip()
    assert "template" in source
    assert "What is wrong?" in reply


def test_chat_uses_selected_context_in_fallback(offline):
    import asyncio

    reply, source = asyncio.run(
        chat_mod.chat([{"role": "user", "content": "explain the alert"}], ALERT_CONTEXT)
    )
    assert "2_PIT_001_PV" in reply  # grounded in the selected alert's top sensor
    assert "template" in source


def test_chat_handles_multi_turn_history(offline):
    import asyncio

    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "what about stage 2?"},
    ]
    reply, _ = asyncio.run(chat_mod.chat(history, ALERT_CONTEXT))
    assert "what about stage 2?" in reply  # the latest user turn is echoed by the fallback


def test_build_messages_prepends_system_and_grounding():
    msgs = chat_mod.build_messages([{"role": "user", "content": "hi"}], ALERT_CONTEXT)
    assert msgs[0]["role"] == "system"
    assert any("selected this alert" in m["content"] for m in msgs if m["role"] == "system")
    assert msgs[-1] == {"role": "user", "content": "hi"}


def test_empty_message_list_returns_prompt(offline):
    import asyncio

    reply, source = asyncio.run(chat_mod.chat([]))
    assert reply.strip()
    assert "empty message list" in source


def _client(monkeypatch):
    """Build a TestClient for the chat endpoint without loading the detector.

    The /api/chat route does not touch the `demo` global, so a lifespan that skips the heavy
    StreamingDetector setup lets us exercise the endpoint offline.
    """
    from contextlib import asynccontextmanager

    import demo.server as server
    from fastapi.testclient import TestClient

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    monkeypatch.setattr(server.app.router, "lifespan_context", noop_lifespan)
    return TestClient(server.app)


def test_chat_endpoint_single_message(monkeypatch):
    with _client(monkeypatch) as client:
        r = client.post("/api/chat", json={"message": "what happened?"})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["reply"], str) and body["reply"].strip()
    assert "what happened?" in body["reply"]


def test_chat_endpoint_with_context_and_history(monkeypatch):
    with _client(monkeypatch) as client:
        r = client.post(
            "/api/chat",
            json={
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "which sensor?"},
                ],
                "context": ALERT_CONTEXT,
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert "2_PIT_001_PV" in body["reply"]  # grounded in provided context
    assert "which sensor?" in body["reply"]


def test_chat_endpoint_rejects_empty(monkeypatch):
    with _client(monkeypatch) as client:
        r = client.post("/api/chat", json={})
    assert r.status_code == 400


def test_dataset_question_offline_returns_real_summary_facts(monkeypatch):
    """A dataset-level question (no alert context) answers from the evaluation summary offline.

    This exercises the NEW analytical scope: the template fallback returns a non-empty reply with
    real committed numbers (episodes caught) when no alert is selected and no API key is set.
    """
    chat_mod._EVAL_SUMMARY = None  # force a fresh build from committed artifacts
    with _client(monkeypatch) as client:
        r = client.post("/api/chat", json={"message": "how many attacks were caught in total?"})
    assert r.status_code == 200
    body = r.json()
    assert "template" in body["source"]
    reply = body["reply"]
    assert "how many attacks were caught in total?" in reply
    # Real committed facts: 14 labelled attacks and a model's episodes-caught figure.
    assert "14 labelled attacks" in reply
    assert "9/14" in reply  # Ridge / forecaster episodes detected


def test_summary_block_labelled_as_evaluation_with_ground_truth(monkeypatch):
    """The dataset scope must be clearly labelled as evaluation data that uses ground truth."""
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    chat_mod._EVAL_SUMMARY = None
    msgs = chat_mod.build_messages([{"role": "user", "content": "which model detected the most?"}])
    system_text = "\n".join(m["content"] for m in msgs if m["role"] == "system")
    assert "EVALUATION SUMMARY (includes ground truth" in system_text
    assert "Ensemble OR-vote" in system_text  # best-by-episodes model is present


def test_per_alert_scope_stays_ground_truth_free(monkeypatch):
    """With an alert selected, the per-alert reply is triage-led and leaks no ground-truth labels.

    The operator per-alert explanation (template path) must not assert the alert was a real attack
    nor echo an attack id/label from the evaluation summary.
    """
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    chat_mod._EVAL_SUMMARY = None
    with _client(monkeypatch) as client:
        r = client.post(
            "/api/chat",
            json={"message": "what is wrong with this alert?", "context": ALERT_CONTEXT},
        )
    assert r.status_code == 200
    reply = r.json()["reply"]
    # Triage-led, grounded in the selected alert's top sensor.
    _first_line_triage(reply)
    assert "2_PIT_001_PV" in reply
    # No ground-truth leakage into the operator per-alert explanation.
    lowered = reply.lower()
    assert "labelled attack" not in lowered
    assert "ground truth" not in lowered
    assert "confirmed attack" not in lowered


def test_selected_alert_grounding_block_is_detector_only(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    chat_mod._EVAL_SUMMARY = None
    msgs = chat_mod.build_messages([{"role": "user", "content": "how bad?"}], ALERT_CONTEXT)
    system_text = "\n".join(m["content"] for m in msgs if m["role"] == "system")
    assert "SELECTED ALERT (detector context only" in system_text


def _degraded_client(monkeypatch):
    """Build a TestClient with the REAL lifespan but a detector that fails to build.

    This simulates a checkpoint/threshold SHA mismatch (the gitignored checkpoint being
    regenerated). The server must still start so chat and the UI work; detector-dependent
    endpoints must degrade to a clean 503 instead of crashing the app at startup.
    """
    import demo.server as server
    from fastapi.testclient import TestClient

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")

    def boom(*args, **kwargs):
        raise ValueError(
            "threshold.json was not produced from the current checkpoint.pt "
            "(checkpoint SHA-256 mismatch)"
        )

    monkeypatch.setattr(server, "StreamingDetector", boom)
    return TestClient(server.app)


def test_app_starts_without_valid_checkpoint(monkeypatch):
    """Startup must succeed (lifespan runs) even though the detector cannot be built."""
    with _degraded_client(monkeypatch) as client:
        r = client.get("/api/meta")
    assert r.status_code == 200
    body = r.json()
    assert body["detector_available"] is False
    assert "SHA-256 mismatch" in body["detector_error"]


def test_chat_works_when_detector_unavailable(monkeypatch):
    """Chat is detector-independent: it must answer offline even with no checkpoint."""
    with _degraded_client(monkeypatch) as client:
        r = client.post("/api/chat", json={"message": "is the plant ok?"})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["reply"], str) and body["reply"].strip()
    assert "is the plant ok?" in body["reply"]
    assert "template" in body["source"]


def test_detector_endpoint_degrades_to_503(monkeypatch):
    """A detector-dependent endpoint returns a clean 503, not a crashed app."""
    with _degraded_client(monkeypatch) as client:
        meta = client.get("/api/meta")  # proves the app is alive
        r = client.post("/api/replay/start", json={})
    assert meta.status_code == 200
    assert r.status_code == 503
    assert "detector unavailable" in r.json()["detail"]
