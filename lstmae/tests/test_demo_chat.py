"""Tests for the interactive chat module and the /api/chat endpoint.

These run fully offline: no OpenRouter key and no network are needed (the key is forced empty so the
template fallback is exercised), and no dataset or model artifacts are loaded. The endpoint is tested
through FastAPI's TestClient without starting the replay detector.
"""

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
