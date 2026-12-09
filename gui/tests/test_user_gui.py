"""Tests for the Tkinter GUI's non-UI logic: alert loading and the chat backend call.

No display or Tk event loop is needed: the module-level helpers (`load_alerts`, `request_chat_reply`,
`get_llm_reply`) are tested directly, and the HTTP call is stubbed. The file name has a hyphen, so it
is loaded by path with importlib rather than a normal import.
"""

import importlib.util
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

GUI_PATH = Path(__file__).resolve().parents[1] / "user-gui.py"


def _load_gui():
    spec = importlib.util.spec_from_file_location("user_gui", GUI_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gui = _load_gui()


def test_gui_imports_without_display():
    # Reaching here means the module imported (incl. matplotlib + tkinter) without a running Tk loop.
    assert hasattr(gui, "UserGUI")
    assert hasattr(gui, "request_chat_reply")


def test_load_alerts_reads_default_experiment():
    alerts = gui.load_alerts()
    assert isinstance(alerts, list) and alerts
    assert "alert_id" in alerts[0] and "llm_context" in alerts[0]


def test_load_alerts_missing_experiment_raises():
    with pytest.raises(FileNotFoundError):
        gui.load_alerts("no_such_experiment")


def test_request_chat_reply_posts_message_and_returns_reply():
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"reply": "assistant text", "source": "template"}).encode()

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode())
        captured["method"] = req.get_method()
        return FakeResp()

    with mock.patch.object(gui.urllib.request, "urlopen", fake_urlopen):
        reply = gui.request_chat_reply("hello", context={"detector": "x"}, backend_url="http://host:8000")

    assert reply == "assistant text"
    assert captured["url"] == "http://host:8000/api/chat"
    assert captured["method"] == "POST"
    assert captured["body"] == {"message": "hello", "context": {"detector": "x"}}


def test_request_chat_reply_omits_context_when_none():
    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"reply": "ok"}).encode()

    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["body"] = json.loads(req.data.decode())
        return FakeResp()

    with mock.patch.object(gui.urllib.request, "urlopen", fake_urlopen):
        gui.request_chat_reply("hi", context=None, backend_url="http://host:8000")

    assert "context" not in captured["body"]


def test_get_llm_reply_calls_backend_and_schedules_ui_update():
    # Exercise get_llm_reply without constructing the real Tk window: a stub self with the fields it uses.
    scheduled = {}
    fake_self = SimpleNamespace(
        selected_context={"detector": "x"},
        handle_llm_reply=lambda reply: None,
        root=SimpleNamespace(after=lambda delay, fn, arg: scheduled.update(delay=delay, fn=fn, arg=arg)),
    )

    with mock.patch.object(gui, "request_chat_reply", return_value="backend reply") as m:
        gui.UserGUI.get_llm_reply(fake_self, "a question")

    m.assert_called_once()
    _, kwargs = m.call_args
    assert kwargs["context"] == {"detector": "x"}
    assert scheduled["arg"] == "backend reply"


def test_get_llm_reply_reports_backend_down():
    scheduled = {}
    fake_self = SimpleNamespace(
        selected_context=None,
        handle_llm_reply=lambda reply: None,
        root=SimpleNamespace(after=lambda delay, fn, arg: scheduled.update(arg=arg)),
    )

    def boom(*a, **k):
        raise urllib.error.URLError("connection refused")

    with mock.patch.object(gui, "request_chat_reply", boom):
        gui.UserGUI.get_llm_reply(fake_self, "q")

    assert "Could not reach the chat backend" in scheduled["arg"]
