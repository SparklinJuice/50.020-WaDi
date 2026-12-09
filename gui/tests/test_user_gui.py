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


def test_build_chat_payload_includes_context_only_when_given():
    assert gui.build_chat_payload("hi") == {"message": "hi"}
    assert gui.build_chat_payload("hi", {"detector": "x"}) == {
        "message": "hi", "context": {"detector": "x"}}


def test_start_replay_translates_503_to_detector_unavailable():
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)

    with mock.patch.object(gui.urllib.request, "urlopen", fake_urlopen):
        with pytest.raises(gui.DetectorUnavailable):
            gui.start_replay("http://host:8000", speed=40.0)


def test_start_replay_posts_speed_and_returns_body():
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"run_id": 1, "speed": 40.0}).encode()

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode())
        return FakeResp()

    with mock.patch.object(gui.urllib.request, "urlopen", fake_urlopen):
        body = gui.start_replay("http://host:8000", speed=10.0)

    assert captured["url"] == "http://host:8000/api/replay/start"
    assert captured["body"]["speed"] == 10.0
    assert body["run_id"] == 1


def test_fetch_meta_gets_and_parses():
    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"detector_available": True}).encode()

    def fake_urlopen(req, timeout=None):
        assert req.get_method() == "GET"
        assert req.full_url == "http://host:8000/api/meta"
        return FakeResp()

    with mock.patch.object(gui.urllib.request, "urlopen", fake_urlopen):
        meta = gui.fetch_meta("http://host:8000")
    assert meta["detector_available"] is True


def test_proactive_worker_posts_alert_context_without_network():
    # The proactive trigger must build a correct /api/chat payload carrying the alert context, and
    # must never reach the real network: request_chat_reply is stubbed and its args are asserted.
    scheduled = {}
    fake_self = SimpleNamespace(
        _handle_proactive_reply=lambda reply: None,
        root=SimpleNamespace(after=lambda delay, fn, arg: scheduled.update(arg=arg)),
    )
    context = {"model": "Ridge", "peak_severity": 1.5, "top_sensors": []}

    with mock.patch.object(gui, "request_chat_reply", return_value="HIGH — act now") as m:
        gui.UserGUI._proactive_worker(fake_self, "explain the alert", context)

    m.assert_called_once()
    args, kwargs = m.call_args
    assert args[0] == "explain the alert"
    assert kwargs["context"] == context
    assert scheduled["arg"] == "HIGH — act now"


def test_proactive_worker_handles_backend_down():
    scheduled = {}
    fake_self = SimpleNamespace(
        _handle_proactive_reply=lambda reply: None,
        root=SimpleNamespace(after=lambda delay, fn, arg: scheduled.update(arg=arg)),
    )

    def boom(*a, **k):
        raise urllib.error.URLError("refused")

    with mock.patch.object(gui, "request_chat_reply", boom):
        gui.UserGUI._proactive_worker(fake_self, "p", {"model": "Ridge"})

    assert "backend offline" in scheduled["arg"]
