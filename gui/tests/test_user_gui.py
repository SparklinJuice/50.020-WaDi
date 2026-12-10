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


def test_parse_llm_bold_triage_line_is_bold_and_markers_stripped():
    reply = "HIGH — verify 1_MV_001_STATUS valve position\nThe stage 1 valve looks wrong."
    segs = gui.parse_llm_bold_segments(reply)
    # The first line is a bold run; the body is a plain run.
    assert segs[0][1] is True
    assert segs[0][0].startswith("HIGH — verify 1_MV_001_STATUS")
    assert "**" not in "".join(s for s, _ in segs)
    # Reconstructed text equals the input with no ** markers (there were none here).
    assert "".join(s for s, _ in segs) == reply


def test_parse_llm_bold_markdown_rendered_not_literal():
    reply = "Plain prefix **bold span** and more plain."
    segs = gui.parse_llm_bold_segments(reply)
    rebuilt = "".join(s for s, _ in segs)
    assert "**" not in rebuilt
    assert rebuilt == "Plain prefix bold span and more plain."
    bold_runs = [s for s, b in segs if b]
    assert "bold span" in bold_runs


def test_parse_llm_bold_triage_with_inline_markdown():
    reply = "CRITICAL — check **2_FIT_003** now\nFollow-up **plain** text."
    segs = gui.parse_llm_bold_segments(reply)
    rebuilt = "".join(s for s, _ in segs)
    assert "**" not in rebuilt
    # The triage line (first line) is one bold run with its inner markers stripped.
    assert segs[0] == ("CRITICAL — check 2_FIT_003 now\n", True)
    # The body still renders its markdown bold.
    assert ("plain", True) in segs


def test_parse_llm_bold_non_triage_first_line_not_forced_bold():
    reply = "Just a normal sentence with no triage band."
    segs = gui.parse_llm_bold_segments(reply)
    assert all(b is False for _, b in segs)
    assert "".join(s for s, _ in segs) == reply


def test_parse_llm_bold_unbalanced_markers_are_stripped_plain():
    reply = "A dangling ** marker here."
    segs = gui.parse_llm_bold_segments(reply)
    assert all(b is False for _, b in segs)
    assert "**" not in "".join(s for s, _ in segs)


def test_chat_size_options_and_default():
    assert set(gui.CHAT_SIZES) == {"Small", "Medium", "Large"}
    assert gui.DEFAULT_CHAT_SIZE == "Medium"
    # Sizes increase monotonically so the dropdown changes the visible font size.
    assert gui.CHAT_SIZES["Small"] < gui.CHAT_SIZES["Medium"] < gui.CHAT_SIZES["Large"]


def test_on_chat_size_change_reconfigures_fonts():
    # Drive the handler with a stub self that records font config calls (no real Tk widgets).
    calls = {"history": [], "history_tags": [], "input": []}

    class FakeHistory:
        def config(self, **kw):
            calls["history"].append(kw)

        def tag_configure(self, name, **kw):
            calls["history_tags"].append((name, kw))

    class FakeInput:
        def config(self, **kw):
            calls["input"].append(kw)

    fake_self = SimpleNamespace(
        chat_size_var=SimpleNamespace(get=lambda: "Large"),
        chat_history=FakeHistory(),
        chat_input=FakeInput(),
    )
    gui.UserGUI.on_chat_size_change(fake_self)
    large = gui.CHAT_SIZES["Large"]
    assert calls["history"][0]["font"] == ("Sans", large)
    assert calls["input"][0]["font"] == ("Sans", large)
    # Both bold tag variants are resized to the bold font at the new size.
    tag_names = {name for name, _ in calls["history_tags"]}
    assert {"user_bold", "llm_bold"} <= tag_names
    assert all(kw["font"] == ("Sans", large, "bold") for _, kw in calls["history_tags"])


def test_detail_pane_configured_with_black_fg():
    # Task C: the detail/context Text widget must render BLACK text on its grey background. Construct
    # the GUI headlessly (skip if no display) and inspect the widget's fg config.
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - no display available in CI
        pytest.skip(f"no Tk display: {exc}")
    try:
        app = gui.UserGUI(root)
        root.update_idletasks()
        fg = str(app.bottom_text.cget("fg"))
        assert fg in ("black", "#000000")
    finally:
        root.destroy()


def _tk_var(value):
    # Minimal StringVar-like stub so the click handler can read the pane's selected model Tk-free.
    return SimpleNamespace(get=lambda: value)


def test_route_graph_click_alert_selects_and_explains():
    # Task B: a click classified as an existing replay alert must select its listbox row (which runs
    # the existing on_item_select -> detail + proactive-chat flow). No network, no real Tk.
    selected = {}
    status = {}
    crossing = {"index": 2, "timestamp": "2017-10-09 18:00:20", "model": "Ridge",
                "score": 5.0, "threshold": 3.3, "severity": 1.5, "label": 1}
    fake_self = SimpleNamespace(
        timeline_frame=object(),
        top_sensors={},
        alert_contexts={0: {"model": "Ridge", "peak_timestamp": "2017-10-09 18:00:20"}},
        _select_alert_index=lambda idx: selected.update(idx=idx),
        set_readonly_text=lambda widget, text: status.update(text=text),
        top_text="TOP",
    )
    # Reuse the real (Tk-free) lookup so the test exercises the actual matching logic.
    fake_self._listbox_index_for_timestamp = (
        lambda ts, m: gui.UserGUI._listbox_index_for_timestamp(fake_self, ts, m))
    result = {"kind": "alert", "alert_index": 0, "crossing": crossing, "model": "Ridge",
              "in_attack": True}
    gui.UserGUI._route_graph_click(fake_self, result, "Ridge")
    assert selected["idx"] == 0
    assert "correct detection" in status["text"]


def test_route_graph_click_missed_attack_reports_honestly():
    status = {}
    fake_self = SimpleNamespace(
        timeline_frame=object(),
        set_readonly_text=lambda widget, text: status.update(text=text),
        top_text="TOP",
    )
    result = {"kind": "missed_attack", "timestamp": "2017-10-09 18:00:20", "model": "Ridge"}
    gui.UserGUI._route_graph_click(fake_self, result, "Ridge")
    assert "NOT detected by Ridge (missed)" in status["text"]


def test_route_graph_click_none_reports_quiet():
    status = {}
    fake_self = SimpleNamespace(
        timeline_frame=object(),
        set_readonly_text=lambda widget, text: status.update(text=text),
        top_text="TOP",
    )
    gui.UserGUI._route_graph_click(fake_self, {"kind": "none"}, "Ridge")
    assert "No alert/attack near here" in status["text"]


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
