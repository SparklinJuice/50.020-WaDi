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


def test_chart_sizes_default_is_large_and_bigger_than_old():
    # The figure inches are intentionally DECOUPLED from the Tk layout (the canvas fills its
    # weighted grid cell), so the on-screen graph is governed by the grid, not these inches. The
    # inches are kept modest so a big chart size can never force the chat pane off the window
    # (BUG 1). The default is still Large and every option is taller than the old (5, 1.4) pane.
    assert gui.DEFAULT_CHART_SIZE == "Large"
    (w, h), dpi = gui.CHART_SIZES[gui.DEFAULT_CHART_SIZE]
    assert h > 1.4 and w >= 5.0  # taller than the old 1.4in-tall pane, but modest (not layout-driving)
    assert dpi >= 100


def test_chart_sizes_mapping_is_distinct_and_monotonically_larger():
    # Small < Medium < Large < X-Large in both width and height, so the dropdown drives a real,
    # visible change in figure size (not a cosmetic tweak).
    order = ["Small", "Medium", "Large", "X-Large"]
    assert list(gui.CHART_SIZES) == order
    widths = [gui.CHART_SIZES[k][0][0] for k in order]
    heights = [gui.CHART_SIZES[k][0][1] for k in order]
    assert widths == sorted(widths) and len(set(widths)) == len(widths)
    assert heights == sorted(heights) and len(set(heights)) == len(heights)


def test_on_chart_size_change_resizes_both_figures():
    # Driving the handler must call set_size_inches/set_dpi on BOTH panes' figures to the selected
    # size, clear each figure, then redraw via draw_idle — no real Tk widgets or display needed. The
    # resize must NOT forward the new pixel size onto the Tk widget (BUG 1/3): set_size_inches is
    # called with forward=False.
    recorded = []

    class FakeFig:
        def set_dpi(self, dpi):
            recorded.append(("dpi", dpi))

        def set_size_inches(self, w, h, forward=False):
            recorded.append(("size", w, h, forward))

        def clear(self):
            recorded.append(("clear",))

    class FakeCanvas:
        def draw_idle(self):
            recorded.append(("draw",))

    f1, f2 = FakeFig(), FakeFig()
    c1, c2 = FakeCanvas(), FakeCanvas()
    fake_self = SimpleNamespace(
        chart_size_var=SimpleNamespace(get=lambda: "X-Large"),
        timeline_frame=None,  # nothing drawn yet -> just clear + redraw empty canvases
        _panes=lambda: ((f1, c1, None), (f2, c2, None)),
    )
    gui.UserGUI.on_chart_size_change(fake_self)
    (w, h), dpi = gui.CHART_SIZES["X-Large"]
    assert recorded.count(("size", w, h, False)) == 2
    assert recorded.count(("dpi", dpi)) == 2
    assert recorded.count(("clear",)) == 2
    assert recorded.count(("draw",)) == 2
    # The resize must never forward inches onto the Tk widget (forward is the last tuple element).
    assert all(entry[-1] is False for entry in recorded if entry[0] == "size")


def test_graph_rows_have_expanding_weight():
    # The two canvas rows (graph_frame rows 1 and 3) and the right_panel graph row must carry weight
    # so the graphs grow with the window. Construct the GUI headlessly (skip if no display).
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - no display available in CI
        pytest.skip(f"no Tk display: {exc}")
    try:
        app = gui.UserGUI(root)
        root.update_idletasks()
        # The canvas widgets' parent is the graph_frame; check its row weights.
        graph_frame = app.iforest_canvas.get_tk_widget().master
        assert int(graph_frame.rowconfigure(1)["weight"]) >= 1
        assert int(graph_frame.rowconfigure(3)["weight"]) >= 1
        # The canvases fill their cell (sticky nsew).
        info = app.iforest_canvas.get_tk_widget().grid_info()
        assert "n" in info["sticky"] and "s" in info["sticky"]
        # right_panel's graph row outweighs or matches the chat row (graphs dominate).
        right_panel = graph_frame.master
        graph_w = int(right_panel.rowconfigure(1)["weight"])
        chat_w = int(right_panel.rowconfigure(2)["weight"])
        assert graph_w >= chat_w and graph_w >= 1
    finally:
        root.destroy()


def test_expand_pane_builds_figure_without_live_draw(monkeypatch):
    # The pop-out/Expand handler must build a figure for the selected model via
    # timeline.build_timeline_figure and NOT require a live display: we stub Toplevel and the canvas
    # so no real window is created, and assert build_timeline_figure is invoked for the model.
    import pandas as pd

    idx = pd.date_range("2017-10-09 18:00:00", periods=4, freq="10s")
    frame = pd.DataFrame({"lstmae_score": [1.0, 2.0, 3.0, 4.0], "label": [0, 0, 1, 1]}, index=idx)

    built = {}

    def fake_build(model, df, thr, mask, *, figure=None, full_attack_mask=None, **kw):
        built["model"] = model
        # Return a real figure so the handler's set_xlim/axes[0] works.
        from matplotlib.figure import Figure
        f = figure or Figure()
        f.add_subplot(111).plot([0, 1], [0, 1])
        return f

    class FakeWidget:
        def grid(self, **kw):
            pass

    class FakeCanvas:
        def __init__(self, fig, master=None):
            pass

        def get_tk_widget(self):
            return FakeWidget()

        def draw(self):
            built["drew"] = True

    class FakeTop:
        def __init__(self, parent):
            pass

        def title(self, *a):
            pass

        def geometry(self, *a):
            pass

        def columnconfigure(self, *a, **k):
            pass

        def rowconfigure(self, *a, **k):
            pass

    monkeypatch.setattr(gui.tk, "Toplevel", FakeTop)
    monkeypatch.setattr(gui, "FigureCanvasTkAgg", FakeCanvas)
    monkeypatch.setattr(gui.timeline, "build_timeline_figure", fake_build)

    fake_self = SimpleNamespace(
        timeline_frame=frame,
        thresholds={"LSTM-Autoencoder": 2.5},
        attack_mask=gui.timeline.attack_mask_from_labels(frame),
        root=object(),
        set_readonly_text=lambda *a: None,
        top_text="TOP",
    )
    gui.UserGUI.expand_pane(fake_self, SimpleNamespace(get=lambda: "LSTM-Autoencoder"))
    assert built["model"] == "LSTM-Autoencoder"
    assert built.get("drew") is True


def _resize_fixture_self():
    # Build a stub UserGUI with two REAL matplotlib figures/canvases and a small aligned frame so
    # the real _draw_panes / on_chart_size_change code paths run headlessly (Agg), no Tk loop.
    import pandas as pd
    from matplotlib.figure import Figure

    idx = pd.date_range("2017-10-09 18:00:00", periods=20, freq="10s")
    frame = pd.DataFrame(
        {"sensorreg_score": [0.1] * 10 + [0.9] * 10,
         "lstmae_score": [0.1] * 10 + [0.9] * 10,
         "label": [0] * 10 + [1] * 10},
        index=idx,
    )

    class FakeCanvas:
        def __init__(self, fig):
            self.fig = fig

        def draw_idle(self):
            pass

        def draw(self):
            pass

    f1, f2 = Figure(figsize=(7.0, 2.8)), Figure(figsize=(7.0, 2.8))
    c1, c2 = FakeCanvas(f1), FakeCanvas(f2)
    top_var = SimpleNamespace(get=lambda: "Ridge")
    bot_var = SimpleNamespace(get=lambda: "LSTM-Autoencoder")
    fake_self = SimpleNamespace(
        timeline_frame=frame,
        thresholds={"Ridge": 0.5, "LSTM-Autoencoder": 0.5},
        attack_mask=gui.timeline.attack_mask_from_labels(frame),
        iforest_fig=f1, iforest_canvas=c1,
        lstmae_fig=f2, lstmae_canvas=c2,
        top_model_var=top_var, bottom_model_var=bot_var,
        replay_controller=None, replay_mode=None,
        chart_size_var=SimpleNamespace(get=lambda: "Small"),
    )
    fake_self._panes = lambda: (
        (f1, c1, top_var), (f2, c2, bot_var))
    fake_self._draw_panes = lambda *a, **k: gui.UserGUI._draw_panes(fake_self, *a, **k)
    return fake_self, f1, f2


def test_resize_produces_exactly_one_axes_per_pane():
    # BUG 3: a chart-size change must leave exactly ONE axes per figure (a clean clear()+rebuild),
    # never stacking a second axes/canvas (the "doubled plots" glitch).
    fake_self, f1, f2 = _resize_fixture_self()
    fake_self._draw_panes()
    assert len(f1.axes) == 1 and len(f2.axes) == 1
    # Resize several times; still exactly one axes each (no pile-up across repeated resizes).
    for size in ("Small", "X-Large", "Medium", "X-Large", "Small"):
        fake_self.chart_size_var = SimpleNamespace(get=lambda s=size: s)
        gui.UserGUI.on_chart_size_change(fake_self)
        assert len(f1.axes) == 1, f"top pane doubled at {size}: {len(f1.axes)} axes"
        assert len(f2.axes) == 1, f"bottom pane doubled at {size}: {len(f2.axes)} axes"


def test_classify_click_maps_correctly_after_figure_size_change():
    # BUG 2: changing the figure inches must not move the data x-range, so a click x that resolves to
    # a given alert before the resize still resolves to the SAME alert after it. classify_click is
    # pure (works on the frame, not the figure), so we assert it is stable across a set_size_inches.
    import pandas as pd

    idx = pd.date_range("2017-10-09 18:00:00", periods=20, freq="10s")
    frame = pd.DataFrame(
        {"sensorreg_score": [0.1] * 10 + [0.9] * 10, "label": [0] * 10 + [1] * 10},
        index=idx,
    )
    click_ts = idx[10]  # the first window that crosses the 0.5 threshold (rising edge)
    before = gui.timeline.classify_click(frame, "Ridge", 0.5, click_ts)
    assert before["kind"] == "alert"

    # Simulate the resize's effect on the figures (inches/dpi change) via the real handler, then
    # re-classify the SAME click timestamp: the data x-range is unchanged, so the result matches.
    fake_self, _f1, _f2 = _resize_fixture_self()
    fake_self._draw_panes()
    fake_self.chart_size_var = SimpleNamespace(get=lambda: "X-Large")
    gui.UserGUI.on_chart_size_change(fake_self)
    after = gui.timeline.classify_click(frame, "Ridge", 0.5, click_ts)
    assert after["kind"] == "alert"
    assert after["crossing"]["timestamp"] == before["crossing"]["timestamp"]
    assert after["alert_index"] == before["alert_index"]


def test_chat_pane_cannot_be_sized_to_zero():
    # BUG 1: the chat history must keep a non-trivial minimum height so the graphs can never crush
    # the chat pane to a sliver. Construct the GUI headlessly (skip if no display) and assert the
    # chat Text keeps at least CHAT_MIN_ROWS rows and its frame row carries a minsize.
    assert gui.CHAT_MIN_ROWS >= 8
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - no display available in CI
        pytest.skip(f"no Tk display: {exc}")
    try:
        app = gui.UserGUI(root)
        root.update_idletasks()
        assert int(app.chat_history.cget("height")) >= 8
        chat_frame = app.chat_history.master
        # The history row inside the chat frame has a minsize floor so it never collapses.
        assert int(chat_frame.rowconfigure(1)["minsize"]) >= 1
        # The right_panel chat row also has a minsize floor.
        right_panel = chat_frame.master
        assert int(right_panel.rowconfigure(2)["minsize"]) >= 1
    finally:
        root.destroy()


def test_chat_pane_size_options_increase_and_default_is_large():
    # The chat-pane-SIZE (height) dropdown is DISTINCT from the text-size (font) dropdown. Its
    # options map to chat-history heights in rows that increase strictly, and the default is a
    # large-ish option so the chat is big out of the box.
    assert list(gui.CHAT_PANE_SIZES) == ["Small", "Medium", "Large", "X-Large"]
    heights = list(gui.CHAT_PANE_SIZES.values())
    assert heights == sorted(heights) and len(set(heights)) == len(heights)
    # Every option respects the CHAT_MIN_ROWS floor.
    assert all(h >= gui.CHAT_MIN_ROWS for h in heights)
    # Default is large-ish and substantially bigger than the old 8-row strip.
    assert gui.DEFAULT_CHAT_PANE_SIZE == "Large"
    assert gui.chat_pane_rows(gui.DEFAULT_CHAT_PANE_SIZE) >= 16


def test_chat_pane_rows_never_below_floor():
    # Even an unknown label (or Small) resolves to >= CHAT_MIN_ROWS so the chat can never be tuned
    # below ~8 visible rows.
    assert gui.chat_pane_rows("Small") >= gui.CHAT_MIN_ROWS
    assert gui.chat_pane_rows("no_such_label") >= gui.CHAT_MIN_ROWS


def test_right_split_give_and_take_trades_space_with_floors():
    # The two size controls TRADE vertical space: a bigger chat raises the chat weight, a bigger
    # chart raises the graph weight, and both weights stay >= GRAPH_MIN_WEIGHT so neither collapses.
    # Default (Large chart, Large chat) is roughly 1:1 so the chat is a proper panel, not a strip.
    g0, c0 = gui.right_split_weights("Large", "Large")
    assert g0 == c0  # balanced ~1:1 default

    # Enlarging the CHAT raises the chat's share above the graph's.
    g1, c1 = gui.right_split_weights("Large", "X-Large")
    assert c1 > g1 and c1 > c0

    # Enlarging the CHART raises the graph's share above the chat's.
    g2, c2 = gui.right_split_weights("X-Large", "Large")
    assert g2 > c2 and g2 > g0

    # Both weights always keep a floor so neither the chat nor the graphs can be reduced to nothing.
    for chart in gui.CHART_SIZES:
        for chat in gui.CHAT_PANE_SIZES:
            g, c = gui.right_split_weights(chart, chat)
            assert g >= gui.GRAPH_MIN_WEIGHT and c >= gui.GRAPH_MIN_WEIGHT


def test_on_chat_pane_size_change_retunes_height_and_split():
    # Driving the chat-pane-size handler must re-apply the give-and-take split (row weights +
    # minsizes) and retune the history Text height, WITHOUT recreating a canvas. Use a stub self
    # that records the config/rowconfigure calls (no real Tk widgets, no display).
    calls = {"history": [], "right_rows": [], "chat_rows": [], "redrew": False}

    class FakeHistory:
        def config(self, **kw):
            calls["history"].append(kw)

    class FakeRightPanel:
        def rowconfigure(self, idx, **kw):
            calls["right_rows"].append((idx, kw))

    class FakeChatFrame:
        def rowconfigure(self, idx, **kw):
            calls["chat_rows"].append((idx, kw))

    fake_self = SimpleNamespace(
        chart_size_var=SimpleNamespace(get=lambda: "Large"),
        chat_pane_var=SimpleNamespace(get=lambda: "X-Large"),
        chat_history=FakeHistory(),
        _right_panel=FakeRightPanel(),
        _chat_frame=FakeChatFrame(),
        timeline_frame=None,  # nothing drawn -> no redraw path
    )
    fake_self._apply_right_split = lambda: gui.UserGUI._apply_right_split(fake_self)
    gui.UserGUI.on_chat_pane_size_change(fake_self)
    # History height retuned to the X-Large row count.
    assert calls["history"][0]["height"] == gui.chat_pane_rows("X-Large")
    # Both right-panel graph/chat rows got weights with a minsize floor.
    graph_row = next(kw for idx, kw in calls["right_rows"] if idx == 1)
    chat_row = next(kw for idx, kw in calls["right_rows"] if idx == 2)
    assert graph_row["minsize"] >= 1 and chat_row["minsize"] >= 1
    # Enlarging the chat tilts weight toward the chat row.
    assert chat_row["weight"] > graph_row["weight"]
    # The chat-frame history row keeps its own minsize floor.
    assert any(idx == 1 and kw.get("minsize", 0) >= 1 for idx, kw in calls["chat_rows"])


def test_default_chat_history_is_large_and_bigger_than_old():
    # BUG/UX: the chat must open as a tall panel (>= ~16 rows), clearly bigger than the old 8-row
    # strip. Construct the GUI headlessly (skip if no display) and inspect the real Text height.
    assert gui.chat_pane_rows(gui.DEFAULT_CHAT_PANE_SIZE) > 8
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - no display available in CI
        pytest.skip(f"no Tk display: {exc}")
    try:
        app = gui.UserGUI(root)
        root.update_idletasks()
        assert int(app.chat_history.cget("height")) >= 16
        # The chat-pane-size dropdown exists and is distinct from the text-size (font) dropdown.
        assert str(app.chat_pane_var.get()) == gui.DEFAULT_CHAT_PANE_SIZE
        assert str(app.chat_size_var.get()) == gui.DEFAULT_CHAT_SIZE
        # wrap="word" is preserved so long replies wrap.
        assert str(app.chat_history.cget("wrap")) == "word"
    finally:
        root.destroy()


def test_chat_pane_size_change_keeps_one_axes_and_click_intact():
    # Changing the chat-pane size must trigger the deterministic redraw (one axes per pane, no
    # doubling) AND leave click-to-select working. Reuse the resize fixture's real figures/frame.
    fake_self, f1, f2 = _resize_fixture_self()
    # Add the attributes the chat-pane handler needs (give-and-take + chat widgets), recording them.
    recorded = {}

    class FakeHistory:
        def config(self, **kw):
            recorded["history"] = kw

    class FakeRP:
        def rowconfigure(self, idx, **kw):
            recorded.setdefault("rp", []).append((idx, kw))

    class FakeCF:
        def rowconfigure(self, idx, **kw):
            recorded.setdefault("cf", []).append((idx, kw))

    fake_self.chart_size_var = SimpleNamespace(get=lambda: "Large")
    fake_self.chat_pane_var = SimpleNamespace(get=lambda: "X-Large")
    fake_self.chat_history = FakeHistory()
    fake_self._right_panel = FakeRP()
    fake_self._chat_frame = FakeCF()
    fake_self._apply_right_split = lambda: gui.UserGUI._apply_right_split(fake_self)

    fake_self._draw_panes()  # initial draw -> exactly one axes each
    gui.UserGUI.on_chat_pane_size_change(fake_self)
    assert len(f1.axes) == 1 and len(f2.axes) == 1  # no doubling after the relayout redraw

    # Click-to-select still resolves after the chat-size relayout (classify_click is pure on the
    # frame, unaffected by the chat pane's row heights).
    click_ts = fake_self.timeline_frame.index[10]
    result = gui.timeline.classify_click(fake_self.timeline_frame, "Ridge", 0.5, click_ts)
    assert result["kind"] == "alert"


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
