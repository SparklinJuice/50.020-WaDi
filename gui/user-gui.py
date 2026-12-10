from pathlib import Path
import json
import os
import sys
import threading
import urllib.error
import urllib.request
import tkinter as tk
from tkinter import ttk
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# This file name is hyphenated and loaded by path in tests, so the sibling `timeline` module is not
# importable by default; put gui/ on sys.path so `import timeline` works whether the app is run as a
# script or loaded via importlib.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline  # noqa: E402  (pure, Tk-free timeline builders shared with the tests)
import replay  # noqa: E402  (pure, Tk-free replay controller + mode selection)

# Repo-root relative to this file (gui/user-gui.py -> repo root is the parent of gui/).
REPO_ROOT = Path(__file__).resolve().parents[1]
# Which experiment's static alerts.json the GUI loads. Override with GUI_EXPERIMENT.
EXPERIMENT = os.getenv("GUI_EXPERIMENT", "lstm_ae_unsupervised_v3")
# FastAPI backend that serves /api/chat (start it before chatting). Override with GUI_BACKEND_URL.
BACKEND_URL = os.getenv("GUI_BACKEND_URL", "http://localhost:8000")


def load_alerts(experiment=EXPERIMENT, root=REPO_ROOT):
    """Load a specific experiment's static alerts.json export (deterministic, not last-glob-match)."""
    path = root / "lstmae" / "artifacts" / experiment / "ui" / "alerts.json"
    if not path.is_file():
        raise FileNotFoundError(f"alerts export not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# Playback speeds offered in the Speed dropdown. The label is what the dropdown shows; the value is
# the speed multiplier, which maps (via replay.chunk_for_speed) to how many windows advance per
# animation tick. The Tk `after` delay is a small fixed floor (ANIM_DELAY_MS); throughput scales by
# the per-tick chunk, so higher speeds sweep more windows per tick rather than starving the UI loop
# with an ever-shrinking delay. "Max" sweeps the ~17k-window timeline in a handful of animated ticks;
# "Instant" jumps straight to the final revealed state in one draw (no sweep).
SPEED_CHOICES = {
    "1x": 1.0,
    "10x": 10.0,
    "40x": 40.0,
    "100x": 100.0,
    "400x": 400.0,
    "Max": 2000.0,
    "Instant": float("inf"),
}
# Snappy out of the box: at 100x the whole timeline sweeps in a few seconds.
DEFAULT_SPEED_LABEL = "100x"
# Fixed Tk `after` delay (ms) between animation ticks. Kept well above the ~15ms UI-starvation floor
# so the main loop stays responsive; speed is varied by the per-tick chunk size, not this delay.
ANIM_DELAY_MS = 30
# Default per-pane detector pairing (the task's suggested strong pairing: Ridge + LSTM-AE).
DEFAULT_TOP_MODEL = "Ridge"
DEFAULT_BOTTOM_MODEL = "LSTM-Autoencoder"

# Chatbot text-size dropdown: label -> point size for the chat history (and input) FONT. Changing it
# live reconfigures the chat fonts so long LLM replies are easier to read at the operator's chosen
# size. This is DISTINCT from the chat-pane-HEIGHT dropdown below (CHAT_PANE_SIZES): this one only
# changes the font point size, not how many rows the chat pane shows. Medium is the sensible default.
CHAT_SIZES = {"Small": 8, "Medium": 10, "Large": 13}
DEFAULT_CHAT_SIZE = "Medium"

# Chart-size dropdown: label -> (figsize, dpi) for EACH of the two stacked timeline panes. The
# figsize is DECOUPLED from the Tk layout: the canvases fill their weighted grid cells via
# sticky="nsew" (see right_panel/graph_frame), so the final on-screen size is governed by the grid,
# not by these inches. We keep the inches MODEST (and never push them back onto the Tk widget with
# forward=True) so a big chart size can never force the graph rows past their weight share and
# squeeze the chat pane off the window (BUG 1). The chart size still changes the figure's internal
# scale (axes/font proportions and the rendered resolution via dpi) and is applied with a clean
# fig.clear() + single rebuild + draw_idle() so nothing doubles (BUG 3). "Large" is the default.
CHART_SIZES = {
    "Small": ((6.0, 2.0), 100),
    "Medium": ((6.5, 2.4), 100),
    "Large": ((7.0, 2.8), 100),
    "X-Large": ((7.5, 3.2), 110),
}
DEFAULT_CHART_SIZE = "Large"
# Minimum chat-history height in text rows. The chat pane must ALWAYS stay usable (history + input)
# no matter how tall the graphs get, so the history Text keeps this many rows as a hard floor (its
# row also gets a grid minsize), i.e. the chat can never be squeezed to a 1px sliver (BUG 1).
CHAT_MIN_ROWS = 8

# Chat-pane-SIZE dropdown: label -> chat-history height in TEXT ROWS. This is a SEPARATE control
# from the text-size (font) dropdown above (CHAT_SIZES): it governs how TALL the chat pane is (how
# many lines of an LLM reply show without clipping), not the font. Every option is >= CHAT_MIN_ROWS
# so the floor is always respected, and the options increase strictly so the dropdown drives a real,
# visible change in pane height. The default is deliberately large-ish ("Large" = 18 rows) so long
# LLM replies are readable out of the box instead of clipped in a ~5-line strip.
CHAT_PANE_SIZES = {"Small": 8, "Medium": 12, "Large": 18, "X-Large": 24}
DEFAULT_CHAT_PANE_SIZE = "Large"

# Give-and-take between the two size controls on a single ~1010-wide window: the graph area and the
# chat area TRADE vertical space via their right_panel row weights rather than both demanding max
# and squeezing each other off-screen. This maps (chart-size label, chat-pane-size label) -> an
# integer (graph_row_weight, chat_row_weight). A BIGGER chat tilts weight toward the chat; a BIGGER
# chart tilts it toward the graphs. Both weights stay >= GRAPH_MIN_WEIGHT so neither side can be
# reduced to nothing (combined with the row minsizes below, both the chat and the graphs always stay
# visibly present). The chat-history row height (rows) is driven separately by CHAT_PANE_SIZES, so
# the chat never drops below CHAT_MIN_ROWS visible rows either.
GRAPH_MIN_WEIGHT = 2
# Hard pixel minsizes so neither area collapses on a single window regardless of the weights: the
# graph row always keeps enough height to show both panes, and the chat row/history always keep
# enough for ~CHAT_MIN_ROWS of text plus the header and input.
GRAPH_MIN_ROW_MINSIZE = 260
CHAT_ROW_MINSIZE = 260
CHAT_HISTORY_ROW_MINSIZE = 150
# Per-control "pressure" toward its own area, summed into the row weights. Larger chat/chart ->
# more pressure toward that area and (relatively) less toward the other, so they trade space.
_CHAT_PRESSURE = {"Small": 0, "Medium": 1, "Large": 2, "X-Large": 3}
_CHART_PRESSURE = {"Small": 0, "Medium": 1, "Large": 2, "X-Large": 3}


def right_split_weights(chart_size=DEFAULT_CHART_SIZE, chat_size=DEFAULT_CHAT_PANE_SIZE):
    """Map (chart-size, chat-pane-size) -> (graph_row_weight, chat_row_weight) for the right column.

    The two size controls trade vertical space: a bigger chat raises the chat weight (and relatively
    lowers the graph's share), a bigger chart raises the graph weight. Both weights are clamped to a
    floor (GRAPH_MIN_WEIGHT) so neither the chat nor the graphs can collapse. With the default
    (Large chart, Large chat) this yields roughly a 1:1 split so the chat is a proper panel, not a
    strip.
    """
    graph_w = GRAPH_MIN_WEIGHT + _CHART_PRESSURE.get(chart_size, 2)
    chat_w = GRAPH_MIN_WEIGHT + _CHAT_PRESSURE.get(chat_size, 2)
    return graph_w, chat_w


def chat_pane_rows(chat_size=DEFAULT_CHAT_PANE_SIZE):
    """Chat-history height in rows for a chat-pane-size label, never below the CHAT_MIN_ROWS floor."""
    return max(CHAT_MIN_ROWS, CHAT_PANE_SIZES.get(chat_size, CHAT_PANE_SIZES[DEFAULT_CHAT_PANE_SIZE]))


def parse_llm_bold_segments(text):
    """Split an LLM reply into (segment_text, is_bold) runs for rendering real bold in the chat pane.

    Two things are bolded, with their markers stripped so no literal ``**`` is shown:
      - The leading TRIAGE LINE (the first line, e.g. ``HIGH — verify 1_MV_001_STATUS ...``): the
        whole first line renders bold so the operator sees severity + action at a glance. A first
        line is treated as a triage line only when it begins with a LOW/MEDIUM/HIGH/CRITICAL band.
      - Any markdown ``**bold**`` spans the model emits anywhere in the reply.

    Returns a list of ``(text, is_bold)`` tuples whose concatenated ``text`` equals the input with
    every ``**`` marker removed. The caller inserts each run with the right tags.
    """
    if not text:
        return [("", False)]

    # Peel the triage line off the front so it is bolded as a whole (markers inside it still strip).
    newline = text.find("\n")
    if newline == -1:
        head, tail = text, ""
    else:
        head, tail = text[: newline + 1], text[newline + 1:]
    head_stripped = head.lstrip()
    is_triage = any(
        head_stripped.startswith(band) for band in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    )

    segments = []
    if is_triage:
        # The whole first line is bold; remove any ** markers within it.
        segments.append((head.replace("**", ""), True))
        body = tail
    else:
        body = text

    # Render markdown **bold** in the remaining body. Split on the ** marker; odd-indexed chunks are
    # the bold spans. A dangling unmatched ** (odd count) is treated as literal-free plain text.
    parts = body.split("**")
    if len(parts) % 2 == 0:  # unbalanced markers -> no reliable bold spans; strip markers, plain
        segments.append((body.replace("**", ""), False))
    else:
        for i, part in enumerate(parts):
            if part == "":
                continue
            segments.append((part, i % 2 == 1))
    if not segments:
        segments.append(("", False))
    return segments


class DetectorUnavailable(RuntimeError):
    """Raised when the backend is up but its live detector is unavailable (HTTP 503)."""


def build_chat_payload(message, context=None):
    """Build the /api/chat request body shared by manual chat and the proactive trigger.

    Shape: ``{"message": ...}`` with ``"context"`` added only when a non-None alert context is
    given, matching the server contract (the backend grounds the reply in the context when present).
    """
    payload = {"message": message}
    if context is not None:
        payload["context"] = context
    return payload


def _post_json(url, body, timeout=60):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def request_chat_reply(prompt, context=None, backend_url=BACKEND_URL):
    """POST the prompt (and optional selected-alert context) to the backend /api/chat endpoint.

    Returns the assistant text. Raises on transport/HTTP errors so the caller can show the failure.
    """
    body = _post_json(f"{backend_url.rstrip('/')}/api/chat", build_chat_payload(prompt, context))
    return body["reply"]


def fetch_meta(backend_url=BACKEND_URL, timeout=5):
    """GET /api/meta so the GUI can pick LIVE vs ANIMATED. Raises on transport error (treat as down)."""
    req = urllib.request.Request(f"{backend_url.rstrip('/')}/api/meta", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def start_replay(backend_url=BACKEND_URL, speed=40.0, lead_seconds=900,
                 start_timestamp=None, eval_mode=False, timeout=30):
    """POST /api/replay/start. Translate a 503 (detector down) into DetectorUnavailable to fall back."""
    body = {"lead_seconds": lead_seconds, "speed": speed, "eval_mode": eval_mode}
    if start_timestamp is not None:
        body["start_timestamp"] = start_timestamp
    try:
        return _post_json(f"{backend_url.rstrip('/')}/api/replay/start", body, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            raise DetectorUnavailable("backend detector unavailable (503)") from exc
        raise


def set_replay_speed(speed, backend_url=BACKEND_URL, timeout=10):
    """POST /api/replay/speed to retarget the live replay mid-run."""
    return _post_json(f"{backend_url.rstrip('/')}/api/replay/speed", {"speed": speed}, timeout=timeout)


def pause_replay(backend_url=BACKEND_URL, timeout=10):
    return _post_json(f"{backend_url.rstrip('/')}/api/replay/pause", {}, timeout=timeout)


def resume_replay(backend_url=BACKEND_URL, timeout=10):
    return _post_json(f"{backend_url.rstrip('/')}/api/replay/resume", {}, timeout=timeout)

class UserGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Anormalies Detection Tool")
        # The two stacked timeline panes need real estate to be readable, so the window opens large.
        # macOS does not honour Tk's state('zoomed'), so we use a big explicit geometry (resizable,
        # so the operator can grow it further and the now-expanding graph rows absorb the space).
        self.root.geometry("1400x980")

        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.alerts_data = []
        self.selected_context = None  # the currently selected alert's llm_context (for chat grounding)

        # Replay/animation state. The aligned frame + thresholds are loaded lazily on first Start.
        self.timeline_frame = None
        self.thresholds = None
        self.attack_mask = None
        self.top_sensors = {}           # per-window top-sensor attribution for replay alert contexts
        self.replay_controller = None   # ReplayController for Mode B
        self.replay_mode = None         # "live" | "animated" | None
        self.replay_running = False
        self._anim_job = None           # the pending root.after id for the Mode B loop
        self._proactive_busy = False    # one proactive explanation in flight at a time
        self.alert_contexts = {}        # listbox index -> llm_context for proactive/selected chat

        main = ttk.Frame(root, padding = 14)
        ttk.Label(main, text="Anormalies Detection Tool", font=("Sans", 16, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 14))

        self.main_panel()
        self.right_panel()

    # Define placement of UI widgets
    def main_panel(self):
        main_panel = ttk.Frame(self.root, padding=10)
        main_panel.grid(row=0, column=0, sticky="nsew")
        main_panel.columnconfigure(0, weight=1)
        main_panel.rowconfigure(0, weight=0)
        main_panel.rowconfigure(1, weight=1)
        main_panel.rowconfigure(2, weight=2)

        self.top_text = tk.Text(main_panel, height=2, bg="#bfbfbf")
        self.top_text.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        self.set_readonly_text(self.top_text, "Ready...")

        list_frame = ttk.Frame(main_panel)
        list_frame.grid(row=1, column=0, sticky="nsew", pady=(0,10))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        self.middle_listbox = tk.Listbox(list_frame, exportselection=False)
        self.middle_listbox.grid(row=0, column=0, sticky="nsew")
        self.middle_listbox.bind("<<ListboxSelect>>", self.on_item_select)

        scrollbar = ttk.Scrollbar(list_frame, command=self.middle_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.middle_listbox.config(yscrollcommand=scrollbar.set)

        # Detail/context pane: black text on the grey background so the selected alert's JSON is
        # legible (the rest of the dark theme is unchanged).
        self.bottom_text = tk.Text(main_panel, height=6, state="disabled", bg="#bfbfbf",
                                   fg="black")
        self.bottom_text.grid(row=2, column=0, sticky="nsew")

    def right_panel(self):
        right_panel = ttk.Frame(self.root, padding=10)
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=0)       # button bar: fixed height
        self._right_panel = right_panel
        # The graph and chat rows TRADE vertical space via the give-and-take weights (see
        # right_split_weights): the default (Large chart, Large chat) is roughly 1:1 so the chat is a
        # proper panel, not a strip. _apply_right_split() sets the actual weights/minsizes below once
        # the chat widgets exist, and re-applies them live when either size dropdown changes.
        graph_w, chat_w = right_split_weights(DEFAULT_CHART_SIZE, DEFAULT_CHAT_PANE_SIZE)
        right_panel.rowconfigure(1, weight=graph_w)  # graph area
        right_panel.rowconfigure(2, weight=chat_w)   # chat area

        btn_frame = ttk.Frame(right_panel)
        btn_frame.grid(row=0, column=0, sticky="nsew", pady=(0,5))
        for c in range(7):
            btn_frame.columnconfigure(c, weight=1)
        self.run_btn = ttk.Button(btn_frame, text="Run Detector", command=self.run_detector)
        self.run_btn.grid(row=0, column=0, padx=1)
        self.start_btn = ttk.Button(btn_frame, text="Start", command=self.start_replay_clicked)
        self.start_btn.grid(row=0, column=1, padx=1)
        self.pause_btn = ttk.Button(btn_frame, text="Pause", command=self.pause_resume_clicked,
                                    state="disabled")
        self.pause_btn.grid(row=0, column=2, padx=1)
        self.stop_btn = ttk.Button(btn_frame, text="Stop", command=self.stop_replay_clicked,
                                   state="disabled")
        self.stop_btn.grid(row=0, column=3, padx=1)
        self.clear_btn = ttk.Button(btn_frame, text="Clear", command=self.clear_all)
        self.clear_btn.grid(row=0, column=4, padx=1)
        ttk.Label(btn_frame, text="Speed").grid(row=0, column=5, sticky="e")
        self.speed_var = tk.StringVar(value=DEFAULT_SPEED_LABEL)
        self.speed_box = ttk.Combobox(btn_frame, textvariable=self.speed_var,
                                      values=list(SPEED_CHOICES), width=7, state="readonly")
        self.speed_box.grid(row=0, column=6, padx=1)
        self.speed_box.bind("<<ComboboxSelected>>", self.on_speed_change)

        # Graphs. The two canvas rows (1 and 3) now carry weight so they GROW with the window; the
        # title/control rows (0 and 2) stay fixed. The canvases grid with sticky="nsew" so they fill
        # the expanded cell. graph_frame itself is sticky="nsew" within the (weighted) right_panel
        # row so the whole graph area expands.
        graph_frame = ttk.Frame(right_panel)
        graph_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        graph_frame.columnconfigure(0, weight=1)
        graph_frame.columnconfigure(1, weight=1)
        graph_frame.rowconfigure(0, weight=0)   # top pane title/controls: fixed
        graph_frame.rowconfigure(1, weight=1)   # top canvas: expands
        graph_frame.rowconfigure(2, weight=0)   # bottom pane title/controls: fixed
        graph_frame.rowconfigure(3, weight=1)   # bottom canvas: expands

        # Default per-pane figure size from the chart-size dropdown (Large out of the box).
        (chart_w, chart_h), chart_dpi = CHART_SIZES[DEFAULT_CHART_SIZE]

        # Each pane has its own detector dropdown; the pane title binds to the selected model so it
        # is never mislabeled. Default pairing: Ridge on top, LSTM-AE on bottom. Each row also holds
        # a chart-size dropdown (top row) and per-pane Expand button (pops the pane out big).
        model_names = list(timeline.MODEL_COLUMNS)
        top_row = ttk.Frame(graph_frame)
        top_row.grid(row=0, column=0, columnspan=2, pady=(0,5), sticky="ew")
        self.top_model_var = tk.StringVar(value=DEFAULT_TOP_MODEL)
        self.top_title = ttk.Label(top_row, textvariable=self.top_model_var, font=("Sans", 12, "bold"))
        self.top_title.grid(row=0, column=0, padx=(0,8))
        self.top_model_box = ttk.Combobox(top_row, textvariable=self.top_model_var,
                                          values=model_names, width=16, state="readonly")
        self.top_model_box.grid(row=0, column=1)
        self.top_model_box.bind("<<ComboboxSelected>>", self.on_detector_change)
        # Chart-size dropdown lives on the top control row; it scales BOTH panes' figure size.
        ttk.Label(top_row, text="Chart").grid(row=0, column=2, sticky="e", padx=(12, 2))
        self.chart_size_var = tk.StringVar(value=DEFAULT_CHART_SIZE)
        self.chart_size_box = ttk.Combobox(top_row, textvariable=self.chart_size_var,
                                           values=list(CHART_SIZES), width=8, state="readonly")
        self.chart_size_box.grid(row=0, column=3)
        self.chart_size_box.bind("<<ComboboxSelected>>", self.on_chart_size_change)
        ttk.Button(top_row, text="Expand",
                   command=lambda: self.expand_pane(self.top_model_var)).grid(
            row=0, column=4, padx=(8, 0))

        self.iforest_fig = Figure(figsize=(chart_w, chart_h), dpi=chart_dpi)
        self.iforest_canvas = FigureCanvasTkAgg(self.iforest_fig, master=graph_frame)
        self.iforest_canvas.get_tk_widget().grid(row=1, column=0, columnspan=2, pady=(0,10),
                                                 sticky="nsew")
        # Click-to-select: map a click on this pane to the nearest alert/attack (see on_graph_click).
        self.iforest_canvas.mpl_connect(
            "button_press_event",
            lambda event: self.on_graph_click(event, self.top_model_var))
        # Double-click the pane to pop it out big in its own resizable window (robust fallback).
        self.iforest_canvas.get_tk_widget().bind(
            "<Double-Button-1>", lambda event: self.expand_pane(self.top_model_var))

        bottom_row = ttk.Frame(graph_frame)
        bottom_row.grid(row=2, column=0, columnspan=2, pady=(0,5), sticky="ew")
        self.bottom_model_var = tk.StringVar(value=DEFAULT_BOTTOM_MODEL)
        self.bottom_title = ttk.Label(bottom_row, textvariable=self.bottom_model_var,
                                      font=("Sans", 12, "bold"))
        self.bottom_title.grid(row=0, column=0, padx=(0,8))
        self.bottom_model_box = ttk.Combobox(bottom_row, textvariable=self.bottom_model_var,
                                             values=model_names, width=16, state="readonly")
        self.bottom_model_box.grid(row=0, column=1)
        self.bottom_model_box.bind("<<ComboboxSelected>>", self.on_detector_change)
        ttk.Button(bottom_row, text="Expand",
                   command=lambda: self.expand_pane(self.bottom_model_var)).grid(
            row=0, column=2, padx=(12, 0))

        self.lstmae_fig = Figure(figsize=(chart_w, chart_h), dpi=chart_dpi)
        self.lstmae_canvas = FigureCanvasTkAgg(self.lstmae_fig, master=graph_frame)
        self.lstmae_canvas.get_tk_widget().grid(row=3, column=0, columnspan=2, pady=(0,10),
                                                sticky="nsew")
        self.lstmae_canvas.mpl_connect(
            "button_press_event",
            lambda event: self.on_graph_click(event, self.bottom_model_var))
        self.lstmae_canvas.get_tk_widget().bind(
            "<Double-Button-1>", lambda event: self.expand_pane(self.bottom_model_var))

        # Chatbot. The chat pane is now a PROPER PANEL (not a bottom strip): its history Text opens
        # tall (DEFAULT_CHAT_PANE_SIZE rows) so long LLM replies are readable without clipping, and
        # its height is tunable live via the chat-size dropdown. The chat pane must also stay visible
        # and usable at EVERY chart size (BUG 1), so its right_panel row and the history row inside
        # the frame both get minsize floors; combined with the decoupled, modest figure inches the
        # graphs can no longer push the chat off the window, and the give-and-take weights
        # (right_split_weights) keep both areas present.
        self._chat_frame = chat_frame = ttk.Frame(right_panel)
        chat_frame.grid(row=2, column=0, sticky="nsew")
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=0)
        chat_frame.rowconfigure(1, weight=1)   # history: weight + minsize set in _apply_right_split
        chat_frame.rowconfigure(2, weight=0)

        chat_header = ttk.Frame(chat_frame)
        chat_header.grid(row=0, column=0, pady=(0, 5), columnspan=2, sticky="ew")
        chat_header.columnconfigure(0, weight=1)
        ttk.Label(chat_header, text="Chatbot", font=("Sans", 12, "bold")).grid(
            row=0, column=0, sticky="w")
        # Chat SIZE dropdown (pane height) — styled like the Speed/Chart/Text dropdowns. Changes how
        # many rows the chat pane shows live; DISTINCT from the "Text" font-size dropdown beside it.
        # Default large-ish so the chat is big out of the box.
        ttk.Label(chat_header, text="Chat size").grid(row=0, column=1, sticky="e", padx=(8, 2))
        self.chat_pane_var = tk.StringVar(value=DEFAULT_CHAT_PANE_SIZE)
        self.chat_pane_box = ttk.Combobox(chat_header, textvariable=self.chat_pane_var,
                                          values=list(CHAT_PANE_SIZES), width=8, state="readonly")
        self.chat_pane_box.grid(row=0, column=2, sticky="e")
        self.chat_pane_box.bind("<<ComboboxSelected>>", self.on_chat_pane_size_change)
        # Chat text-size (FONT) dropdown (styled like the Speed/detector dropdowns): changes the chat
        # font size live. Sensible default Medium.
        ttk.Label(chat_header, text="Text").grid(row=0, column=3, sticky="e", padx=(8, 2))
        self.chat_size_var = tk.StringVar(value=DEFAULT_CHAT_SIZE)
        self.chat_size_box = ttk.Combobox(chat_header, textvariable=self.chat_size_var,
                                          values=list(CHAT_SIZES), width=8, state="readonly")
        self.chat_size_box.grid(row=0, column=4, sticky="e")
        self.chat_size_box.bind("<<ComboboxSelected>>", self.on_chat_size_change)

        chat_pt = CHAT_SIZES[DEFAULT_CHAT_SIZE]
        # wrap="word" so long LLM replies wrap within the pane instead of overflowing horizontally.
        # The default height is chat_pane_rows(DEFAULT_CHAT_PANE_SIZE) (large-ish, >= CHAT_MIN_ROWS)
        # so the chat is a tall panel out of the box; the chat-size dropdown retunes it live and the
        # CHAT_MIN_ROWS floor keeps it from ever being crushed to a sliver by the graphs (BUG 1).
        self.chat_history = tk.Text(chat_frame, height=chat_pane_rows(DEFAULT_CHAT_PANE_SIZE),
                                    state="disabled", bg="#bfbfbf",
                                    font=("Sans", chat_pt), wrap="word")
        self.chat_history.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.chat_history.tag_configure("user", foreground="#298032")
        self.chat_history.tag_configure("llm", foreground="#6f59e8")
        # Bold variants keep the per-speaker colour but use a bold font, so the triage line and any
        # markdown **bold** segments render as real bold text (never literal asterisks).
        self.chat_history.tag_configure("user_bold", foreground="#298032",
                                        font=("Sans", chat_pt, "bold"))
        self.chat_history.tag_configure("llm_bold", foreground="#6f59e8",
                                        font=("Sans", chat_pt, "bold"))

        self.chat_input = ttk.Entry(chat_frame, font=("Sans", chat_pt))
        self.chat_input.grid(row=2, column=0, sticky="ew", padx=(0,5))
        self.chat_input.bind("<Return>", self.send_chat_input)

        self.chat_btn = ttk.Button(chat_frame, text="Send", command=self.send_chat_input)
        self.chat_btn.grid(row=2, column=1)

        # Apply the initial give-and-take split (row weights + minsizes) now that both size vars and
        # the chat widgets exist.
        self._apply_right_split()

    def _apply_right_split(self):
        # Set the right column's graph/chat row weights and minsizes from the current chart-size and
        # chat-pane-size so the two areas TRADE vertical space (give-and-take) while neither can
        # collapse. Called at construction and live whenever either size dropdown changes.
        #
        # Floors (so nothing gets crushed on a single ~1010-wide window, BUG 1):
        #   - the chat history keeps >= CHAT_MIN_ROWS visible rows (height + a row minsize), so the
        #     chat is always usable no matter how big the charts are;
        #   - the graph row keeps a minsize and a weight >= GRAPH_MIN_WEIGHT, so the graphs are
        #     always visibly present no matter how big the chat is.
        chart_size = self.chart_size_var.get()
        chat_size = self.chat_pane_var.get()
        graph_w, chat_w = right_split_weights(chart_size, chat_size)
        self._right_panel.rowconfigure(1, weight=graph_w, minsize=GRAPH_MIN_ROW_MINSIZE)
        self._right_panel.rowconfigure(2, weight=chat_w, minsize=CHAT_ROW_MINSIZE)

        rows = chat_pane_rows(chat_size)
        # Retune the history Text height (rows) live; the CHAT_MIN_ROWS floor is enforced in
        # chat_pane_rows so the chat can never drop below ~8 visible rows.
        self.chat_history.config(height=rows)
        # The history row inside the chat frame keeps a minsize so it never collapses to a sliver.
        self._chat_frame.rowconfigure(1, weight=1, minsize=CHAT_HISTORY_ROW_MINSIZE)

    def on_chat_pane_size_change(self, event=None):
        # Chat-pane-SIZE (height) handler: re-apply the give-and-take split so the chat grows/shrinks
        # and the graphs trade the complementary space. This only changes row weights/minsizes and
        # the history Text's row count; it does NOT recreate any canvas. If the graphs need a
        # relayout redraw, reuse the deterministic single clear()+rebuild path (_draw_panes) so the
        # graphs never double (BUG 3) and the click-to-select binding stays intact (BUG 2).
        self._apply_right_split()
        if getattr(self, "timeline_frame", None) is None:
            return
        if self.replay_controller is not None and self.replay_mode == "animated":
            idx = self.replay_controller.index
            ts = self.timeline_frame.index[idx] if idx >= 0 else None
            self._draw_panes(playhead_x=ts, reveal_upto=max(idx, 0))
        else:
            self._draw_panes()

    # --- Helper Functions ---
    def run_detector(self):
        # Load the chosen experiment's alert export and show it. The alerts are produced offline by
        # lstmae/export_ui_outputs.py; the FastAPI backend is only needed for the chat panel.
        try:
            self.sample_get_alert()
        except FileNotFoundError as exc:
            self.set_readonly_text(self.top_text, f"Could not load alerts: {exc}")
            return
        if self.alerts_data:
            self.populate_list()
        else:
            self.set_readonly_text(self.top_text, "No alerts found.")

        # Draw both full-test-set score timelines on a shared time axis. The CSV read + figure build
        # is done off the Tk main thread (reuse the daemon-thread + root.after pattern) so a ~17k-row
        # load never blocks the UI; the actual canvas draw is handed back to the main loop.
        threading.Thread(target=self._load_and_draw_timelines, daemon=True).start()

    def _load_and_draw_timelines(self):
        # Runs in a daemon thread: load the committed aligned timeline (or regenerate it once), then
        # schedule the Tk-side draw. Never touches Tk widgets directly.
        try:
            frame = timeline.load_aligned_timeline()
            thresholds = timeline.load_thresholds()
        except FileNotFoundError:
            self.root.after(0, self._report_timeline_missing)
            return
        except Exception as exc:  # noqa: BLE001 - surface any load failure in the status line
            self.root.after(0, lambda: self.set_readonly_text(
                self.top_text, f"Could not build timelines: {exc}"))
            return
        self.root.after(0, self._render_timelines, frame, thresholds)

    def _render_timelines(self, frame, thresholds):
        # Main-thread draw: cache the loaded frame/thresholds, then draw both panes from their
        # per-pane selected models on the SAME x-axis so the curves line up (and the replay sweep).
        self.timeline_frame = frame
        self.thresholds = thresholds
        self.attack_mask = timeline.attack_mask_from_labels(frame)
        # Load the per-window top-sensor attribution companion once; replay alert contexts use it so
        # the detail pane + proactive chat get real sensor attribution (empty for IsoForest/Ensemble).
        self.top_sensors = timeline.load_top_sensors()
        self._draw_panes()

    def _panes(self):
        """The two (fig, canvas, model_var) triples, top pane first."""
        return (
            (self.iforest_fig, self.iforest_canvas, self.top_model_var),
            (self.lstmae_fig, self.lstmae_canvas, self.bottom_model_var),
        )

    def _draw_panes(self, playhead_x=None, reveal_upto=None):
        # Draw both panes from the cached frame using each pane's selected model and threshold. When
        # `reveal_upto` (an integer index) is given, only the windows up to the playhead are drawn
        # (the Mode B sweep); `playhead_x` draws the vertical playhead marker. The x-axis is always
        # fixed to the FULL range so both panes stay aligned and the playhead advances steadily.
        if self.timeline_frame is None:
            return
        full = self.timeline_frame
        x_min, x_max = timeline.shared_time_range(full)
        if reveal_upto is not None:
            view = full.iloc[: reveal_upto + 1]
            mask = timeline.attack_mask_from_labels(view)
        else:
            view, mask = full, self.attack_mask
        for fig, canvas, model_var in self._panes():
            model = model_var.get()
            threshold = float(self.thresholds[model])
            # Clean rebuild: drop ALL prior axes first so a redraw/resize can never stack a second
            # axes on top of the old one (BUG 3), then build exactly one axes for this pane.
            fig.clear()
            # Red dotted actual-attack lines use the FULL ground-truth mask (reference overlay); the
            # amber model-alert bands reveal only up to the playhead (from `view`'s scores).
            timeline.build_timeline_figure(
                model, view, threshold, mask, figure=fig, playhead_x=playhead_x,
                full_attack_mask=self.attack_mask)
            fig.axes[0].set_xlim(x_min, x_max)
            # Update the SAME canvas in place (never recreate it, so the click binding persists);
            # draw_idle coalesces redraws and avoids the stale double-blit the old forward=True path
            # caused on resize.
            canvas.draw_idle()

    def _report_timeline_missing(self):
        self.set_readonly_text(
            self.top_text,
            "Aligned timeline artifact not found. Regenerate it with: "
            "python gui/build_aligned_timeline.py")

    # --- Detector / speed controls ---
    def on_detector_change(self, event=None):
        # Redraw both panes with the newly selected models. If a replay is mid-sweep, keep the
        # playhead where it is so the new model is revealed up to the same point.
        if self.timeline_frame is None:
            return
        if self.replay_controller is not None and self.replay_mode == "animated":
            idx = self.replay_controller.index
            ts = self.timeline_frame.index[idx] if idx >= 0 else None
            self._draw_panes(playhead_x=ts, reveal_upto=max(idx, 0))
        else:
            self._draw_panes()

    def on_chart_size_change(self, event=None):
        # Scale BOTH timeline figures' internal size to the chosen chart size and cleanly redraw.
        #
        # BUG 3 fix: the resize is DETERMINISTIC. We set the figure dpi/inches and then rebuild each
        # pane through the single clear()+rebuild path (_draw_panes), which does fig.clear() before
        # adding exactly one axes, so no axes/canvas pile up (the old code used set_size_inches(...,
        # forward=True), which pushed the new pixel size onto the Tk widget and triggered a resize
        # redraw of the STALE axes before _draw_panes ran — leaving the previous plot blitted under
        # the new one, i.e. the "doubled" graphs). We never create a new canvas and never call
        # forward=True; the same FigureCanvasTkAgg is updated in place via draw_idle().
        #
        # BUG 1 fix: the inches are modest and NOT forwarded to the Tk widget, so a bigger chart size
        # changes only the figure's internal scale/resolution, never the Tk cell size — the chat pane
        # keeps its minsize and stays visible at every chart size.
        #
        # BUG 2: because the same canvas is kept (never replaced) and the axes are rebuilt cleanly on
        # the SAME x-range, the persistent button_press_event binding keeps mapping clicks correctly
        # after a resize.
        (chart_w, chart_h), chart_dpi = CHART_SIZES.get(
            self.chart_size_var.get(), CHART_SIZES[DEFAULT_CHART_SIZE])
        for fig, _canvas, _ in self._panes():
            fig.set_dpi(chart_dpi)
            fig.set_size_inches(chart_w, chart_h, forward=False)
        # Give-and-take: a bigger chart tilts the right-column weights toward the graphs (and
        # relatively away from the chat), so the two size controls trade vertical space. Guarded so
        # the unit test that drives this handler with a minimal stub self still runs.
        if hasattr(self, "_right_panel") and hasattr(self, "chat_pane_var"):
            self._apply_right_split()
        if self.timeline_frame is None:
            # Nothing drawn yet: clear and redraw the (empty) canvases at the new size.
            for fig, canvas, _ in self._panes():
                fig.clear()
                canvas.draw_idle()
            return
        if self.replay_controller is not None and self.replay_mode == "animated":
            idx = self.replay_controller.index
            ts = self.timeline_frame.index[idx] if idx >= 0 else None
            self._draw_panes(playhead_x=ts, reveal_upto=max(idx, 0))
        else:
            self._draw_panes()

    def expand_pane(self, model_var):
        # Pop a single pane out into a large, resizable matplotlib-in-Tk Toplevel window so the
        # operator can always view a graph at full size regardless of the main layout. Reuses
        # timeline.build_timeline_figure for the selected model (same amber bands + red dotted attack
        # lines + threshold), on the shared x-axis. Needs the timeline loaded (Run Detector/Start).
        if self.timeline_frame is None or self.thresholds is None:
            self.set_readonly_text(
                self.top_text, "Load the timelines first (Run Detector or Start) to expand a chart.")
            return
        model = model_var.get()
        threshold = self.thresholds.get(model)
        if threshold is None:
            return
        win = tk.Toplevel(self.root)
        win.title(f"{model} — timeline")
        win.geometry("1200x700")
        win.columnconfigure(0, weight=1)
        win.rowconfigure(0, weight=1)
        fig = Figure(figsize=(12, 6.5), dpi=100)
        timeline.build_timeline_figure(
            model, self.timeline_frame, float(threshold), self.attack_mask,
            figure=fig, full_attack_mask=self.attack_mask)
        x_min, x_max = timeline.shared_time_range(self.timeline_frame)
        fig.axes[0].set_xlim(x_min, x_max)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        canvas.draw()

    def on_speed_change(self, event=None):
        speed = SPEED_CHOICES.get(self.speed_var.get(), 1.0)
        if self.replay_controller is not None:
            self.replay_controller.set_speed(speed)
        if self.replay_mode == "live" and self.replay_running:
            threading.Thread(
                target=self._call_backend_quietly, args=(set_replay_speed, speed), daemon=True
            ).start()

    def _call_backend_quietly(self, fn, *args):
        try:
            fn(*args, backend_url=BACKEND_URL)
        except Exception:  # noqa: BLE001 - a transient speed/pause call failure must not crash the UI
            pass

    # --- Replay: Start / Pause / Stop ---
    def start_replay_clicked(self):
        if self.replay_running:
            return
        # Ensure the aligned frame is loaded, then probe the backend and pick a mode off the Tk loop.
        self.set_readonly_text(self.top_text, "Starting replay — probing backend ...")
        self.start_btn.config(state="disabled")
        threading.Thread(target=self._begin_replay, daemon=True).start()

    def _begin_replay(self):
        # Daemon thread: load the aligned artifact if needed, choose the mode, then hand back to the
        # Tk loop. Start ALWAYS uses the fast animated Mode B sweep by default (choose_replay_mode
        # defaults to "animated" regardless of detector availability); the live WebSocket mode is
        # reached only behind the GUI_ENABLE_LIVE_REPLAY opt-in. We only probe /api/meta when that
        # opt-in is set, so an available backend never slows down or breaks Start. Never touches Tk
        # widgets directly.
        if self.timeline_frame is None:
            try:
                frame = timeline.load_aligned_timeline()
                thresholds = timeline.load_thresholds()
            except FileNotFoundError:
                self.root.after(0, self._replay_load_failed)
                return
            self.root.after(0, self._render_timelines, frame, thresholds)
        live_opt_in = os.getenv("GUI_ENABLE_LIVE_REPLAY", "").strip().lower() in {"1", "true", "yes"}
        meta = None
        if live_opt_in:
            try:
                meta = fetch_meta(BACKEND_URL)
            except Exception:  # noqa: BLE001 - backend unreachable -> stay on animated default
                meta = None
        mode = replay.choose_replay_mode(meta, allow_live=live_opt_in)
        self.root.after(0, self._launch_replay, mode, meta)

    def _replay_load_failed(self):
        self._report_timeline_missing()
        self.start_btn.config(state="normal")

    def _launch_replay(self, mode, meta):
        # Main thread: wait until the frame is cached (the _render_timelines after() may run first),
        # then start the chosen mode.
        if self.timeline_frame is None:
            self.root.after(50, self._launch_replay, mode, meta)
            return
        self.replay_mode = mode
        self.replay_running = True
        self.pause_btn.config(state="normal", text="Pause")
        self.stop_btn.config(state="normal")
        self.middle_listbox.delete(0, tk.END)
        self.alert_contexts = {}
        speed = SPEED_CHOICES.get(self.speed_var.get(), 1.0)
        if mode == "live":
            self.set_readonly_text(
                self.top_text, "LIVE replay (opt-in): streaming from the backend detector ...")
            threading.Thread(target=self._run_live_replay, args=(speed,), daemon=True).start()
        else:
            self.set_readonly_text(
                self.top_text,
                "ANIMATED replay: sweeping the committed timeline "
                "(playhead reveals the curve; alerts pop as thresholds are crossed).")
            self._start_animation(speed)

    def pause_resume_clicked(self):
        if not self.replay_running or self.replay_controller is None and self.replay_mode != "live":
            return
        if self.pause_btn["text"] == "Pause":
            self.pause_btn.config(text="Resume")
            if self.replay_controller is not None:
                self.replay_controller.pause()
            if self.replay_mode == "live":
                threading.Thread(
                    target=self._call_backend_quietly, args=(pause_replay,), daemon=True).start()
        else:
            self.pause_btn.config(text="Pause")
            if self.replay_controller is not None:
                self.replay_controller.resume()
            if self.replay_mode == "animated":
                self._schedule_animation_step()
            if self.replay_mode == "live":
                threading.Thread(
                    target=self._call_backend_quietly, args=(resume_replay,), daemon=True).start()

    def stop_replay_clicked(self):
        self.replay_running = False
        if self._anim_job is not None:
            self.root.after_cancel(self._anim_job)
            self._anim_job = None
        if self.replay_mode == "live":
            threading.Thread(
                target=self._call_backend_quietly, args=(pause_replay,), daemon=True).start()
        self.replay_controller = None
        self.pause_btn.config(state="disabled", text="Pause")
        self.stop_btn.config(state="disabled")
        self.start_btn.config(state="normal")
        self.set_readonly_text(self.top_text, "Replay stopped.")

    # --- Mode B: animated sweep over the committed aligned timeline ---
    def _start_animation(self, speed):
        models = [self.top_model_var.get(), self.bottom_model_var.get()]
        self.replay_controller = replay.ReplayController(
            self.timeline_frame, models, self.thresholds)
        self.replay_controller.set_speed(speed)
        self._schedule_animation_step()

    def _schedule_animation_step(self):
        if not self.replay_running or self.replay_controller is None:
            return
        if not self.replay_controller.playing:
            return
        self._anim_job = self.root.after(ANIM_DELAY_MS, self._animation_step)

    def _animation_step(self):
        if not self.replay_running or self.replay_controller is None:
            return
        ctrl = self.replay_controller
        # Advance a whole chunk of windows this tick (chunk size grows with speed) and redraw once,
        # so a ~17k-window sweep finishes in seconds while every crossing in the chunk is surfaced.
        chunk = replay.chunk_for_speed(ctrl.speed)
        result = ctrl.step_many(chunk)
        self._draw_panes(playhead_x=result["timestamp"], reveal_upto=result["index"])
        for crossing in result["crossings"]:
            self._append_crossing_alert(crossing)
        due = ctrl.due_explanation()
        if due is not None:
            context = timeline.build_alert_context(
                self.timeline_frame, due, due["model"], self.top_sensors)
            self._trigger_proactive_chat(context, due)
        if result["finished"]:
            self.replay_running = False
            self.pause_btn.config(state="disabled", text="Pause")
            self.stop_btn.config(state="disabled")
            self.start_btn.config(state="normal")
            self.set_readonly_text(
                self.top_text, f"Replay finished — {self.middle_listbox.size()} alerts raised.")
            return
        self._schedule_animation_step()

    def _append_crossing_alert(self, crossing):
        idx = self.middle_listbox.size()
        sev = crossing["severity"]
        label = (f"Alert {idx}: {crossing['model']} @ {crossing['timestamp']} "
                 f"(sev {sev:.2f}x)")
        self.middle_listbox.insert(tk.END, label)
        self.alert_contexts[idx] = timeline.build_alert_context(
            self.timeline_frame, crossing, crossing["model"], self.top_sensors)
        self.middle_listbox.see(tk.END)

    # --- Mode A: live backend replay over the WebSocket ---
    def _run_live_replay(self, speed):
        # Daemon thread: start the backend replay, then consume the WS event stream, marshalling
        # each event back onto the Tk loop via root.after. On 503 or transport error, fall back to
        # animated mode. Never touches Tk widgets directly.
        try:
            start_replay(BACKEND_URL, speed=speed)
        except DetectorUnavailable:
            self.root.after(0, self._fallback_to_animation, "detector unavailable (503)")
            return
        except Exception as exc:  # noqa: BLE001 - backend down mid-start -> fall back
            self.root.after(0, self._fallback_to_animation, f"backend error: {exc}")
            return
        try:
            self._consume_ws()
        except Exception as exc:  # noqa: BLE001 - WS dropped -> fall back so the demo still runs
            self.root.after(0, self._fallback_to_animation, f"stream closed: {exc}")

    def _consume_ws(self):
        # Minimal WebSocket client over the stdlib: the backend only pushes, so we open the socket,
        # do the handshake, and read text frames until "finished". Kept dependency-free on purpose.
        try:
            from websocket import create_connection  # type: ignore
        except Exception:
            # No websocket-client installed: fall back rather than add a hard dependency.
            raise RuntimeError("websocket-client not available")
        ws_url = BACKEND_URL.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + "/ws"
        conn = create_connection(ws_url, timeout=120)
        try:
            while self.replay_running:
                raw = conn.recv()
                if not raw:
                    continue
                event = json.loads(raw)
                self.root.after(0, self._handle_live_event, event)
                if event.get("type") == "finished":
                    break
        finally:
            conn.close()

    def _handle_live_event(self, event):
        etype = event.get("type")
        if etype == "reading":
            # Progressively reveal the live score position in the status line (keeps the panes'
            # committed curves as context; the live point-by-point curve is summarised, not redrawn
            # per tick, to stay responsive).
            if event.get("alerted"):
                self.set_readonly_text(
                    self.top_text,
                    f"LIVE @ {event.get('ts', '?')} — score over threshold "
                    f"(sev {float(event.get('severity', 0.0)):.2f}x)")
        elif etype == "alert_open":
            idx = self.middle_listbox.size()
            start_ts = event.get("start_ts", "?")
            self.middle_listbox.insert(tk.END, f"Alert {idx}: live @ {start_ts}")
            self.middle_listbox.see(tk.END)
            self.update_chat_history(
                "System", f"Live alert opened at {start_ts}; awaiting backend triage ...",
                tag="user")
        elif etype == "explanation":
            # The backend runs the LLM triage/explanation itself (proactive, debounced server-side)
            # and pushes the text; show it without the user typing.
            text = event.get("text")
            if text:
                self.update_chat_history("LLM", text, tag="llm")
        elif etype == "finished":
            self.replay_running = False
            self.pause_btn.config(state="disabled", text="Pause")
            self.stop_btn.config(state="disabled")
            self.start_btn.config(state="normal")
            self.set_readonly_text(
                self.top_text, f"LIVE replay finished — {self.middle_listbox.size()} alerts.")

    def _fallback_to_animation(self, reason):
        if not self.replay_running:
            return
        self.replay_mode = "animated"
        self.set_readonly_text(
            self.top_text,
            f"Backend live replay unavailable ({reason}); falling back to ANIMATED replay offline.")
        speed = SPEED_CHOICES.get(self.speed_var.get(), 1.0)
        self._start_animation(speed)

    # --- Proactive chat trigger (shared by both modes) ---
    def _trigger_proactive_chat(self, context, crossing=None):
        # Fire an automatic /api/chat call for a freshly-opened alert, without the user typing. The
        # busy flag rate-limits to one in-flight explanation; Mode B's controller already debounced
        # which alert to explain, so this just guards overlap.
        if self._proactive_busy or not context:
            return
        self._proactive_busy = True
        ts = context.get("peak_timestamp") or context.get("start_timestamp") or "the latest window"
        prompt = (f"An alert just fired on detector '{context.get('model') or context.get('detector')}' "
                  f"at {ts}. Give the operator triage and a short explanation.")
        self.update_chat_history("System", f"Auto-explaining alert at {ts} ...", tag="user")
        threading.Thread(
            target=self._proactive_worker, args=(prompt, context), daemon=True).start()

    def _proactive_worker(self, prompt, context):
        try:
            reply = request_chat_reply(prompt, context=context, backend_url=BACKEND_URL)
        except urllib.error.URLError:
            reply = ("[backend offline] Live explanation needs the chat backend. Start it with: "
                     "cd lstmae && DEMO_SEED=1 uvicorn demo.server:app --port 8000")
        except Exception as exc:  # noqa: BLE001 - surface failure in the chat pane, keep running
            reply = f"Proactive explanation failed: {exc}"
        self.root.after(0, self._handle_proactive_reply, reply)

    def _handle_proactive_reply(self, reply):
        self.update_chat_history("LLM", reply, tag="llm")
        self._proactive_busy = False

    def clear_all(self):
        # Stop any running replay before clearing so no scheduled animation step redraws afterwards.
        self.replay_running = False
        if self._anim_job is not None:
            self.root.after_cancel(self._anim_job)
            self._anim_job = None
        self.replay_controller = None
        self.replay_mode = None
        self.pause_btn.config(state="disabled", text="Pause")
        self.stop_btn.config(state="disabled")
        self.start_btn.config(state="normal")
        self.set_readonly_text(self.top_text, "")
        self.middle_listbox.delete(0, tk.END)
        self.set_readonly_text(self.bottom_text, "")
        self.chat_input.delete(0, tk.END)
        self.set_readonly_text(self.chat_history, "")
        self.selected_context = None
        self.alert_contexts = {}
        for fig, canvas in (
            (self.iforest_fig, self.iforest_canvas),
            (self.lstmae_fig, self.lstmae_canvas),
        ):
            fig.clear()
            canvas.draw_idle()

    def set_readonly_text(self, text_widget, content):
        text_widget.config(state="normal")
        text_widget.delete("1.0", tk.END)
        text_widget.insert("1.0", content)
        text_widget.config(state="disabled")

    def populate_list(self):
        self.middle_listbox.delete(0, tk.END)
        for alert in self.alerts_data:
            self.middle_listbox.insert(alert["alert_id"], "Alert " + str(alert["alert_id"]) + ": " + str(alert["llm_context"]["duration_s"]))
        self.set_readonly_text(self.top_text, str(len(self.alerts_data)) + " Alerts discovered!")

    # --- Graph click-to-select ---
    def on_graph_click(self, event, model_var):
        # Tk-side handler for a matplotlib click on a pane. It only converts the click x-position to
        # a timestamp and routes to the pure timeline.classify_click; all event logic is Tk-free and
        # unit-tested. Needs the aligned frame loaded (Run Detector or Start) and a model threshold.
        if event.inaxes is None or event.xdata is None:
            return
        if self.timeline_frame is None or self.thresholds is None:
            self.set_readonly_text(self.top_text, "Load the timelines first (Run Detector or Start).")
            return
        model = model_var.get()
        threshold = self.thresholds.get(model)
        if threshold is None:
            return
        try:
            # matplotlib datetime axes use matplotlib float ordinals; convert back to a timestamp.
            import matplotlib.dates as mdates
            click_ts = pd.Timestamp(mdates.num2date(event.xdata)).tz_localize(None)
        except Exception:  # noqa: BLE001 - a bad/empty axis click must not crash the UI
            return
        result = timeline.classify_click(
            self.timeline_frame, model, float(threshold), click_ts)
        self._route_graph_click(result, model)

    def _route_graph_click(self, result, model):
        # Act on a classified graph click: select a matching replay alert (highlight + detail +
        # proactive chat), or report an honest missed/absent-event status. Never fabricates an alert.
        kind = result.get("kind")
        if kind == "alert":
            crossing = result["crossing"]
            idx = self._listbox_index_for_timestamp(crossing["timestamp"], model)
            if idx is not None:
                self._select_alert_index(idx)
                note = " (correct detection)" if result.get("in_attack") else ""
                self.set_readonly_text(
                    self.top_text,
                    f"Selected Alert {idx}: {model} @ {crossing['timestamp']}{note}")
            else:
                # The crossing exists in the data but is not in the current alert list (e.g. no
                # replay run yet): show its context honestly without inventing a list entry.
                context = timeline.build_alert_context(
                    self.timeline_frame, crossing, model, self.top_sensors)
                self.selected_context = context
                self.set_readonly_text(self.bottom_text, json.dumps(context, indent=1))
                self.set_readonly_text(
                    self.top_text,
                    f"{model} alert @ {crossing['timestamp']} "
                    f"(run Start to list it; showing its context)")
                self._trigger_proactive_chat(context)
        elif kind == "missed_attack":
            self.set_readonly_text(
                self.top_text,
                f"Actual attack at {result['timestamp']} — NOT detected by {model} (missed)")
        else:
            self.set_readonly_text(self.top_text, "No alert/attack near here.")

    def _listbox_index_for_timestamp(self, timestamp, model):
        # Find the replay-alert listbox index whose stored context matches this model + timestamp.
        target = str(timestamp)
        for idx, context in self.alert_contexts.items():
            if context.get("model") == model and context.get("peak_timestamp") == target:
                return idx
        return None

    def _select_alert_index(self, idx):
        # Programmatically select a listbox row and run the same flow as a user click on it.
        self.middle_listbox.selection_clear(0, tk.END)
        self.middle_listbox.selection_set(idx)
        self.middle_listbox.see(idx)
        self.on_item_select(None)

    def on_item_select(self, event):
        select = self.middle_listbox.curselection()
        if not select:
            return
        idx = select[0]
        # Replay alerts store their context in alert_contexts; Run Detector alerts in alerts_data.
        if idx in self.alert_contexts:
            context = self.alert_contexts[idx]
        elif idx < len(self.alerts_data):
            context = self.alerts_data[idx]["llm_context"]
        else:
            return
        self.selected_context = context  # ground the chat in this alert
        self.set_readonly_text(self.bottom_text, json.dumps(context, indent=1))
        # Selecting an alert also proactively asks the LLM about it (debounced by the busy flag).
        self._trigger_proactive_chat(context)

    # --- Chatbot ---
    def send_chat_input(self, event=None):
        msg = self.chat_input.get().strip()
        if (not msg):
            return
        self.chat_input.delete(0, tk.END)
        self.update_chat_history("You", msg, tag="user")

        self.chat_btn.config(state="disabled")
        self.chat_input.config(state="disabled")
        threading.Thread(target=self.get_llm_reply, args=(msg,), daemon=True).start()
    
    def on_chat_size_change(self, event=None):
        # Apply the chosen chat text size live to the history (and input) fonts, including the bold
        # tag variants so bolded segments resize too.
        pt = CHAT_SIZES.get(self.chat_size_var.get(), CHAT_SIZES[DEFAULT_CHAT_SIZE])
        self.chat_history.config(font=("Sans", pt))
        self.chat_history.tag_configure("user_bold", font=("Sans", pt, "bold"))
        self.chat_history.tag_configure("llm_bold", font=("Sans", pt, "bold"))
        self.chat_input.config(font=("Sans", pt))

    def update_chat_history(self, sender, msg, tag):
        self.chat_history.config(state="normal")
        # The sender prefix ("You: " / "LLM: ") always uses the plain per-speaker tag. The message
        # body is parsed into bold/plain runs so the triage line and markdown **bold** render as real
        # bold text (markers stripped) rather than showing literal asterisks.
        self.chat_history.insert(tk.END, f"{sender}: ", tag)
        bold_tag = f"{tag}_bold"
        has_bold = bold_tag in self.chat_history.tag_names()
        for segment, is_bold in parse_llm_bold_segments(msg):
            if not segment:
                continue
            self.chat_history.insert(tk.END, segment, (bold_tag if (is_bold and has_bold) else tag))
        self.chat_history.insert(tk.END, "\n", tag)
        self.chat_history.see(tk.END)
        self.chat_history.config(state="disabled")

    def get_llm_reply(self, prompt):
        # Runs in a daemon thread: block on the backend call, then hand the reply back to the Tk
        # main loop via root.after. The selected alert's llm_context grounds the reply when present.
        try:
            reply = request_chat_reply(prompt, context=self.selected_context, backend_url=BACKEND_URL)
        except urllib.error.URLError as exc:
            reply = (f"Could not reach the chat backend at {BACKEND_URL}. "
                     f"Start it with: cd lstmae && uvicorn demo.server:app --port 8000  ({exc})")
        except Exception as exc:  # noqa: BLE001 - surface any backend failure in the chat pane
            reply = f"Chat request failed: {exc}"
        self.root.after(0, self.handle_llm_reply, reply)

    def handle_llm_reply(self, reply):
        self.update_chat_history("LLM", reply, tag="llm")
        self.chat_btn.config(state="normal")
        self.chat_input.config(state="normal")
        self.chat_input.focus()

    # --- Get data ---
    def sample_get_alert(self):
        # Load one deterministically-chosen experiment's alerts (no last-glob-match bug), from the
        # correct lstmae/artifacts/<experiment>/ui/alerts.json path regardless of the working dir.
        self.alerts_data = load_alerts(EXPERIMENT, REPO_ROOT)

def main():
    root = tk.Tk()
    UserGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
