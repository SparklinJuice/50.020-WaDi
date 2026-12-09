from pathlib import Path
import json
import os
import sys
import threading
import urllib.error
import urllib.request
import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# This file name is hyphenated and loaded by path in tests, so the sibling `timeline` module is not
# importable by default; put gui/ on sys.path so `import timeline` works whether the app is run as a
# script or loaded via importlib.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline  # noqa: E402  (pure, Tk-free timeline builders shared with the tests)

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


def request_chat_reply(prompt, context=None, backend_url=BACKEND_URL):
    """POST the prompt (and optional selected-alert context) to the backend /api/chat endpoint.

    Returns the assistant text. Raises on transport/HTTP errors so the caller can show the failure.
    """
    payload = {"message": prompt}
    if context is not None:
        payload["context"] = context
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{backend_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["reply"]

class UserGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Anormalies Detection Tool")
        self.root.geometry("1010x690")

        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.alerts_data = []
        self.selected_context = None  # the currently selected alert's llm_context (for chat grounding)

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

        self.bottom_text = tk.Text(main_panel, height=6, state="disabled", bg="#bfbfbf")
        self.bottom_text.grid(row=2, column=0, sticky="nsew")

    def right_panel(self):
        right_panel = ttk.Frame(self.root, padding=10)
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=0)
        right_panel.rowconfigure(1, weight=0)
        right_panel.rowconfigure(2, weight=1)

        btn_frame = ttk.Frame(right_panel)
        btn_frame.grid(row=0, column=0, sticky="nsew", pady=(0,5))
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)
        self.run_btn = ttk.Button(btn_frame, text="Run Detector", command=self.run_detector).grid(row=0, column=0)
        self.clear_btn = ttk.Button(btn_frame, text="Clear", command=self.clear_all).grid(row=0, column=1)

        # Graphs
        graph_frame = ttk.Frame(right_panel)
        graph_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        graph_frame.columnconfigure(0, weight=1)
        graph_frame.columnconfigure(1, weight=1)
        graph_frame.rowconfigure(1, weight=0)
        graph_frame.rowconfigure(3, weight=0)

        first_label = ttk.Label(graph_frame, text="Isolation Forest", font=("Sans", 12, "bold"))
        first_label.grid(row=0, column=0, columnspan=2, pady=(0,5))
        self.iforest_fig = Figure(figsize=(5, 1.4), dpi=100)
        self.iforest_canvas = FigureCanvasTkAgg(self.iforest_fig, master=graph_frame)
        self.iforest_canvas.get_tk_widget().grid(row=1, column=0, columnspan=2, pady=(0,10))

        second_label = ttk.Label(graph_frame, text="LSTM-Autoencoder", font=("Sans", 12, "bold"))
        second_label.grid(row=2, column=0, columnspan=2, pady=(0,5))
        self.lstmae_fig = Figure(figsize=(5, 1.4), dpi=100)
        self.lstmae_canvas = FigureCanvasTkAgg(self.lstmae_fig, master=graph_frame)
        self.lstmae_canvas.get_tk_widget().grid(row=3, column=0, columnspan=2, pady=(0,10))

        # Chatbot
        chat_frame = ttk.Frame(right_panel)
        chat_frame.grid(row=2, column=0, sticky="nsew")
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=0)
        chat_frame.rowconfigure(1, weight=1)
        chat_frame.rowconfigure(2, weight=0)

        chat_label = ttk.Label(chat_frame, text="Chatbot", font=("Sans", 12, "bold"))
        chat_label.grid(row=0, column=0, pady=(0,5), columnspan=2)

        self.chat_history = tk.Text(chat_frame, height=20, state="disabled", bg="#bfbfbf", font=("Sans", 9))
        self.chat_history.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.chat_history.tag_configure("user", foreground="#298032")
        self.chat_history.tag_configure("llm", foreground="#6f59e8")

        self.chat_input = ttk.Entry(chat_frame)
        self.chat_input.grid(row=2, column=0, sticky="ew", padx=(0,5))
        self.chat_input.bind("<Return>", self.send_chat_input)

        self.chat_btn = ttk.Button(chat_frame, text="Send", command=self.send_chat_input)
        self.chat_btn.grid(row=2, column=1)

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
        # Main-thread draw: populate both figures from the shared time-indexed frame and give both
        # panes the SAME x-axis range so the two curves line up for comparison (and future replay).
        attack_mask = timeline.attack_mask_from_labels(frame)
        x_min, x_max = timeline.shared_time_range(frame)
        for fig, canvas, label in (
            (self.iforest_fig, self.iforest_canvas, "Isolation Forest"),
            (self.lstmae_fig, self.lstmae_canvas, "LSTM-Autoencoder"),
        ):
            fig.clear()
            timeline.build_timeline_figure(
                label, frame, float(thresholds[label]), attack_mask, figure=fig)
            fig.axes[0].set_xlim(x_min, x_max)
            canvas.draw()

    def _report_timeline_missing(self):
        self.set_readonly_text(
            self.top_text,
            "Aligned timeline artifact not found. Regenerate it with: "
            "python gui/build_aligned_timeline.py")

    def clear_all(self):
        self.set_readonly_text(self.top_text, "")
        self.middle_listbox.delete(0, tk.END)
        self.set_readonly_text(self.bottom_text, "")
        self.chat_input.delete(0, tk.END)
        self.set_readonly_text(self.chat_history, "")
        self.selected_context = None
        for fig, canvas in (
            (self.iforest_fig, self.iforest_canvas),
            (self.lstmae_fig, self.lstmae_canvas),
        ):
            fig.clear()
            canvas.draw()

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

    def on_item_select(self, event):
        select = self.middle_listbox.curselection()
        if (select):
            context = self.alerts_data[select[0]]["llm_context"]
            self.selected_context = context  # ground the chat in this alert
            self.set_readonly_text(self.bottom_text, json.dumps(context, indent=1))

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
    
    def update_chat_history(self, sender, msg, tag):
        self.chat_history.config(state="normal")
        self.chat_history.insert(tk.END, f"{sender}: {msg}\n", tag)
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
