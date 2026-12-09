# Anomaly Detection desktop GUI

`user-gui.py` is a Tkinter/ttk desktop app ("Anormalies Detection Tool") and the delivered front
end for the project. It shows the detector's alerts in a list with per-alert detail, two matplotlib
graph panes, and a **Chatbot** pane that talks to an LLM analyst about the selected alert.

The GUI reads alerts from the **static export** produced by `lstmae/export_ui_outputs.py`
(`lstmae/artifacts/<experiment>/ui/alerts.json`), so it runs without the live detector. The chat
pane, however, calls the FastAPI backend's `POST /api/chat`, so **the backend must be running for
chat to work**.

## Controls

The button row drives the detector view and the replay:

- **Run Detector** — load the static alert export and draw both panes' full-test-set score
  timelines (no animation).
- **Start** — run the replay over the test timeline so alerts appear as the data advances (see
  [Replay modes](#replay-modes-start--pause--stop)).
- **Pause / Resume** — hold and continue the running replay.
- **Stop** — end the replay and re-enable Start.
- **Speed** (dropdown: `1x` / `10x` / `40x` / `100x` / `400x` / `Max` / `Instant`, default `100x`)
  — playback speed. In live mode it is sent to the backend (and retargeted mid-run when changed).
  In animated mode the Tk tick delay is held at a fixed ~30 ms floor (so the UI loop never starves)
  and the speed maps to how many timeline windows advance per tick: `1x`→1, `10x`→10, `40x`→40,
  `100x`→100, `400x`→400 windows/tick, `Max`→2000 windows/tick, and `Instant` jumps straight to the
  final revealed state in a single draw. At ~30 ms/tick the full ~17.3k-window sweep finishes in
  roughly 5 s at the `100x` default, ~1.3 s at `400x`, ~0.3 s at `Max`. Every rising-edge threshold
  crossing for the displayed panes is still surfaced as an alert during the sweep, so faster speeds
  skip no alerts.
- **Detector dropdown per pane** — each graph pane has its own dropdown to pick which model it
  shows. The pane title binds to the selection, so it is never mislabeled. Default pairing:
  **Ridge** (top) + **LSTM-Autoencoder** (bottom). Selectable models: **Isolation Forest**,
  **LSTM-Autoencoder**, **Forecaster** (lstmfc), **Ridge** (sensorreg).

## Graph panes — full-test-set score timelines

Both panes draw a **full-test-set anomaly-score timeline** for the model chosen in their dropdown,
on a **shared, timestamp-aligned time axis**. The four selectable models are:

- **Isolation Forest** — the unsupervised IsolationForest baseline (`iforest_unsupervised`).
- **LSTM-Autoencoder** — the LSTM autoencoder v3 (`lstm_ae_unsupervised_v3`).
- **Forecaster** — the LSTM forecaster v3 (`lstm_fc_unsupervised_v3`).
- **Ridge** — the per-sensor Ridge regressor (`sensorreg_unsupervised_v1`).

Each pane shows that model's score over the full test timeline, its own **frozen threshold** as a
dashed horizontal line (from the model's `threshold.json`), and the ground-truth **attack regions
shaded** in red (from the window labels), so detections above the threshold inside a shaded span are
obvious. All panes use the **same x-axis range** so the curves line up directly — the data is held
as one shared time-indexed frame (a DataFrame with a timestamp index, one score column per model,
and the label column), which the replay reveals incrementally behind a sweeping playhead.
**Clear** empties both panes and stops any running replay.

## Replay modes (Start / Pause / Stop)

Press **Start** to replay the test timeline over (sped-up) time. The GUI auto-selects one of two
modes and tells you which in the status line:

- **Mode A — LIVE (preferred).** When the backend is reachable and reports its detector is
  available (`GET /api/meta` → `detector_available: true`), the GUI drives the backend replay
  (`POST /api/replay/start`) and consumes the WebSocket `/ws` event stream: alerts appear in the
  list as `alert_open` events arrive, and the backend's own LLM triage/explanation is shown in the
  Chatbot as `explanation` events arrive. Speed/Pause/Resume/Stop are sent to the backend. Live mode
  needs `websocket-client`; if it is missing the GUI falls back to Mode B.
- **Mode B — ANIMATED (always works offline).** When the backend is down or its detector is
  unavailable (503), the GUI animates over the committed `gui/data/aligned_timeline.csv`: a playhead
  sweeps left→right across both panes over time, and when a selected model's score crosses its
  threshold an alert pops into the list. No backend is needed for the animation (chat still needs
  the backend). The sweep uses a `root.after` timer, never a blocking sleep, so the UI stays
  responsive.

The fallback is automatic: if the live start fails or the stream drops, the status line says so and
the animated sweep takes over.

## Proactive triage

When an alert fires — a Mode A `alert_open`, a Mode B threshold crossing, or when you select an
alert in the list — the GUI automatically asks the backend `/api/chat` about it and shows the
returned triage + explanation in the Chatbot **without you typing**. The reply begins with the
operator triage line (`<SEVERITY> — <action>`). Manual chat still works alongside this. Proactive
calls are **debounced**: in a burst, Mode B explains only the highest-severity alert per cooldown
window, and only one explanation is in flight at a time, so the LLM is not spammed. If the backend
is offline, the Chatbot shows a clear note that the live explanation needs the backend running.

### Aligned-timeline artifact (committed, no recompute needed)

The models have different committed outputs (the Isolation Forest has no per-window scores
committed; the LSTM-AE and Ridge per-window CSVs are git-ignored; the Forecaster's is committed), so
a compact, **committed** artifact feeds the panes:

- `gui/data/aligned_timeline.csv` — `timestamp, label, iforest_score, lstmae_score, lstmfc_score,
  sensorreg_score`, one row per aligned test window (**17,261 windows**, inner-joined on timestamp —
  the same alignment the ensemble uses). The Forecaster predicts one step ahead, so its first window
  starts one 10-second step later; the inner join drops that single unmatched edge row.
- `gui/data/thresholds.json` — each model's frozen threshold, keyed by pane label (Isolation Forest,
  LSTM-Autoencoder, Forecaster, Ridge).

All four score series are **real**, produced by the models' own frozen pipelines on the real test
split. The GUI reads these files directly, so the demo works on a fresh checkout with no raw
dataset, no checkpoints and no network. If the artifact is absent, Start/Run Detector report how to
regenerate it.

**Regenerate the artifact** (needs the raw dataset + processed splits present):

```bash
.venv/bin/python gui/build_aligned_timeline.py
```

This re-runs the Isolation Forest baseline (a cheap scikit-learn recompute, no deep training) and
**re-scores from frozen checkpoints/models, never retraining**: LSTM-AE via
`evaluate_lstm_autoencoder.py`, Forecaster via `evaluate_lstm_forecaster.py`, and Ridge via
`evaluate_sensor_regressor.py` (each reused directly if its `test_scores.csv` is already present).
The forecaster disagrees on a handful of boundary-window labels because of its one-step shift; the
builder keeps the Isolation Forest label as the canonical ground truth and prints a note.

**Ensemble column (deferred / future):** the ensemble ships only alert-level `episodes.csv`, not
per-window scores, so it cannot be inner-joined per window and is not offered in the dropdown yet.
Adding it would require the ensemble to export a per-window score/vote timeline.

## Dependencies
- `tkinter` — Python standard library (no pip install).
- `matplotlib` — listed in `lstmae/demo/requirements.txt`.

```bash
source .venv/bin/activate
pip install -r lstmae/demo/requirements.txt
```

## Run
1. (Optional, for a live LLM instead of template replies) add your key to the repo-root `.env`
   (git-ignored):
   ```
   OPENROUTER_API_KEY=sk-or-...
   OPENROUTER_MODEL=openai/gpt-4o-mini     # any OpenRouter model id; default if blank
   ```
   Without a key the chat still works and returns a template reply.

2. Start the FastAPI backend (needed for the chat pane and for **Mode A live replay**). Use
   `DEMO_SEED=1` so the live detector uses the consistent demo checkpoint:
   ```bash
   cd lstmae
   DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1 uvicorn demo.server:app --port 8000
   ```
   The animated **Mode B** replay works even without the backend; chat and live replay need it.

3. In another terminal, run the GUI:
   ```bash
   python gui/user-gui.py
   ```
   Press **Start** to replay the test timeline and watch alerts appear (LIVE from the backend when
   available, otherwise the offline animated sweep), with the Chatbot auto-explaining alerts as they
   fire. Use **Pause/Resume**, **Stop**, the **Speed** dropdown and the per-pane **detector
   dropdowns** to control the view. Press **Run Detector** for the static (non-animated) view of the
   alert export and timelines. Click an alert to see its detail, ground the chat, and auto-explain
   it; you can also type in the Chatbot pane.

## Configuration (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `GUI_EXPERIMENT` | `lstm_ae_unsupervised_v3` | which experiment's `ui/alerts.json` to load |
| `GUI_BACKEND_URL` | `http://localhost:8000` | FastAPI backend base URL for `/api/chat` |

## Tests
```bash
MPLBACKEND=Agg .venv/bin/python -m pytest gui/tests -q
```
These run offline with no display, no dataset, and no API key: alert loading reads the committed
export, every HTTP call (chat, meta, replay start) is stubbed, and the graph/replay logic is tested
as pure functions (no Tk loop) from the committed aligned-timeline artifact or small in-memory
fixtures. They assert each model's figure has a score line, a threshold line and shaded attack
spans; that all four panes share one x-axis; that threshold-crossing detection, detector switching,
the replay stepper, the proactive-chat payload, the debounce, and the live/animated mode selection
all behave; and that the committed artifact has a score column + threshold for every selectable
model.
