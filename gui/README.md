# Anomaly Detection desktop GUI

`user-gui.py` is a Tkinter/ttk desktop app ("Anormalies Detection Tool") and the delivered front
end for the project. It shows the detector's alerts in a list with per-alert detail, two matplotlib
graph panes, and a **Chatbot** pane that talks to an LLM analyst about the selected alert.

The bottom-left **detail/context pane** (the grey box that shows the selected alert's JSON context)
renders its text in **black** on the grey background so it is legible; the rest of the dark theme is
unchanged.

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
  **LSTM-Autoencoder**, **Forecaster** (lstmfc), **Ridge** (sensorreg), and **Ensemble** (the
  OR-vote ensemble, see [Graph panes](#graph-panes--full-test-set-score-timelines)).
- **Chart size** (dropdown: `Small` / `Medium` / `Large` / `X-Large`, default `Large`) — changes
  **both** graph panes' internal figure scale/resolution live. The figure **inches are decoupled
  from the Tk layout**: each canvas fills its weighted grid cell (`sticky="nsew"`), so the on-screen
  graph size is governed by the window/grid, not by the figure inches. The inches are kept **modest**
  and are **not** forwarded to the Tk widget (`set_size_inches(..., forward=False)`), so a bigger
  chart size can never force the graph rows past their weight share and squeeze the **chat pane** off
  the window. Changing the dropdown does a clean `fig.clear()` + single rebuild + `draw_idle()` on
  the **same** canvas (never a new canvas, never a stacked axes), preserving the shared x-axis, the
  amber/red markers and any in-progress replay playhead — so resizing never doubles or glitches the
  plots. The graph rows **expand** with the window (the right column is weighted so the graphs get
  the majority of the vertical space over the chat), so the panes are large out of the box and grow
  when you enlarge the window. The app opens at **1400×980** and is resizable.
- **Expand / pop-out a single pane** — each pane has an **Expand** button (and a **double-click** on
  the pane itself) that opens that model's timeline in a large, resizable separate window
  (1200×700), reusing the same amber-bands / red-dotted-attacks / threshold rendering on the shared
  x-axis. This guarantees a full-size view of any graph regardless of the main layout.
- **Chat size** (dropdown: `Small` / `Medium` / `Large` / `X-Large`, default `Large`) — changes the
  Chatbot **pane HEIGHT** live, i.e. how many lines of an LLM reply show without clipping. The
  options map to chat-history heights of **8 / 12 / 18 / 24 rows**, and the default (`Large` = 18
  rows) opens the chat as a **tall panel** so long replies are readable out of the box instead of
  clipped in a ~5-line strip. This is **distinct from** the **Chat Text size** dropdown below, which
  changes only the font.
- **Chat Text size** (dropdown: `Small` / `Medium` / `Large`, default `Medium`) — changes the
  Chatbot history and input **font** size live (not the pane height).

**Bigger chat by default + give-and-take with the charts.** The right column opens with the chat as
a **proper panel, not a bottom strip**: the default split is roughly **1:1** between the graph area
and the chat area (graph row weight `4`, chat row weight `4`), and the chat history opens at **18
rows**. The **Chat size** and **Chart size** dropdowns then **trade vertical space** rather than
both demanding the maximum and squeezing each other off a single ~1010-wide window: enlarging the
**chat** gently reduces the graph area's share, and enlarging the **charts** gently reduces the
chat's share (see `right_split_weights`). **Both sides keep a floor so neither collapses:** the chat
history stays at **≥ 8 visible rows** (a hard `height` floor plus a row `minsize`), and the graph
row keeps a weight floor (`GRAPH_MIN_WEIGHT`) and a `minsize` so both panes stay visibly present at
every combination. No scrollbar is needed — everything stays on one window via these
weights/minsizes. Changing the **Chat size** only adjusts row weights/heights and, if a timeline is
loaded, triggers the same deterministic `fig.clear()` + single rebuild + `draw_idle()` redraw used
by the chart-size change, so the graphs never double and the click-to-select binding stays intact.

## Graph panes — full-test-set score timelines

Both panes draw a **full-test-set anomaly-score timeline** for the model chosen in their dropdown,
on a **shared, timestamp-aligned time axis**. The five selectable models are:

- **Isolation Forest** — the unsupervised IsolationForest baseline (`iforest_unsupervised`).
- **LSTM-Autoencoder** — the LSTM autoencoder v3 (`lstm_ae_unsupervised_v3`).
- **Forecaster** — the LSTM forecaster v3 (`lstm_fc_unsupervised_v3`).
- **Ridge** — the per-sensor Ridge regressor (`sensorreg_unsupervised_v1`).
- **Ensemble** — the **OR-vote** 3-member ensemble (`ensemble_or_vote`), chosen because it detects
  the most attack episodes (11/14) after the 95th-percentile LSTM-AE re-eval. A k-of-n vote has no
  single continuous score, so this pane plots the **member vote count (0..3)** per window with its
  threshold line at **k=1** (a window alerts when at least one member flags it). The score "curve"
  therefore steps between 0 and 3 rather than being continuous; this is the honest rendering of a
  discrete vote.

Each pane shows that model's score over the full test timeline and its own **frozen threshold** as a
dashed horizontal line (from the model's `threshold.json`). The two marker overlays make model
detections prominent and ground truth a subtle reference:

- **Amber bands = model alerts (this pane's model).** Every contiguous run of windows where *this
  pane's* selected model scored at/above its own threshold is shaded **amber/orange**
  (`#f0a000`, modest alpha). These are the model's own detection regions, so they are **per-pane**
  (each pane shades its own model) and reveal along with the playhead during the replay sweep.
- **Red dotted lines = actual attacks (ground truth).** Each ground-truth attack region
  (`label == 1`) is marked by a **red dotted vertical line** at its onset. Ground truth is
  model-independent, so these lines are the **same on every pane** and are drawn across the full
  axis as a static reference (not revealed by the playhead). An amber band with no nearby red dotted
  line is a model alert outside any labelled attack; a red dotted line with no amber band around it
  is an attack the model missed.

A small legend on each pane lists only **score**, **threshold**, **model alert** (amber) and
**actual attack** (red dotted); the sweeping replay playhead line is still drawn but is deliberately
left out of the legend. All panes use
the **same x-axis range** so the curves line up directly — the data is held as one shared
time-indexed frame (a DataFrame with a timestamp index, one score column per model, and the label
column), which the replay reveals incrementally behind a sweeping playhead. **Clear** empties both
panes and stops any running replay.

### Click-to-select on the graphs

Click anywhere on either pane to jump to the nearest event on that pane's model (snapping within a
short time tolerance of the click):

- Click on/near an **amber model alert** → that alert is **selected** (highlighted in the alert
  list, its context shown in the detail pane with real top sensors where available, and the proactive
  LLM explanation fired — the same flow as clicking the list row), so you get the alert number plus
  LLM help straight from the graph.
- Click on/near a **red dotted actual-attack line the model missed** → an honest status such as
  `Actual attack at <timestamp> — NOT detected by <model> (missed)`. If the model *did* alert inside
  that attack region, the detecting alert is selected instead and noted as a correct detection. The
  GUI never fabricates an alert that does not exist in the data.
- Click in a quiet region far from any event → a brief `No alert/attack near here.` status.

The click handler only converts the click x-position to a timestamp and calls a pure, Tk-free
classifier (`timeline.classify_click`), so the event logic is unit-tested headless; the LLM call
still runs on the daemon-thread + `root.after` path and never blocks the Tk loop.

## Replay modes (Start / Pause / Stop)

Press **Start** to replay the test timeline over (sped-up) time. **Start always uses the fast
animated Mode B sweep by default**, whether the backend detector is up or down — so the sweep
animates identically either way.

- **Mode B — ANIMATED (default, always works offline).** The GUI animates over the committed
  `gui/data/aligned_timeline.csv`: a playhead sweeps left→right across both panes over time, the
  curve is revealed up to the playhead (`reveal_upto`), and when a selected model's score crosses
  its threshold an alert pops into the list; the peak alert gets a proactive LLM explanation. No
  backend is needed for the animation (chat still needs the backend). The sweep uses a `root.after`
  timer, never a blocking sleep, so the UI stays responsive.
- **Mode A — LIVE (opt-in only).** The live WebSocket replay is **off by default** because it did
  not progressively redraw the panes and depended on the optional `websocket-client` package. To
  enable it, set `GUI_ENABLE_LIVE_REPLAY=1` **and** run the backend with its detector available
  (`GET /api/meta` → `detector_available: true`); only then does Start drive the backend replay
  (`POST /api/replay/start`) over the `/ws` stream. Without the opt-in, an available backend never
  changes Start's behaviour.

## Proactive triage

When an alert fires — a Mode B threshold crossing, an opt-in Mode A `alert_open`, or when you select
an alert in the list — the GUI automatically asks the backend `/api/chat` about it and shows the
returned triage + explanation in the Chatbot **without you typing**. The reply begins with the
operator triage line (`<SEVERITY> — <action>`), which the Chatbot renders in **real bold**; any
markdown `**bold**` the model emits is also rendered bold with the markers stripped (no literal
asterisks), and long replies **wrap within the pane**. Manual chat still works alongside this.
Proactive calls are **debounced**: in a burst, Mode B explains only the highest-severity alert per
cooldown window, and only one explanation is in flight at a time, so the LLM is not spammed. If the
backend is offline, the Chatbot shows a clear note that the live explanation needs the backend
running.

**Real sensor attribution in replay alerts.** Each Mode B alert context is populated with the
window's **top-3 contributing sensors** from the committed `gui/data/top_sensors.json` companion, so
the detail pane and the proactive chat name the real deviating tags for the models that expose
per-sensor error (LSTM-AE, Forecaster, Ridge). The **Isolation Forest** and **Ensemble** detectors
have no per-sensor error, so their alerts carry an empty attribution honestly — and the LLM's
anti-hallucination guard then states that no per-sensor attribution is available rather than naming
a guessed tag.

### Aligned-timeline artifact (committed, no recompute needed)

The models have different committed outputs (the Isolation Forest has no per-window scores
committed; the LSTM-AE and Ridge per-window CSVs are git-ignored; the Forecaster's is committed), so
a compact, **committed** artifact feeds the panes:

- `gui/data/aligned_timeline.csv` — `timestamp, label, iforest_score, lstmae_score, lstmfc_score,
  sensorreg_score, ensemble_score`, one row per aligned test window (**17,261 windows**, inner-joined
  on timestamp — the same alignment the ensemble uses). The Forecaster predicts one step ahead, so
  its first window starts one 10-second step later; the inner join drops that single unmatched edge
  row. `ensemble_score` is the OR-vote member vote count (0..3) from
  `ensemble/artifacts/ensemble_or_vote/window_scores.csv`.
- `gui/data/thresholds.json` — each detector's frozen threshold, keyed by pane label (Isolation
  Forest, LSTM-Autoencoder, Forecaster, Ridge, Ensemble). The Ensemble entry is the vote threshold
  **1.0** (k=1); `_meta.ensemble_render` records that it is a `vote_count` series.
- `gui/data/top_sensors.json` — compact companion mapping `timestamp -> {model_key ->
  [{tag, err_share}]}` with the top-3 contributing sensors per window for LSTM-AE, Forecaster and
  Ridge (the models with per-sensor `err_<tag>` columns). Isolation Forest and the Ensemble carry no
  entry (honest empty). Used to populate real attribution in replay alert contexts.

All score series are **real**, produced by the models' own frozen pipelines on the real test split.
The GUI reads these files directly, so the demo works on a fresh checkout with no raw dataset, no
checkpoints and no network. If the artifact is absent, Start/Run Detector report how to regenerate
it.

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

**Ensemble column.** The chosen ensemble variant (OR-vote) now exports a per-window series via
`cd ensemble && python build_ensemble.py --experiment ensemble_or_vote`, which writes
`ensemble/artifacts/ensemble_or_vote/window_scores.csv`. `build_aligned_timeline.py` inner-joins it
as `ensemble_score`, so the Ensemble is a selectable 5th detector plotted with its vote threshold.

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
| `GUI_ENABLE_LIVE_REPLAY` | _unset_ | set to `1` to opt into the live WebSocket replay (Mode A); otherwise Start always uses the animated Mode B sweep |

## Tests
```bash
MPLBACKEND=Agg .venv/bin/python -m pytest gui/tests -q
```
These run offline with no display, no dataset, and no API key: alert loading reads the committed
export, every HTTP call (chat, meta, replay start) is stubbed, and the graph/replay logic is tested
as pure functions (no Tk loop) from the committed aligned-timeline artifact or small in-memory
fixtures. They assert each model's figure has a score line, a threshold line and shaded attack
spans; that all panes share one x-axis; that threshold-crossing detection, detector switching, the
replay stepper, the proactive-chat payload, the debounce, and the mode selection all behave (Start
defaults to animated regardless of detector availability; live is only reached behind the explicit
opt-in); that the committed artifact has a score column + threshold for every selectable model
including the Ensemble; that the top-sensor companion populates real attribution for LSTM-AE /
Forecaster / Ridge and stays empty for Isolation Forest; and that the Chatbot's bold-parsing tags
the triage line and markdown `**bold**` without showing literal asterisks while the chat text-size
dropdown reconfigures the fonts. They also assert the new **chat-pane-size** (height) control: its
options map to strictly increasing row heights with the default (`Large` = 18 rows) clearly bigger
than the old 8-row strip, the give-and-take weights trade space between chart and chat while both
keep a floor (neither collapses), and a chat-size change leaves exactly one axes per pane (no
doubling) with `classify_click` still resolving (click-to-select intact). They also assert the new marker semantics (amber bands mark the
model's own alert regions and reveal up to the playhead, while ground-truth attacks are red dotted
vertical lines), the pure click→nearest-event classifier (`classify_click`: a click near a model
alert returns that alert, a click near a missed attack returns a `missed_attack` classification, a
click in a quiet region returns none) and that the graph-click handler routes to the existing
selection + proactive-chat path, and that the detail pane's text colour is black.
