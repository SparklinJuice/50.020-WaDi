# Anomaly Detection desktop GUI

`user-gui.py` is a Tkinter/ttk desktop app ("Anormalies Detection Tool") and the delivered front
end for the project. It shows the detector's alerts in a list with per-alert detail, two matplotlib
graph panes, and a **Chatbot** pane that talks to an LLM analyst about the selected alert.

The GUI reads alerts from the **static export** produced by `lstmae/export_ui_outputs.py`
(`lstmae/artifacts/<experiment>/ui/alerts.json`), so it runs without the live detector. The chat
pane, however, calls the FastAPI backend's `POST /api/chat`, so **the backend must be running for
chat to work**.

## Graph panes — full-test-set score timelines

Press **Run Detector** and both panes draw a **full-test-set anomaly-score timeline**, one per
model, on a **shared, timestamp-aligned time axis**:

- **Isolation Forest** — the unsupervised IsolationForest baseline (`iforest_unsupervised`),
  one point per test window.
- **LSTM-Autoencoder** — the LSTM autoencoder v3 (`lstm_ae_unsupervised_v3`), one point per test
  window.

Each pane shows that model's score over the full test timeline, its own **frozen threshold** as a
dashed horizontal line (from the model's `threshold.json`), and the ground-truth **attack regions
shaded** in red (from the window labels), so detections above the threshold inside a shaded span are
obvious. Both panes use the **same x-axis range** so the two curves line up directly — the data is
held as one shared time-indexed frame (a DataFrame with a timestamp index, one score column per
model, and the label column), which is the shape a future "running replay" / time-scrubbing demo
would reveal incrementally. **Clear** empties both panes.

### Aligned-timeline artifact (committed, no recompute needed)

The two models have different committed outputs (the Isolation Forest has no per-window scores
committed; the LSTM-AE's per-window CSVs are git-ignored), so a compact, **committed** artifact
feeds the panes:

- `gui/data/aligned_timeline.csv` — `timestamp, label, iforest_score, lstmae_score`, one row per
  aligned test window (17,262 windows, inner-joined on timestamp — the same alignment the ensemble
  uses).
- `gui/data/thresholds.json` — each model's frozen threshold, keyed by pane label.

Both score series are **real**, produced by the models' own frozen pipelines on the real test split.
The GUI reads these files directly, so the demo works on a fresh checkout with no raw dataset, no
checkpoints and no network. If the artifact is absent, Run Detector reports how to regenerate it.

**Regenerate the artifact** (re-runs the Isolation Forest baseline — a cheap scikit-learn recompute,
no deep training — and reuses/ re-scores the LSTM-AE from its committed checkpoint; needs the raw
dataset + processed splits present):

```bash
.venv/bin/python gui/build_aligned_timeline.py
```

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

2. Start the FastAPI backend (needed for the chat pane):
   ```bash
   cd lstmae
   DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 uvicorn demo.server:app --port 8000
   ```

3. In another terminal, run the GUI:
   ```bash
   python gui/user-gui.py
   ```
   Press **Run Detector** to load the alerts and draw both models' full-test-set score timelines on
   a shared time axis (with thresholds and shaded attacks). Click an alert to see its detail (and to
   ground the chat in that alert), then ask questions in the Chatbot pane.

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
export, the chat backend call is stubbed, and the graph tests build the figures as a pure function
(no Tk loop) from the committed aligned-timeline artifact (or a small in-memory fixture). They assert
each model's figure has a score line, a threshold line and shaded attack spans, and that both panes
use the same x-axis range.
