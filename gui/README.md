# Anomaly Detection desktop GUI

`user-gui.py` is a Tkinter/ttk desktop app ("Anormalies Detection Tool") and the delivered front
end for the project. It shows the detector's alerts in a list with per-alert detail, two matplotlib
graph panes, and a **Chatbot** pane that talks to an LLM analyst about the selected alert.

The GUI reads alerts from the **static export** produced by `lstmae/export_ui_outputs.py`
(`lstmae/artifacts/<experiment>/ui/alerts.json`), so it runs without the live detector. The chat
pane, however, calls the FastAPI backend's `POST /api/chat`, so **the backend must be running for
chat to work**.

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
   Press **Run Detector** to load the alerts, click an alert to see its detail (and to ground the
   chat in that alert), then ask questions in the Chatbot pane.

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
export, and the chat backend call is stubbed.
