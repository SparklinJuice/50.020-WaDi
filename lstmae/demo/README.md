# Live-replay demo (backend/engine)

> The delivered **front end** is the Tkinter desktop app in [`gui/`](../../gui/README.md). This
> FastAPI app is the backend/engine: it serves the detector data and the `POST /api/chat` endpoint
> the desktop GUI uses. The browser dashboard below stays as a demo/video artifact.

Replays the recorded WaDi **test** split as if it were a live feed, scores it with the frozen
LSTM-AE (same pipeline as `evaluate_lstm_autoencoder.py`), stores windows/alerts in SQLite,
asks OpenRouter for a plain-English explanation of each alert, and streams everything to a browser.
Say clearly in the video that this is a *replay of recorded data*; the dashboard shows that badge.

## One-time setup (your Mac, inside the repo `.venv`)
```bash
source .venv/bin/activate
pip install -r lstmae/demo/requirements.txt      # plus torch/pandas/etc. you already have
```
Put your key in the repo-root `.env` (already git-ignored):
```
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=openai/gpt-4o-mini     # any OpenRouter model id; this is the default if blank
```
Without a key the demo still runs and uses a template explanation.

## Run
```bash
cd lstmae
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 uvicorn demo.server:app --port 8000
# open http://localhost:8000 and press "Start replay"
```
`DEMO_EXPERIMENT` can be any trained experiment (`..._v2`, `..._v3`, attack-informed); `DEMO_SPEED`,
`DEMO_DB`, `DEMO_DEVICE` (`cpu`/`mps`) are optional. `DEMO_SEED=N` points the detector at a
seed-suffixed artifact dir (`artifacts/<experiment>_seedN/`) without touching the base experiment
dir — used to serve a regenerated, SHA-consistent checkpoint while the committed headline v3
artifacts stay byte-identical:
```bash
cd lstmae
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 DEMO_SEED=1 uvicorn demo.server:app --port 8000
```

### Starting without a valid checkpoint (chat + UI only)
The streaming detector needs a frozen `checkpoint.pt` whose SHA matches `threshold.json`. If that
check fails (for example the gitignored checkpoint is being regenerated), the server **still
starts** so you can use `POST /api/chat`, `GET /api/meta` and the UI immediately. The
detector-dependent endpoints (`/api/replay/*`, `/api/state`, `/ws`) return **HTTP 503**
`detector unavailable: checkpoint/threshold mismatch — regenerate the checkpoint` until the
checkpoint is restored. This is automatic — no flag needed — and `verify_freeze` is left intact, so
the integrity check still runs once the real checkpoint is back. `GET /api/meta` reports
`"detector_available": false` with the reason while the detector is down. Run it exactly as above:
```bash
cd lstmae
DEMO_EXPERIMENT=lstm_ae_unsupervised_v3 uvicorn demo.server:app --port 8000
# chat works now; replay endpoints return 503 until checkpoint.pt is regenerated
```

## API (for your teammate's GUI)
| | |
|---|---|
| `GET /api/meta` | model, threshold, feature list, first attack time, whether OpenRouter is configured |
| `POST /api/replay/start` | `{"start_timestamp": "2017-10-10 11:15:00", "speed": 40, "eval_mode": false}` (or `lead_seconds` before first attack) |
| `POST /api/replay/pause` / `resume` / `speed` / `eval_mode` | controls |
| `GET /api/alerts`, `/api/alerts/{id}` | alerts with `context` (same shape as `llm_context` in `ui/alerts.json`) and `explanation` |
| `GET /api/windows?limit=500` | recent scored windows |
| `POST /api/chat` | interactive LLM chat for the desktop GUI (see below); does not touch the replay detector |
| `WS /ws` | pushes `reading`, `alert_open`, `alert_update`, `alert_close`, `explanation`, `finished` |

### `POST /api/chat` (used by the Tkinter desktop GUI)
Multi-turn chat grounded (optionally) in a selected alert. Request body (either `message` or
`messages`; `messages` wins when both are present):
```json
{
  "message": "why did stage 2 trip?",
  "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
  "context": { "...": "the selected alert's llm_context (optional, grounds the reply)" }
}
```
Response: `{"reply": "<assistant text>", "source": "<model id | template note>"}`. Like the explainer,
it uses OpenRouter when `OPENROUTER_API_KEY` is set and a template fallback otherwise, so it works
offline. Only the detector's `llm_context` is ever sent to the model; ground-truth labels are not.

### Triage line (decision aid)
Both the alert explainer and the grounded chat begin their reply with a single **triage line** of the
form `<SEVERITY> — <recommended action>`, where `SEVERITY` is one of `LOW` / `MEDIUM` / `HIGH` /
`CRITICAL` and the action names the actual top sensor/actuator from the alert context (e.g.
`HIGH — verify actuator 1_MV_001_STATUS (open→closed); confirm whether this change was commanded`).
The existing explanatory text follows on the next line, so the response **shape is unchanged** (still
a `reply` / assistant-text string); the triage line is just its first line.

Severity is derived from the detector's own signals, not an invented threshold scheme: the primary
guide is `peak_severity` (peak score as a multiple of the alert threshold) — roughly `<1.5x` LOW,
`>=1.5x` MEDIUM, `>=2.0x` HIGH, `>=3.0x` CRITICAL — nudged up one band when several sensors deviate
strongly, an actuator state change is present, or `possible_sensor_fault.flag` is set. The LLM is
instructed to follow this mapping; the **offline template fallback** computes the same banding
deterministically (`demo/triage.py`), so the feature degrades gracefully with no API key. Example
template triage lines: a high-severity context yields
`CRITICAL — verify actuator 1_MV_001_STATUS (open→closed); confirm whether this change was commanded
or scheduled maintenance`, while a low-severity one yields
`LOW — verify readings for 2_PIT_001_PV against the process state`.

Rules kept from `specs/ui-interface.md`: only the detector's context goes to the LLM; the ground-truth
label appears only when `eval_mode` is on, and is never sent to the LLM.

## Database
SQLite file `demo/demo.sqlite` (created automatically; tables `runs`, `windows`, `alerts`). No server needed.
Delete the file to reset.

## Good clips
Attack windows the detector catches depend on the experiment: check `artifacts/<experiment>/episodes.csv`
(`detected=True` rows) and start ~10 minutes before one, e.g. `"start_timestamp": "2017-10-10 11:20:00"`.
