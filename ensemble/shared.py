"""The one place where ensemble borrows from the autoencoder project (../lstmae).

The ensemble reuses the autoencoder's windowing, scoring, threshold, episode and metric code so
every member detector and the combined ensemble are scored by *exactly* the same rules. Nothing is
copied: it is loaded from lstmae/models/lstm_autoencoder.py by file path (both projects have a
`models/` package, so a normal import would collide).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ENSEMBLE = Path(__file__).resolve().parent
LSTMAE = ENSEMBLE.parent / "lstmae"
ROOT = ENSEMBLE.parent

# lstmae/preprocess.py is imported by the autoencoder module; append (never prepend) so that
# ensemble/models/ keeps priority over lstmae/models/.
if str(LSTMAE) not in sys.path:
    sys.path.append(str(LSTMAE))


def _load(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


lae = _load("lstmae_lstm_autoencoder", LSTMAE / "models" / "lstm_autoencoder.py")
