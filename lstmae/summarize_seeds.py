"""Mean and spread over seeds for the ablation rows.

    python summarize_seeds.py            # reads artifacts/<experiment>[_seed<N>]/evaluation.json
Writes artifacts/ablation_seeds.md. Seeds are the ones found on disk (42 plus any `_seed<N>` folders).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parent / "artifacts"
ROWS = [("Full v3 (all steps)", "lstm_ae_unsupervised_v3"), ("- STEP 0 clipping", "lstm_ae_unsupervised_v3_no_clip"),
        ("- STEP 2 binary heads", "lstm_ae_unsupervised_v3_no_binary"),
        ("- STEP 5 regularisation", "lstm_ae_unsupervised_v3_no_reg")]
METRICS = ["roc_auc", "pr_auc", "precision", "recall", "false_positive_rate"]


def main() -> pd.DataFrame:
    out = []
    for label, name in ROWS:
        runs = []
        for d in sorted(ART.glob(f"{name}*")):
            if d.name != name and not d.name.startswith(f"{name}_seed"):
                continue
            f = d / "evaluation.json"
            if f.exists():
                e = json.loads(f.read_text())
                runs.append({**{k: e["window_metrics"][k] for k in METRICS}, "detected": e["episodes"]["detected"]})
        if not runs:
            continue
        df = pd.DataFrame(runs)
        row = {"variant": label, "seeds": len(df)}
        for k in METRICS + ["detected"]:
            row[k] = f"{df[k].mean():.3f} +/- {df[k].std(ddof=0):.3f}" if k != "detected" else \
                f"{df[k].mean():.1f} +/- {df[k].std(ddof=0):.1f} (of 14)"
        out.append(row)
    table = pd.DataFrame(out)
    (ART / "ablation_seeds.md").write_text(
        "# Ablation over seeds (mean +/- std over the seeds present)\n\n" + table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    main()
