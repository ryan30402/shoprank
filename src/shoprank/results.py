"""Append experiment results to one CSV so every model variant ends up in the same table."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def log_result(model: str, setting: str, split: str, summary: dict, path: str | Path = "results/results.csv") -> pd.DataFrame:
    """setting: 'rerank' (official Task 1 candidates) or 'full' (retrieve from the whole catalogue)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "model": model, "setting": setting, "split": split}
    row.update({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})
    new = pd.DataFrame([row])
    out = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    out.to_csv(path, index=False)
    return out
