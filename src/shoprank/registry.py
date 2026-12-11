"""Minimal model registry and promotion gate.

A registry is a directory with one sub-directory per version:
    models/registry/20261211-153000/model.txt
    models/registry/20261211-153000/metadata.json
The newest directory name (they sort by time) is the version that serving loads.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def check_gate(results_csv, candidate: str, baseline: str, metric: str = "ndcg@10",
               setting: str = "rerank", split: str = "dev", min_gain: float = 0.0) -> dict:
    """Compare the latest candidate row with the latest baseline row in results.csv.

    Returns the numbers and a 'passed' flag. Raises if either model has no row, so a
    pipeline cannot promote a model that was never evaluated.
    """
    df = pd.read_csv(results_csv)
    df = df[(df["setting"] == setting) & (df["split"] == split)]

    def latest(model: str) -> float:
        rows = df[df["model"] == model]
        if rows.empty:
            raise ValueError(f"no {setting}/{split} result for model '{model}' in {results_csv}")
        return float(rows.iloc[-1][metric])

    cand, base = latest(candidate), latest(baseline)
    return {"metric": metric, "candidate": cand, "baseline": base, "gain": cand - base,
            "passed": bool(cand - base >= min_gain)}


def register_model(model_path, registry_dir="models/registry", metrics: dict | None = None,
                   version: str | None = None) -> Path:
    """Copy a model file into a new version directory together with its metadata."""
    version = version or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = Path(registry_dir) / version
    target.mkdir(parents=True, exist_ok=False)
    model_path = Path(model_path)
    shutil.copy2(model_path, target / model_path.name)
    meta = {"version": version, "model_file": model_path.name,
            "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics": metrics or {}}
    (target / "metadata.json").write_text(json.dumps(meta, indent=2))
    return target


def latest_version(registry_dir="models/registry") -> dict | None:
    """Metadata of the newest registered version, or None if the registry is empty."""
    root = Path(registry_dir)
    if not root.is_dir():
        return None
    versions = sorted(p for p in root.iterdir() if (p / "metadata.json").is_file())
    if not versions:
        return None
    meta = json.loads((versions[-1] / "metadata.json").read_text())
    meta["path"] = str(versions[-1])
    return meta
