"""Lightweight experiment tracking: one JSON per experiment + an appended CSV index."""
from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "librosa", "soundfile"):
        try:
            from importlib.metadata import version
            out[pkg] = version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = "not installed"
    return out


def log_experiment(cfg: Settings, name: str, model: str, params: dict, dataset: str, metrics: dict,
                   split: dict, notes: str = "") -> Path:
    """Persist a REAL experiment result. Never call with invented metrics."""
    ts = datetime.now(timezone.utc)
    rec = {"name": name, "model": model, "parameters": params, "dataset": dataset,
           "feature_version": cfg.features.version, "sample_rate": cfg.audio.sample_rate,
           "step_s": cfg.features.step_s, "context_s": cfg.features.context_s,
           "sequence_length": cfg.sequence.length, "split": split, "seed": cfg.training.seed,
           "metrics": metrics, "timestamp": ts.isoformat(timespec="seconds"), "notes": notes,
           "environment": package_versions()}
    d = Path(cfg.experiment_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{ts:%Y%m%dT%H%M%S}_{name}_{model}.json"
    path.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    idx = d / "experiments.csv"
    new = not idx.exists()
    with open(idx, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "name", "model", "dataset", "MAE", "RMSE", "R2", "seed", "file"])
        w.writerow([rec["timestamp"], name, model, dataset, metrics.get("mae"), metrics.get("rmse"),
                    metrics.get("r2"), cfg.training.seed, path.name])
    return path
