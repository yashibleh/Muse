"""Model wrapper, metadata and versioned persistence (never silently overwrites)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


@dataclass
class ModelMetadata:
    name: str                       # e.g. "hist_gradient_boosting"
    kind: str                       # "pointwise" | "temporal" | "embedding"
    target: str                     # "arousal" | "valence" | "audio_embedding"
    version: str
    dataset: str
    feature_version: str
    training_date: str
    metrics: dict[str, Any]
    parameters: dict[str, Any]
    n_train_songs: int
    n_test_songs: int
    feature_names: list[str] = field(default_factory=list)
    seed: int | None = None
    split_method: str = "GroupShuffleSplit(song_id)"
    provenance: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class TrainedModel:
    """Sklearn estimator + metadata + the exact feature columns it expects."""

    def __init__(self, estimator: BaseEstimator, meta: ModelMetadata, path: Path | None = None) -> None:
        self.estimator, self.meta, self.path = estimator, meta, path

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = X[self.meta.feature_names].to_numpy(dtype=float)
        return np.asarray(self.estimator.predict(X), dtype=float)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def next_version(parent: Path, requested: str | None = None) -> str:
    """'v0.1' for an empty parent, else bump the minor. Explicit versions must not already exist."""
    parent.mkdir(parents=True, exist_ok=True)
    existing = sorted((d.name for d in parent.iterdir() if d.is_dir() and d.name.startswith("v")), key=_vtuple)
    if requested:
        if requested in existing:
            raise FileExistsError(f"{parent / requested} already exists; models are never overwritten.")
        return requested
    if not existing:
        return "v0.1"
    major, minor = _vtuple(existing[-1])[:2]
    return f"v{major}.{minor + 1}"


def save_model(estimator: BaseEstimator, meta: ModelMetadata, directory: Path) -> Path:
    directory = Path(directory)
    if (directory / "model.joblib").exists():
        raise FileExistsError(f"{directory} already contains a model; refusing to overwrite.")
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, directory / "model.joblib")
    (directory / "metadata.json").write_text(json.dumps(meta.to_dict(), indent=2, default=str), encoding="utf-8")
    return directory


def load_model(directory: Path) -> TrainedModel:
    directory = Path(directory)
    meta = ModelMetadata(**json.loads((directory / "metadata.json").read_text(encoding="utf-8")))
    return TrainedModel(joblib.load(directory / "model.joblib"), meta, directory)
