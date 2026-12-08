"""Future human-annotation dataset: schema + agreement statistics. Contains NO data and NO fake labels."""
from __future__ import annotations

from collections import Counter

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import cohen_kappa_score


class EmotionAnnotation(BaseModel):
    song_id: int
    timestamp: float = Field(ge=0)
    emotion: str
    intensity: float | None = Field(default=None, ge=0, le=1)
    annotator_id: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    explanation: str | None = None       # optional free text; multi-label = several rows per (song, timestamp)


def label_distribution(annotations: list[EmotionAnnotation]) -> dict[str, float]:
    c = Counter(a.emotion for a in annotations)
    total = sum(c.values())
    return {k: v / total for k, v in c.items()} if total else {}


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Two annotators, single label per item, aligned lists."""
    return float(cohen_kappa_score(labels_a, labels_b))


def krippendorff_alpha_nominal(units: list[list[str]]) -> float:
    """Nominal Krippendorff's alpha. `units[i]` = labels given to item i by its annotators (missing omitted)."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    cats = sorted({c for u in units for c in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[idx[a], idx[b]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    d_o = (o.sum() - np.trace(o)) / n
    d_e = (n ** 2 - (n_c ** 2).sum()) / (n * (n - 1)) if n > 1 else 0.0
    return float(1.0 - d_o / d_e) if d_e > 0 else float("nan")
