"""Prototype-based scoring of emotional states (interpretation layer, NOT a trained classifier)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import EmotionConfig
from app.emotion.taxonomy import DIM_NAMES, DIMENSIONS, Taxonomy


@dataclass
class PrototypeResult:
    emotions: list[str]
    dims: tuple[str, ...]
    distances: np.ndarray        # (n, E) RMS weighted normalised distance
    scores: np.ndarray           # (n, E) absolute kernel similarity in [0, 1]
    probabilities: np.ndarray    # (n, E) softmax over emotions (relative)
    contributions: np.ndarray    # (n, E, D) share of each dimension in the emotion's match


def normalise_states(states: np.ndarray) -> np.ndarray:
    """Map raw descriptor values (n, D) to [0, 1] using DIMENSIONS ranges."""
    lo = np.array([DIMENSIONS[d][0] for d in DIM_NAMES])
    hi = np.array([DIMENSIONS[d][1] for d in DIM_NAMES])
    return np.clip((np.asarray(states, dtype=float) - lo) / (hi - lo), 0.0, 1.0)


class PrototypeScorer:
    """Scores descriptor vectors against every emotion prototype in a taxonomy."""

    def __init__(self, taxonomy: Taxonomy, cfg: EmotionConfig) -> None:
        self.taxonomy, self.cfg = taxonomy, cfg
        self.emotions = taxonomy.names
        idx = {d: i for i, d in enumerate(DIM_NAMES)}
        E, D = len(self.emotions), len(DIM_NAMES)
        self.P, self.W = np.zeros((E, D)), np.zeros((E, D))
        for e, name in enumerate(self.emotions):
            spec = taxonomy[name]
            for dim, val in spec.prototype.items():
                lo, hi = DIMENSIONS[dim]
                self.P[e, idx[dim]] = (val - lo) / (hi - lo)
                self.W[e, idx[dim]] = spec.weights.get(dim, 1.0)

    def score(self, states: np.ndarray) -> PrototypeResult:
        X = normalise_states(np.atleast_2d(states))                       # (n, D)
        diff2 = (X[:, None, :] - self.P[None]) ** 2                      # (n, E, D)
        wsum = self.W.sum(axis=1)                                        # (E,)
        d2 = (self.W[None] * diff2).sum(axis=2) / wsum[None]             # (n, E)
        sigma2 = 2 * self.cfg.prototype_sigma ** 2
        scores = np.exp(-d2 / sigma2)
        logits = -d2 / self.cfg.softmax_temperature
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        match = self.W[None] * np.exp(-diff2 / sigma2)                   # (n, E, D)
        contrib = match / np.clip(match.sum(axis=2, keepdims=True), 1e-12, None)
        return PrototypeResult(self.emotions, DIM_NAMES, np.sqrt(d2), scores, probs, contrib)
