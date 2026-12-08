"""Similarity primitives: acoustic (cosine), emotional (distribution + means) and trajectory (DTW).

Brute-force numpy; `SimilarityIndex` is a small protocol so FAISS/Annoy can replace it later.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.spatial.distance import jensenshannon

from app.config import SimilarityConfig


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na < 1e-12 or nb < 1e-12 else float(np.clip(a @ b / (na * nb), -1.0, 1.0))


def emotional_similarity(mean_a: np.ndarray, mean_b: np.ndarray,
                         dist_a: np.ndarray, dist_b: np.ndarray) -> float:
    """Mean (valence, arousal, intensity) closeness + Jensen-Shannon similarity of emotion distributions."""
    mean_close = 1.0 - min(1.0, float(np.linalg.norm(np.asarray(mean_a) - np.asarray(mean_b))) / np.sqrt(3.0))
    js = 1.0 - float(jensenshannon(dist_a, dist_b, base=2)) if len(dist_a) == len(dist_b) else 0.0
    return 0.5 * mean_close + 0.5 * (0.0 if np.isnan(js) else js)


def _resample(traj: np.ndarray, max_points: int) -> np.ndarray:
    if len(traj) <= max_points:
        return traj
    idx = np.linspace(0, len(traj) - 1, max_points).round().astype(int)
    return traj[idx]


def dtw_distance(x: np.ndarray, y: np.ndarray, band_fraction: float = 0.25) -> float:
    """Sakoe-Chiba banded DTW between two (n, d) trajectories, normalised by path-length bound."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    n, m = len(x), len(y)
    band = max(int(band_fraction * max(n, m)), abs(n - m)) + 1
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        cost = np.linalg.norm(y[lo - 1:hi] - x[i - 1], axis=1)
        for k, j in enumerate(range(lo, hi + 1)):
            D[i, j] = cost[k] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def trajectory_similarity(t_a: np.ndarray, t_b: np.ndarray, cfg: SimilarityConfig) -> float:
    """t_*: (n, 3) arrays of (arousal, valence, intensity) over time. Returns similarity in (0, 1]."""
    if len(t_a) == 0 or len(t_b) == 0:
        return 0.0
    d = dtw_distance(_resample(t_a, cfg.dtw_max_points), _resample(t_b, cfg.dtw_max_points), cfg.dtw_band_fraction)
    return float(np.exp(-d / cfg.dtw_scale))


class SimilarityIndex(Protocol):
    """Interface to swap brute-force search with FAISS/Annoy/vector DB later."""
    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]: ...


class BruteForceIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray) -> None:
        self.ids, self.vectors = ids, np.asarray(vectors, float)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        sims = [cosine_similarity(query, v) for v in self.vectors]
        order = np.argsort(sims)[::-1][:k]
        return [(self.ids[i], float(sims[i])) for i in order]
