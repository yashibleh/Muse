"""Compose acoustic / emotional / trajectory similarity between analyzed tracks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import SimilarityConfig
from app.models.similarity import cosine_similarity, emotional_similarity, trajectory_similarity


@dataclass
class TrackRepresentation:
    song_id: int
    embedding: np.ndarray | None
    mean_state: np.ndarray            # (mean valence, mean arousal, mean intensity)
    emotion_distribution: np.ndarray  # aligned to a shared emotion order
    trajectory: np.ndarray            # (n, 3): arousal, valence, intensity


def compare(q: TrackRepresentation, c: TrackRepresentation, cfg: SimilarityConfig) -> dict:
    if q.embedding is not None and c.embedding is not None and len(q.embedding) == len(c.embedding):
        ac = 0.5 * (cosine_similarity(q.embedding, c.embedding) + 1.0)     # map [-1,1] -> [0,1]
    else:
        ac = None
    em = emotional_similarity(q.mean_state, c.mean_state, q.emotion_distribution, c.emotion_distribution)
    tj = trajectory_similarity(q.trajectory, c.trajectory, cfg)
    parts = [(cfg.weights[0], ac), (cfg.weights[1], em), (cfg.weights[2], tj)]
    avail = [(w, s) for w, s in parts if s is not None]
    overall = sum(w * s for w, s in avail) / sum(w for w, _ in avail)
    return {"song_id": c.song_id, "overall_similarity": float(overall), "acoustic_similarity": ac,
            "emotional_similarity": float(em), "trajectory_similarity": float(tj)}


def rank_similar(q: TrackRepresentation, candidates: list[TrackRepresentation], k: int, cfg: SimilarityConfig) -> list[dict]:
    res = [compare(q, c, cfg) for c in candidates if c.song_id != q.song_id]
    return sorted(res, key=lambda r: -r["overall_similarity"])[:k]
