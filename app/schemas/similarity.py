from __future__ import annotations

from pydantic import BaseModel

from app.schemas.analysis import MuseResponse


class SimilarTrack(BaseModel):
    song_id: int
    title: str | None = None
    artist: str | None = None
    overall_similarity: float
    acoustic_similarity: float | None = None   # None when embeddings are unavailable
    emotional_similarity: float
    trajectory_similarity: float


class SimilarityResponse(MuseResponse):
    song_id: int
    similar_tracks: list[SimilarTrack]
    methods: dict
