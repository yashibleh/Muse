from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.emotion.interpretation import DISCLAIMER

DEFAULT_PROVENANCE = {
    "arousal_valence": "model_prediction (supervised on DEAM human annotations)",
    "intensity": "derived_metric",
    "higher_order_emotions": "prototype_interpretation",
    "human_annotations": "none",
}


class MuseResponse(BaseModel):
    """Base of every analysis-related response: always states what is predicted vs interpreted."""
    provenance: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_PROVENANCE))
    notice: str = DISCLAIMER


class AnalysisSummary(MuseResponse):
    analysis_id: int
    song_id: int
    status: str
    model_version: str | None = None
    error: str | None = None


class FrontendAnalysis(MuseResponse):
    """Full frontend payload (see pipeline.build_payload). Sections are validated by their own endpoints."""
    analysis_id: int
    song: dict[str, Any]
    trajectory: list[dict[str, Any]]
    emotions: list[dict[str, Any]]
    transitions: list[dict[str, Any]]
    moments: list[dict[str, Any]]
    features: dict[str, Any]
    similar_tracks: list[dict[str, Any]] = []
    model: dict[str, Any]
    traceability: dict[str, Any] = {}
    embedding: dict[str, Any] = {}
    emotion_distribution: dict[str, float] = {}
    higher_order_layer_status: dict[str, Any] = {}


class SectionResponse(MuseResponse):
    analysis_id: int
    data: Any
