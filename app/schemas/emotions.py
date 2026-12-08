"""Pydantic schemas for emotion-layer objects."""
from __future__ import annotations

from pydantic import BaseModel


class Evidence(BaseModel):
    feature: str
    direction: str
    contribution: float | None = None
    kind: str | None = None          # prototype_dimension | acoustic_association


class TrajectoryPoint(BaseModel):
    time: float
    arousal: float | None
    valence: float | None
    intensity: float | None
    emotion: str                      # prototype_interpretation label
    confidence: float | None
    uncertainty: float | None = None
    confidence_level: str | None = None
    evidence: list[Evidence] = []


class EmotionRegionOut(BaseModel):
    start: float
    end: float
    label: str
    intensity: float | None
    confidence: float | None
    softness: float | None = None
    mean_arousal: float | None = None
    mean_valence: float | None = None
    acoustic_characteristics: list[dict] = []
    explanation: dict | None = None


class TransitionOut(BaseModel):
    time: float
    from_: str
    to: str
    strength: float
    duration: float | None = None
    kind: str | None = None
    tags: list[str] = []
    uncertainty: float | None = None
    contributing_acoustic_changes: list[dict] = []

    model_config = {"populate_by_name": True}


class MomentOut(BaseModel):
    time: float
    duration: float | None = None
    emotion: str
    intensity: float | None
    score: float
    transition_strength: float | None = None
    confidence: float | None = None
    explanation: str | None = None
