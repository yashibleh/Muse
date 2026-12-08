"""Database schema. Only real uploads / dataset records / actual inference are ever written."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Song(Base):
    __tablename__ = "songs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(255))
    artist: Mapped[str | None] = mapped_column(String(255), nullable=True)
    filename: Mapped[str] = mapped_column(String(255))
    stored_path: Mapped[str] = mapped_column(Text)              # original upload, never modified
    sha256: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    duration: Mapped[float] = mapped_column(Float)
    sample_rate: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(32), default="upload")   # "upload" | "dataset:DEAM"
    is_test_fixture: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="song", cascade="all, delete-orphan")


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    song_id: Mapped[int] = mapped_column(ForeignKey("songs.id"), index=True)
    model_version: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="pending")   # pending|running|complete|failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)     # full frontend JSON (with provenance)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    song: Mapped[Song] = relationship(back_populates="analyses")


class EmotionPrediction(Base):
    __tablename__ = "emotion_predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    timestamp: Mapped[float] = mapped_column(Float)
    arousal: Mapped[float] = mapped_column(Float)
    valence: Mapped[float] = mapped_column(Float)
    intensity: Mapped[float] = mapped_column(Float)
    emotion: Mapped[str] = mapped_column(String(32))          # prototype_interpretation label
    confidence: Mapped[float] = mapped_column(Float)
    uncertainty: Mapped[float] = mapped_column(Float)
    emotion_source: Mapped[str] = mapped_column(String(32), default="prototype_interpretation")


class EmotionSegment(Base):
    __tablename__ = "emotion_segments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)
    emotion: Mapped[str] = mapped_column(String(32))
    intensity: Mapped[float] = mapped_column(Float)
    arousal: Mapped[float] = mapped_column(Float)
    valence: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)


class Transition(Base):
    __tablename__ = "transitions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    timestamp: Mapped[float] = mapped_column(Float)
    from_emotion: Mapped[str] = mapped_column(String(32))
    to_emotion: Mapped[str] = mapped_column(String(32))
    strength: Mapped[float] = mapped_column(Float)


class EmotionalMoment(Base):
    __tablename__ = "emotional_moments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    timestamp: Mapped[float] = mapped_column(Float)
    duration: Mapped[float] = mapped_column(Float)
    emotion: Mapped[str] = mapped_column(String(32))
    intensity: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float)


class AudioFeature(Base):
    __tablename__ = "audio_features"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    song_id: Mapped[int] = mapped_column(ForeignKey("songs.id"), index=True)
    timestamp: Mapped[float] = mapped_column(Float)
    feature_version: Mapped[str] = mapped_column(String(16))
    features: Mapped[dict] = mapped_column(JSON)               # representation (window feature dict)


class Embedding(Base):
    __tablename__ = "embeddings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    song_id: Mapped[int] = mapped_column(ForeignKey("songs.id"), index=True)
    embedding_version: Mapped[str] = mapped_column(String(16))
    kind: Mapped[str] = mapped_column(String(48), default="classical_audio_embedding")
    feature_version: Mapped[str] = mapped_column(String(16))
    vector: Mapped[list] = mapped_column(JSON)


class ModelRegistryEntry(Base):
    __tablename__ = "model_registry"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(16))
    target: Mapped[str] = mapped_column(String(32))
    dataset: Mapped[str] = mapped_column(String(64))
    metrics: Mapped[dict] = mapped_column(JSON)
    path: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class HumanAnnotation(Base):
    """Future human-annotated higher-order emotion dataset (multi-label, per timestamp). Empty until real
    annotations are collected; original annotations are preserved (never edited in place)."""
    __tablename__ = "human_annotations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    song_id: Mapped[int] = mapped_column(ForeignKey("songs.id"), index=True)
    timestamp: Mapped[float] = mapped_column(Float)
    emotion: Mapped[str] = mapped_column(String(32))
    intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    annotator_id: Mapped[str] = mapped_column(String(64), index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
