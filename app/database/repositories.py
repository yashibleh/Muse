"""Data-access functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analysis.pipeline import AnalysisResult
from app.analysis.similarity import TrackRepresentation
from app.database import models as m


def create_song(s: Session, **kw) -> m.Song:
    song = m.Song(**kw)
    s.add(song); s.commit(); s.refresh(song)
    return song


def get_song(s: Session, song_id: int) -> m.Song | None:
    return s.get(m.Song, song_id)


def list_songs(s: Session, limit: int = 100) -> list[m.Song]:
    return list(s.scalars(select(m.Song).order_by(m.Song.id.desc()).limit(limit)))


def create_analysis(s: Session, song_id: int, model_version: str) -> m.Analysis:
    a = m.Analysis(song_id=song_id, model_version=model_version, status="running")
    s.add(a); s.commit(); s.refresh(a)
    return a


def fail_analysis(s: Session, a: m.Analysis, err: str) -> None:
    a.status, a.error = "failed", err
    s.commit()


def save_result(s: Session, a: m.Analysis, r: AnalysisResult, feature_version: str) -> None:
    f = r.trajectory.frame
    s.add_all([m.EmotionPrediction(analysis_id=a.id, timestamp=float(f["time"].iat[i]), arousal=float(f["arousal"].iat[i]),
                                   valence=float(f["valence"].iat[i]), intensity=float(f["intensity"].iat[i]),
                                   emotion=f["emotion"].iat[i], confidence=float(f["confidence"].iat[i]),
                                   uncertainty=float(f["uncertainty"].iat[i])) for i in range(len(f))])
    s.add_all([m.EmotionSegment(analysis_id=a.id, start_time=g.start, end_time=g.end, emotion=g.label, intensity=g.intensity,
                                arousal=g.mean_arousal, valence=g.mean_valence, confidence=g.confidence) for g in r.regions])
    s.add_all([m.Transition(analysis_id=a.id, timestamp=t.time, from_emotion=t.from_state, to_emotion=t.to_state,
                            strength=t.strength) for t in r.transitions])
    s.add_all([m.EmotionalMoment(analysis_id=a.id, timestamp=x.time, duration=x.duration, emotion=x.emotion,
                                 intensity=x.intensity, score=x.score) for x in r.moments])
    s.query(m.AudioFeature).filter_by(song_id=a.song_id, feature_version=feature_version).delete()
    cols = [c for c in r.windows.columns if c != "timestamp"]
    s.add_all([m.AudioFeature(song_id=a.song_id, timestamp=float(row["timestamp"]), feature_version=feature_version,
                              features={c: (None if pd.isna(row[c]) else float(row[c])) for c in cols})
               for _, row in r.windows.iterrows()])
    if r.embedding is not None:
        emb = r.payload["embedding"]
        s.add(m.Embedding(song_id=a.song_id, embedding_version=emb["version"], feature_version=feature_version,
                          vector=[float(x) for x in r.embedding]))
    a.payload, a.status = r.payload, "complete"
    s.commit()


def get_analysis(s: Session, analysis_id: int) -> m.Analysis | None:
    return s.get(m.Analysis, analysis_id)


def latest_analysis_for_song(s: Session, song_id: int) -> m.Analysis | None:
    return s.scalars(select(m.Analysis).where(m.Analysis.song_id == song_id, m.Analysis.status == "complete")
                     .order_by(m.Analysis.id.desc())).first()


def all_embeddings(s: Session) -> list[m.Embedding]:
    return list(s.scalars(select(m.Embedding)))


def to_representation(s: Session, a: m.Analysis, emotion_order: list[str]) -> TrackRepresentation:
    p = a.payload
    tr = p["trajectory"]
    arr = np.array([[t["arousal"], t["valence"], t["intensity"]] for t in tr])
    dist = np.array([p["emotion_distribution"].get(e, 0.0) for e in emotion_order])
    emb = p.get("embedding", {}).get("vector")
    return TrackRepresentation(a.song_id, None if emb is None else np.array(emb),
                               np.array([arr[:, 1].mean(), arr[:, 0].mean(), arr[:, 2].mean()]), dist, arr)


def register_models(s: Session, entries: list[dict]) -> None:
    """Mirror on-disk registry entries into the model_registry table (idempotent by path)."""
    have = {r.path for r in s.scalars(select(m.ModelRegistryEntry))}
    for e in entries:
        if e["path"] not in have:
            s.add(m.ModelRegistryEntry(model_name=e["name"], version=e["version"], target=e["target"],
                                       dataset=e["dataset"], metrics=e["metrics"], path=e["path"]))
    s.commit()
