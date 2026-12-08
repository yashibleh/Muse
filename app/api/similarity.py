from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.analysis.similarity import rank_similar
from app.api.deps import get_taxonomy
from app.config import settings
from app.database import models as m
from app.database import repositories as repo
from app.database.database import get_session
from app.schemas.similarity import SimilarityResponse, SimilarTrack
from sqlalchemy import select

router = APIRouter(prefix="/api", tags=["similarity"])


def similar_for(session: Session, song_id: int, k: int) -> list[dict]:
    """Similarity among REAL analyzed songs in the database only."""
    order = get_taxonomy().names
    q = repo.latest_analysis_for_song(session, song_id)
    if q is None:
        return []
    qrep = repo.to_representation(session, q, order)
    reps, ids = [], {}
    for sid in session.scalars(select(m.Analysis.song_id).where(m.Analysis.status == "complete").distinct()):
        if sid == song_id:
            continue
        a = repo.latest_analysis_for_song(session, sid)
        if a and a.payload:
            reps.append(repo.to_representation(session, a, order))
            ids[sid] = repo.get_song(session, sid)
    out = rank_similar(qrep, reps, k, settings.similarity)
    for r in out:
        s = ids[r["song_id"]]
        r["title"], r["artist"] = s.title, s.artist
    return out


@router.get("/similar/{song_id}", response_model=SimilarityResponse)
def similar(song_id: int, k: int = Query(5, ge=1, le=50), session: Session = Depends(get_session)):
    if not repo.get_song(session, song_id):
        raise HTTPException(404, "Song not found.")
    if repo.latest_analysis_for_song(session, song_id) is None:
        raise HTTPException(409, "Song has not been analyzed yet.")
    return SimilarityResponse(song_id=song_id, similar_tracks=[SimilarTrack(**r) for r in similar_for(session, song_id, k)],
                              methods={"acoustic": "cosine on classical_audio_embedding (PCA)",
                                       "emotional": "mean state closeness + Jensen-Shannon on prototype emotion distribution",
                                       "trajectory": "banded DTW over (arousal, valence, intensity)",
                                       "weights": list(settings.similarity.weights)})
