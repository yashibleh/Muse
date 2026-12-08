from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import repositories as repo
from app.database.database import get_session
from app.schemas.songs import SongOut

router = APIRouter(prefix="/api", tags=["songs"])


@router.get("/songs", response_model=list[SongOut])
def list_songs(session: Session = Depends(get_session)):
    return repo.list_songs(session)


@router.get("/songs/{song_id}", response_model=SongOut)
def get_song(song_id: int, session: Session = Depends(get_session)):
    s = repo.get_song(session, song_id)
    if not s:
        raise HTTPException(404, "Song not found.")
    return s
