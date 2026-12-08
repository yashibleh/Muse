from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.audio.metadata import build_metadata
from app.audio.preprocessing import preprocess_audio
from app.audio.loader import load_audio
from app.audio.validation import AudioValidationError, validate_audio
from app.config import settings
from app.database import repositories as repo
from app.database.database import get_session
from app.schemas.songs import SongOut, UploadResponse

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...), title: str | None = Form(None), artist: str | None = Form(None),
           session: Session = Depends(get_session)) -> UploadResponse:
    """Store the original file untouched, validate it, create a song record."""
    ext = Path(file.filename or "").suffix.lower()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        validate_audio(dest, settings.audio)
        y, sr, ch, _ = load_audio(dest, settings.audio.sample_rate)
        warnings = []
        try:
            _, rep = preprocess_audio(y, settings.audio)
            if rep.is_clipped: warnings.append(f"Clipping detected ({rep.clipping_ratio:.2%} of samples).")
            if rep.is_quiet: warnings.append("Audio is extremely quiet; gain will be applied for analysis.")
        except AudioValidationError as exc:
            raise AudioValidationError(str(exc))
        meta = build_metadata(dest, len(y), sr, ch, settings.audio.sample_rate, title or Path(file.filename or "").stem, artist)
    except AudioValidationError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc))
    song = repo.create_song(session, title=meta.title, artist=artist, filename=file.filename or dest.name,
                            stored_path=str(dest), sha256=meta.sha256, duration=meta.duration_s, sample_rate=meta.original_sample_rate)
    return UploadResponse(song=SongOut.model_validate(song), metadata=meta.to_dict(), warnings=warnings)
