from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class SongOut(BaseModel):
    id: int
    title: str
    artist: str | None
    filename: str
    duration: float
    sample_rate: int
    source: str
    created_at: datetime

    model_config = {"from_attributes": True}


class UploadResponse(BaseModel):
    song: SongOut
    metadata: dict
    warnings: list[str] = []
