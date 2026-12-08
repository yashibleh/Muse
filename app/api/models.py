from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_registry, get_taxonomy
from app.config import settings
from app.database import repositories as repo
from app.database.database import get_session
from app.models.higher_emotions import layer_status

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models")
def list_models(session: Session = Depends(get_session)) -> dict:
    reg = get_registry()
    entries = reg.entries()
    repo.register_models(session, [e for e in entries if e.get("kind") != "embedding"])
    return {**reg.summary(settings.training.primary_model),
            "higher_order_emotion_model": layer_status(get_taxonomy()),
            "taxonomy": [s.to_dict() for s in get_taxonomy().specs()],
            "custom_emotion_dataset": "None integrated (no human-annotated higher-order emotion data)"}
