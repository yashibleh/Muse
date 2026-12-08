from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from app.api.deps import get_bundle
from app.config import FEATURE_VERSION, PIPELINE_VERSION
from app.database.database import engine

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict:
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        db = "ok"
    except Exception as exc:  # noqa: BLE001
        db = f"error: {type(exc).__name__}"
    b = get_bundle()
    return {"status": "ok" if db == "ok" else "degraded", "database": db, "pipeline_version": PIPELINE_VERSION,
            "feature_version": FEATURE_VERSION, "arousal_valence_models": "loaded" if b.ready() else "Not trained yet",
            "embedding_model": "loaded" if b.embedder else "Not trained yet",
            "higher_order_emotion_layer": "prototype_interpretation"}
