from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.analysis.pipeline import ModelsNotTrainedError, analyze_song
from app.api.deps import get_bundle, get_registry, get_taxonomy
from app.audio.validation import AudioValidationError
from app.config import settings
from app.database import repositories as repo
from app.database.database import get_session
from app.schemas.analysis import AnalysisSummary, FrontendAnalysis, SectionResponse

router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/analyze/{song_id}", response_model=AnalysisSummary)
def analyze(song_id: int, session: Session = Depends(get_session)) -> AnalysisSummary:
    song = repo.get_song(session, song_id)
    if not song:
        raise HTTPException(404, "Song not found.")
    bundle = get_bundle()
    if not bundle.ready():
        raise HTTPException(409, "Arousal/valence models: Not trained yet. Train on real DEAM data first.")
    version = (next(iter(bundle.pointwise["arousal"].values())).meta.version)
    a = repo.create_analysis(session, song_id, version)
    try:
        res = analyze_song(song.stored_path, bundle, settings, get_taxonomy(), get_registry(),
                           {"id": song.id, "title": song.title, "artist": song.artist})
        repo.save_result(session, a, res, settings.features.version)
    except (AudioValidationError, ModelsNotTrainedError) as exc:
        repo.fail_analysis(session, a, str(exc))
        raise HTTPException(422, str(exc))
    except Exception as exc:  # noqa: BLE001
        repo.fail_analysis(session, a, f"{type(exc).__name__}: {exc}")
        raise HTTPException(500, "Analysis failed; see analysis record for details.")
    return AnalysisSummary(analysis_id=a.id, song_id=song_id, status=a.status, model_version=version)


def _complete(session: Session, analysis_id: int):
    a = repo.get_analysis(session, analysis_id)
    if not a:
        raise HTTPException(404, "Analysis not found.")
    if a.status != "complete" or not a.payload:
        raise HTTPException(409, f"Analysis status is '{a.status}'.")
    return a


@router.get("/analysis/{analysis_id}", response_model=FrontendAnalysis)
def get_analysis(analysis_id: int, session: Session = Depends(get_session)):
    a = _complete(session, analysis_id)
    p = dict(a.payload)
    p["song"]["id"] = str(a.song_id)
    from app.api.similarity import similar_for
    p["similar_tracks"] = similar_for(session, a.song_id, 5)
    return FrontendAnalysis(analysis_id=analysis_id, **{k: p[k] for k in
                            ("song", "trajectory", "emotions", "transitions", "moments", "features", "similar_tracks", "model",
                             "traceability", "embedding", "emotion_distribution", "higher_order_layer_status")})


def _section(name: str, key: str):
    @router.get(f"/analysis/{{analysis_id}}/{name}", response_model=SectionResponse, name=f"analysis_{name}")
    def endpoint(analysis_id: int, session: Session = Depends(get_session)) -> SectionResponse:
        return SectionResponse(analysis_id=analysis_id, data=_complete(session, analysis_id).payload[key])
    return endpoint


for _n, _k in (("trajectory", "trajectory"), ("emotions", "emotions"), ("segments", "emotions"), ("transitions", "transitions"),
               ("moments", "moments"), ("features", "features"), ("embedding", "embedding")):
    _section(_n, _k)
