"""End-to-end analysis. Each stage is a small function; `analyze_song` only orchestrates."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from app.analysis import aggregation, explanation
from app.audio.loader import load_audio
from app.audio.metadata import AudioMetadata, build_metadata
from app.audio.preprocessing import PreprocessReport, preprocess_audio
from app.audio.segmentation import make_grid
from app.audio.validation import validate_audio
from app.config import PIPELINE_VERSION, PREPROCESSING_VERSION, Settings
from app.datasets.sequences import sequence_feature_names
from app.emotion.interpretation import DISCLAIMER, LAYER_LABEL
from app.emotion.moments import detect_moments
from app.emotion.prototypes import PrototypeScorer
from app.emotion.taxonomy import Taxonomy
from app.emotion.trajectory import Trajectory, activity_from_windows, apply_warmup_penalty, build_trajectory
from app.emotion.transitions import detect_transitions
from app.features.extractor import (FrameFeatures, base_columns, extract_frame_features, frontend_feature_series,
                                    window_features)
from app.models import embeddings as emb_mod
from app.models.base import TrainedModel
from app.models.higher_emotions import layer_status
from app.models.registry import ModelRegistry
from app.models.temporal import temporal_matrix
from app.utils import json_safe

log = logging.getLogger(__name__)
TARGETS = ("arousal", "valence")


class ModelsNotTrainedError(RuntimeError):
    """Raised when analysis is requested but no trained arousal/valence models exist."""


@dataclass
class ModelBundle:
    pointwise: dict[str, dict[str, TrainedModel]]
    temporal: dict[str, dict[str, TrainedModel]]
    embedder: TrainedModel | None
    primary: str

    @classmethod
    def load(cls, registry: ModelRegistry, primary: str) -> "ModelBundle":
        return cls({t: registry.load_family("pointwise", t) for t in TARGETS},
                   {t: registry.load_family("temporal", t) for t in TARGETS},
                   next(iter(registry.load_family("embedding", "audio_embedding").values()), None), primary)

    def ready(self) -> bool:
        return all(self.pointwise[t] for t in TARGETS)

    def describe(self) -> dict:
        def d(m): return {k: {"version": v.meta.version, "metrics": v.meta.metrics} for k, v in m.items()}
        return {"pointwise": {t: d(self.pointwise[t]) for t in TARGETS}, "temporal": {t: d(self.temporal[t]) for t in TARGETS},
                "embedding": None if self.embedder is None else self.embedder.meta.version}


@dataclass
class AnalysisResult:
    payload: dict
    trajectory: Trajectory
    windows: pd.DataFrame
    metadata: AudioMetadata
    transitions: list = field(default_factory=list)
    moments: list = field(default_factory=list)
    regions: list = field(default_factory=list)
    embedding: np.ndarray | None = None
    song_vector: np.ndarray | None = None
    emotion_distribution: dict = field(default_factory=dict)


def predict_target(bundle: ModelBundle, target: str, win: pd.DataFrame, base_cols: list[str],
                   cfg: Settings) -> tuple[np.ndarray, np.ndarray, dict]:
    """Primary prediction (temporal where a full 10 s context exists, else pointwise) + model disagreement."""
    pw = bundle.pointwise[target]
    missing = [c for m in pw.values() for c in m.meta.feature_names if c not in win.columns]
    if missing:
        raise RuntimeError(f"Feature mismatch (model expects {missing[:3]}...). Retrain with feature_version={cfg.features.version}.")
    preds = {f"pointwise:{k}": m.predict(win) for k, m in pw.items()}
    primary = preds.get(f"pointwise:{bundle.primary}", next(iter(preds.values())))
    series = primary.copy()
    tm = bundle.temporal[target]
    if tm:
        X, rows = temporal_matrix(win, base_cols, cfg.sequence)
        if len(rows):
            for k, m in tm.items():
                if m.meta.feature_names != sequence_feature_names(base_cols):
                    raise RuntimeError("Temporal model feature layout mismatch; retrain temporal models.")
                p = np.full(len(win), np.nan)
                p[rows] = m.estimator.predict(X)
                preds[f"temporal:{k}"] = p
            tp = preds.get(f"temporal:{bundle.primary}")
            if tp is not None:
                series = np.where(np.isnan(tp), series, tp)
    stack = np.vstack(list(preds.values()))
    disagreement = np.nanstd(stack, axis=0) if len(stack) > 1 else np.zeros(len(win))
    used = {"primary_pointwise": bundle.primary, "temporal_used": bool(tm), "members": list(preds)}
    return np.clip(series, -1, 1), disagreement, used


def _regressor_error(bundle: ModelBundle) -> float:
    """Mean held-out RMSE (arousal, valence) of the primary pointwise models, from their saved metadata."""
    vals = []
    for t in TARGETS:
        fam = bundle.pointwise[t]
        m = fam.get(bundle.primary) or next(iter(fam.values()))
        if isinstance(m.meta.metrics.get("rmse"), (int, float)):
            vals.append(float(m.meta.metrics["rmse"]))
    return float(np.mean(vals)) if vals else 0.0


def track_range_flags(f: pd.DataFrame, cfg: Settings) -> tuple[dict, list[dict]]:
    rng = {}
    for c in ("arousal", "valence"):
        lo, hi = np.percentile(f[c], [5, 95])
        rng[c] = {"min": float(f[c].min()), "max": float(f[c].max()), "std": float(f[c].std()), "p5": float(lo), "p95": float(hi)}
    flags = []
    if all(rng[c]["p95"] - rng[c]["p5"] < cfg.emotion.narrow_range_span for c in rng):
        flags.append({"flag": "narrow_predicted_range",
                      "message": "Predictions occupy a small part of the arousal/valence plane (models tend to compress toward the middle); "
                                 "labels may be driven by small differences. Treat absolute labels cautiously."})
    flags.append({"flag": "valence_low_reliability",
                  "message": "Valence regressors explain a modest share of variance on held-out DEAM songs; valence-dependent labels are less reliable."})
    if f["warmup"].any():
        flags.append({"flag": "warmup_region", "message": "Steps before one context window (5 s) use truncated windows; extra uncertainty applied."})
    return rng, flags


def _relative(x: np.ndarray) -> np.ndarray:
    """Derived view: position relative to this track's own median/extent, in [-1, 1]. Not a prediction."""
    d = x - np.median(x)
    m = np.abs(d).max()
    return d / m if m > 1e-9 else np.zeros_like(d)


def analyze_song(audio_path: Path, bundle: ModelBundle, cfg: Settings, taxonomy: Taxonomy,
                 registry: ModelRegistry, song: dict | None = None) -> AnalysisResult:
    if not bundle.ready():
        raise ModelsNotTrainedError("Arousal/valence models: Not trained yet. Run scripts/train_all.py on real DEAM data.")
    audio_path = Path(audio_path)
    probe = validate_audio(audio_path, cfg.audio)                                          # validate_audio()
    y, orig_sr, channels, _ = load_audio(audio_path, cfg.audio.sample_rate)                # load_audio()
    y, pp = preprocess_audio(y, cfg.audio)                                                 # preprocess_audio()
    meta = build_metadata(audio_path, len(y), orig_sr, channels, cfg.audio.sample_rate,
                          (song or {}).get("title"), (song or {}).get("artist"))
    ff = extract_frame_features(y, cfg.audio.sample_rate, cfg.features, cfg.audio)         # extract_features()
    times = make_grid(ff.duration_s, cfg.features.step_s)                                  # create_windows()
    win = window_features(ff, times, cfg.features)
    bcols = base_columns(ff.channel_names)
    a, a_dis, a_used = predict_target(bundle, "arousal", win, bcols, cfg)                  # predict_arousal()
    v, v_dis, v_used = predict_target(bundle, "valence", win, bcols, cfg)                  # predict_valence()
    scorer = PrototypeScorer(taxonomy, cfg.emotion)
    activity = activity_from_windows(win, cfg.emotion)
    reg_err = _regressor_error(bundle)
    traj = build_trajectory(times, a, v, 0.5 * (a_dis + v_dis), activity, scorer, cfg.emotion, reg_err)  # representation+intensity+prototypes+uncertainty
    apply_warmup_penalty(traj, cfg.features.context_s, cfg.emotion)
    z = explanation.zscore_features(win, bcols)
    transitions, strength, steps = detect_transitions(traj, z, cfg.transition)             # detect_transitions()
    moments = detect_moments(traj, strength, steps, transitions, cfg.moment, cfg.features.step_s)  # detect_emotional_moments()
    regions = aggregation.build_regions(traj, cfg.emotion, cfg.features.step_s, z, ff.duration_s)  # build_emotional_regions()
    from app.models.embeddings import embed, song_vector
    sv = song_vector(win, bcols)
    embedding = embed(bundle.embedder.estimator, sv) if bundle.embedder is not None else None  # generate_embedding()
    result = AnalysisResult({}, traj, win, meta, transitions, moments, regions, embedding, sv,
                            aggregation.emotion_distribution(traj))
    result.payload = build_payload(result, ff, pp, bundle, a_used, v_used, cfg, taxonomy, song or {})  # return_frontend_analysis()
    return result


def build_payload(r: AnalysisResult, ff: FrameFeatures, pp: PreprocessReport, bundle: ModelBundle,
                  a_used: dict, v_used: dict, cfg: Settings, taxonomy: Taxonomy, song: dict) -> dict:
    f, traj = r.trajectory.frame, r.trajectory
    rel_a, rel_v = _relative(f["arousal"].to_numpy()), _relative(f["valence"].to_numpy())
    track_range, quality_flags = track_range_flags(f, cfg)
    pts = []
    for i in range(len(f)):
        ex = explanation.explain_step(traj, i)
        pts.append({"time": float(f["time"].iat[i]), "arousal": float(f["arousal"].iat[i]), "valence": float(f["valence"].iat[i]),
                    "intensity": float(f["intensity"].iat[i]), "emotion": f["emotion"].iat[i],
                    "confidence": float(f["confidence"].iat[i]), "uncertainty": float(f["uncertainty"].iat[i]),
                    "confidence_level": f["confidence_level"].iat[i], "evidence": ex["evidence"],
                    "arousal_relative": float(rel_a[i]), "valence_relative": float(rel_v[i]), "warmup": bool(f["warmup"].iat[i]),
                    "intensity_change": float(f["intensity_change"].iat[i]), "is_intensity_peak": bool(f["is_intensity_peak"].iat[i])})
    def reg(x):
        d = x.to_dict()
        return {"start": d["start"], "end": d["end"], "label": d["label"], "intensity": d["intensity"], "confidence": d["confidence"],
                "softness": d["softness"], "mean_arousal": d["mean_arousal"], "mean_valence": d["mean_valence"],
                "acoustic_characteristics": d["characteristics"],
                "explanation": explanation.explain_region(traj, x, cfg.features.step_s)}
    a_meta = bundle.pointwise["arousal"].get(bundle.primary) or next(iter(bundle.pointwise["arousal"].values()))
    v_meta = bundle.pointwise["valence"].get(bundle.primary) or next(iter(bundle.pointwise["valence"].values()))
    payload = {
        "song": {"id": str(song.get("id", "")), "title": r.metadata.title, "artist": r.metadata.artist, "duration": r.metadata.duration_s},
        "trajectory": pts,
        "emotions": [reg(x) for x in r.regions],
        "transitions": [{"time": t.time, "from": t.from_state, "to": t.to_state, "strength": t.strength, "duration": t.duration,
                         "kind": t.kind, "tags": t.tags, "uncertainty": t.uncertainty,
                         "delta": {"arousal": t.delta_arousal, "valence": t.delta_valence, "intensity": t.delta_intensity},
                         "contributing_acoustic_changes": t.contributing_changes} for t in r.transitions],
        "moments": [{"time": m.time, "duration": m.duration, "emotion": m.emotion, "intensity": m.intensity, "score": m.score,
                     "transition_strength": m.transition_strength, "confidence": m.confidence, "explanation": m.explanation,
                     "components": m.components} for m in r.moments],
        "features": frontend_feature_series(r.windows, ff),
        "global_features": ff.global_features,
        "emotion_distribution": r.emotion_distribution,
        "embedding": ({"kind": emb_mod.EMBEDDING_KIND, "version": bundle.embedder.meta.version, "vector": r.embedding.tolist()}
                      if r.embedding is not None else {"status": "Not trained yet"}),
        "similar_tracks": [],
        "track_range": track_range,
        "quality_flags": quality_flags,
        "derived_views": "arousal_relative/valence_relative are derived (track-relative) views, not model predictions",
        "model": {
            "name": "Muse Temporal Emotion Model", "version": a_meta.meta.version, "dataset": cfg.training.dataset_name,
            "arousal_model": a_meta.meta.name, "valence_model": v_meta.meta.name,
            "higher_order_emotion_layer": LAYER_LABEL,
            "arousal_prediction": a_used, "valence_prediction": v_used,
            "heldout_metrics_reference": {"arousal": a_meta.meta.metrics, "valence": v_meta.meta.metrics,
                                          "note": "Measured on held-out DEAM songs; may not transfer to other genres/cultures."},
        },
        "traceability": {"pipeline_version": PIPELINE_VERSION, "preprocessing_version": PREPROCESSING_VERSION,
                         "preprocessing_report": pp.to_dict(), "feature_version": cfg.features.version,
                         "window": {"step_s": cfg.features.step_s, "context_s": cfg.features.context_s},
                         "sequence_length": cfg.sequence.length, "taxonomy_version": taxonomy.version,
                         "model_versions": bundle.describe()},
        "provenance": {"arousal_valence": "model_prediction (supervised on DEAM human annotations)",
                       "intensity": "derived_metric", "higher_order_emotions": LAYER_LABEL,
                       "transitions_moments_regions": "derived_from_model_predictions",
                       "human_annotations": "none for this analysis", "user_annotations": "none"},
        "notice": DISCLAIMER,
        "higher_order_layer_status": layer_status(taxonomy),
        "audio": r.metadata.to_dict(),
    }
    return json_safe(payload)
