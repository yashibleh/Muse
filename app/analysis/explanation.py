"""Evidence generation. Wording is associative ('associated with', 'acoustic evidence suggests')."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.analysis.aggregation import EmotionRegion
from app.emotion.interpretation import assert_non_causal, direction_label, prototype_evidence, sentence_for_emotion
from app.emotion.taxonomy import DIM_NAMES
from app.emotion.trajectory import Trajectory


def zscore_features(win: pd.DataFrame, base_cols: list[str]) -> pd.DataFrame:
    """Track-relative z-scores of base features (used to describe what is high/low in THIS track)."""
    X = win[base_cols].astype(float)
    return ((X - X.mean()) / (X.std(ddof=0) + 1e-9)).fillna(0.0)


def acoustic_evidence(z_row: pd.Series, top_k: int = 3) -> list[dict]:
    idx = z_row.abs().sort_values(ascending=False).index[:top_k]
    return [{"feature": c.replace("__mean", ""), "direction": "high" if z_row[c] > 0 else "low",
             "z_vs_track": round(float(z_row[c]), 3), "kind": "acoustic_association"} for c in idx]


def explain_step(traj: Trajectory, i: int, top_k: int = 3) -> dict:
    ev = prototype_evidence(traj, i, top_k)
    conf = float(traj.frame["confidence"].iat[i])
    return {"emotion": traj.frame["emotion"].iat[i], "confidence": round(conf, 4), "evidence": ev,
            "source": "prototype_interpretation", "summary": sentence_for_emotion(traj.frame["emotion"].iat[i], conf, ev)}


def explain_region(traj: Trajectory, region: EmotionRegion, step_s: float, top_k: int = 4) -> dict:
    t = traj.frame["time"].to_numpy()
    sl = (t >= region.start - 1e-9) & (t < region.end)
    e = traj.emotions.index(region.label)
    contrib = traj.contributions[sl, e].mean(axis=0) if sl.any() else np.zeros(len(DIM_NAMES))
    ev = []
    for d in np.argsort(-contrib)[:top_k]:
        dim = DIM_NAMES[d]
        val = float(traj.frame[dim][sl].mean()) if sl.any() else 0.0
        ev.append({"feature": dim, "direction": direction_label(dim, val), "contribution": round(float(contrib[d]), 4),
                   "kind": "prototype_dimension"})
    return {"emotion": region.label, "confidence": round(region.confidence, 4), "evidence": ev,
            "acoustic_evidence": region.characteristics, "source": "prototype_interpretation",
            "summary": assert_non_causal(sentence_for_emotion(region.label, region.confidence, ev))}
