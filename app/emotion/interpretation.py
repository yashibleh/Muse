"""Wording + evidence helpers for the interpretation layer. Explanations are associative, never causal."""
from __future__ import annotations

import re

import numpy as np

from app.emotion.taxonomy import DIM_NAMES, INTERPRETATION_STATUS
from app.emotion.trajectory import Trajectory

LAYER_LABEL = INTERPRETATION_STATUS   # "prototype_interpretation"
DISCLAIMER = (
    "Arousal and valence are model predictions trained on DEAM human annotations. Intensity is a derived "
    "metric. Higher-order emotion labels are a prototype interpretation (research hypotheses) and are NOT "
    "ground-truth supervised predictions; no human-annotated dataset for them has been used."
)
_BANNED = re.compile(r"\b(causes?|caused|creates?|created|proves?|proved|makes? (?:the )?listeners? feel)\b", re.I)


def assert_non_causal(text: str) -> str:
    """Guard used by tests and generators: raises if causal wording slips in."""
    if _BANNED.search(text):
        raise ValueError(f"Causal wording not allowed in explanations: {text!r}")
    return text


def direction_label(dim: str, value: float) -> str:
    if dim in ("valence", "arousal"):
        return "positive" if value > 0.15 else "negative" if value < -0.15 else "neutral"
    if dim.endswith("_trend"):
        return "increasing" if value > 0.15 else "decreasing" if value < -0.15 else "stable"
    return "high" if value > 0.6 else "low" if value < 0.4 else "moderate"


def prototype_evidence(traj: Trajectory, i: int, top_k: int = 4) -> list[dict]:
    """Dimensions that contribute most to the match between state i and its top prototype."""
    e = traj.emotions.index(traj.frame["emotion"].iat[i])
    contrib = traj.contributions[i, e]
    order = np.argsort(contrib)[::-1][:top_k]
    out = []
    for d in order:
        if contrib[d] <= 0:
            continue
        dim = DIM_NAMES[d]
        val = float(traj.frame[dim].iat[i])
        out.append({"feature": dim, "direction": direction_label(dim, val), "contribution": round(float(contrib[d]), 4),
                    "value": round(val, 4), "kind": "prototype_dimension"})
    return out


def sentence_for_emotion(emotion: str, confidence: float, evidence: list[dict]) -> str:
    parts = ", ".join(f"{ev['direction']} {ev['feature'].replace('_', ' ')}" for ev in evidence[:3])
    txt = (f"The prototype interpretation associates this region with '{emotion}' "
           f"(confidence {confidence:.2f})" + (f"; the state shows {parts}." if parts else "."))
    return assert_non_causal(txt)
