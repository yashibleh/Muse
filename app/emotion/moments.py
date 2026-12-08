"""Emotional-moment detection: local maxima of a composite score with non-maximum suppression."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from app.config import MomentConfig
from app.emotion.interpretation import assert_non_causal
from app.emotion.trajectory import Trajectory
from app.emotion.transitions import Transition


@dataclass
class EmotionalMoment:
    time: float
    duration: float
    emotion: str
    intensity: float
    transition_strength: float
    score: float
    confidence: float
    explanation: str
    components: dict

    def to_dict(self) -> dict:
        return asdict(self)


def moment_score(traj: Trajectory, strength: np.ndarray, steps: pd.DataFrame,
                 transitions: list[Transition], cfg: MomentConfig, step_s: float) -> tuple[np.ndarray, dict]:
    f, n = traj.frame, len(traj.frame)
    w = np.array(cfg.weights) / np.sum(cfg.weights)
    intensity = f["intensity"].to_numpy()
    fd = steps["d_features"].to_numpy()
    fchg = np.clip(fd / (np.percentile(fd, 95) + 1e-9), 0, 1) if n > 1 and fd.max() > 0 else np.zeros(n)
    u = f["uncertainty"].to_numpy()
    spike = np.clip(np.maximum(0.0, (u - u.mean()) / (u.std() + 1e-9)) / 3.0, 0, 1)
    rev = np.zeros(n)
    reach = max(1, int(round(3.0 / step_s)))
    for t in transitions:
        if "reversal" in t.tags:
            rev[max(0, t.index - reach): t.index + reach + 1] = 1.0
    comps = {"intensity": intensity, "transition_strength": strength, "feature_change": fchg,
             "uncertainty_spike": spike, "reversal": rev}
    score = sum(wi * c for wi, c in zip(w, comps.values()))
    return np.asarray(score), comps


def detect_moments(traj: Trajectory, strength: np.ndarray, steps: pd.DataFrame,
                   transitions: list[Transition], cfg: MomentConfig, step_s: float) -> list[EmotionalMoment]:
    f, n = traj.frame, len(traj.frame)
    if n < 3:
        return []
    score, comps = moment_score(traj, strength, steps, transitions, cfg, step_s)
    dist = max(1, int(round(cfg.min_distance_s / step_s)))
    peaks, _ = find_peaks(score, height=cfg.min_score, distance=dist, prominence=0.05)
    if peaks.size == 0:
        return []
    widths = peak_widths(score, peaks, rel_height=0.5)[0]
    order = np.argsort(-score[peaks])[: cfg.max_moments]
    out: list[EmotionalMoment] = []
    for j in sorted(order, key=lambda j: peaks[j]):
        i = int(peaks[j])
        lo, hi = max(0, i - int(widths[j] // 2)), min(n, i + int(widths[j] // 2) + 1)
        ranked = sorted(((k, float(v[i])) for k, v in comps.items()), key=lambda kv: -kv[1])[:2]
        why = " and ".join(k.replace("_", " ") for k, _ in ranked)
        emo = f["emotion"].iat[i]
        text = assert_non_causal(
            f"Acoustic and model evidence suggests a salient region here: {why} are elevated "
            f"(prototype interpretation: '{emo}').")
        out.append(EmotionalMoment(
            time=float(f["time"].iat[i]), duration=float(widths[j] * step_s), emotion=emo,
            intensity=float(f["intensity"].iat[i]), transition_strength=float(strength[i]), score=float(score[i]),
            confidence=float(f["confidence"].iloc[lo:hi].mean()), explanation=text,
            components={k: round(float(v[i]), 4) for k, v in comps.items()}))
    return out
