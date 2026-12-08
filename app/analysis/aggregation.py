"""Aggregation of a step-level trajectory into emotional regions and track-level summaries."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from app.config import EmotionConfig
from app.emotion.trajectory import Trajectory


@dataclass
class EmotionRegion:
    start: float
    end: float
    label: str
    mean_arousal: float
    mean_valence: float
    intensity: float
    confidence: float
    softness: float                       # 1 - confidence; frontend may render softer edges when high
    characteristics: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _runs(labels: list[str]) -> list[list]:
    runs: list[list] = []
    for i, lab in enumerate(labels):
        if runs and runs[-1][0] == lab:
            runs[-1][2] = i
        else:
            runs.append([lab, i, i])
    return runs


def _merge_short(runs: list[list], min_steps: int) -> list[list]:
    while len(runs) > 1:
        lengths = [r[2] - r[1] + 1 for r in runs]
        k = int(np.argmin(lengths))
        if lengths[k] >= min_steps:
            break
        nb = [j for j in (k - 1, k + 1) if 0 <= j < len(runs)]
        j = max(nb, key=lambda j: lengths[j])
        lab = runs[j][0]
        lo, hi = min(runs[j][1], runs[k][1]), max(runs[j][2], runs[k][2])
        runs[min(j, k)] = [lab, lo, hi]
        del runs[max(j, k)]
        merged: list[list] = []
        for r in runs:                          # re-join equal neighbours
            if merged and merged[-1][0] == r[0]:
                merged[-1][2] = r[2]
            else:
                merged.append(r)
        runs = merged
    return runs


def build_regions(traj: Trajectory, cfg: EmotionConfig, step_s: float,
                  z_features: pd.DataFrame | None = None, duration: float | None = None) -> list[EmotionRegion]:
    f = traj.frame
    n = len(f)
    if n == 0:
        return []
    runs = _merge_short(_runs(list(f["emotion"])), max(1, int(round(cfg.min_region_s / step_s))))
    times = f["time"].to_numpy()
    regions: list[EmotionRegion] = []
    for _, lo, hi in runs:
        sl = slice(lo, hi + 1)
        label = traj.emotions[int(traj.probabilities[sl].mean(axis=0).argmax())]
        end = float(times[hi] + step_s)
        if duration is not None:
            end = min(end, float(duration))
        chars: list[dict] = []
        if z_features is not None:
            m = np.nan_to_num(z_features.iloc[sl].mean().to_numpy(dtype=float))
            for j in np.argsort(-np.abs(m))[:3]:
                chars.append({"feature": str(z_features.columns[j]),
                              "direction": "higher than track average" if m[j] > 0 else "lower than track average",
                              "magnitude_z": round(float(abs(m[j])), 3)})
        conf = float(f["confidence"].iloc[sl].mean())
        regions.append(EmotionRegion(
            start=float(times[lo]) if lo > 0 else 0.0, end=end, label=label,
            mean_arousal=float(f["arousal"].iloc[sl].mean()), mean_valence=float(f["valence"].iloc[sl].mean()),
            intensity=float(f["intensity"].iloc[sl].mean()), confidence=conf, softness=1.0 - conf,
            characteristics=chars))
    return regions


def emotion_distribution(traj: Trajectory) -> dict[str, float]:
    """Mean prototype probability per emotion across the track (prototype interpretation)."""
    return {e: float(p) for e, p in zip(traj.emotions, traj.probabilities.mean(axis=0))}
