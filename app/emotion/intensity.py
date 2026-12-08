"""Emotional intensity: a *derived metric* (weighted distance from neutral arousal/valence).

It is NOT a human intensity annotation and must not be presented as ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from app.config import EmotionConfig


@dataclass
class IntensityResult:
    intensity: np.ndarray
    change: np.ndarray       # first difference (per step)
    slope: np.ndarray        # d(intensity)/dt, per second
    is_peak: np.ndarray      # local maxima flags


def compute_intensity(arousal: np.ndarray, valence: np.ndarray, cfg: EmotionConfig) -> np.ndarray:
    """Weighted radius from neutral (0, 0), normalised to [0, 1]."""
    wa, wv = cfg.arousal_weight, cfg.valence_weight
    r = np.sqrt((wa * np.asarray(arousal)) ** 2 + (wv * np.asarray(valence)) ** 2)
    return np.clip(r / np.sqrt(wa ** 2 + wv ** 2), 0.0, 1.0)


def analyze_intensity(times: np.ndarray, arousal: np.ndarray, valence: np.ndarray,
                      cfg: EmotionConfig) -> IntensityResult:
    inten = compute_intensity(arousal, valence, cfg)
    n = inten.size
    change = np.zeros(n)
    if n > 1:
        change[1:] = np.diff(inten)
    slope = np.gradient(inten, times) if n > 1 and np.all(np.diff(times) > 0) else np.zeros(n)
    peaks = np.zeros(n, dtype=bool)
    if n >= 3:
        idx, _ = find_peaks(inten)
        peaks[idx] = True
    return IntensityResult(inten, change, slope, peaks)
