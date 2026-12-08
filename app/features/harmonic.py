"""Harmonic features: chroma, tonnetz, harmonic/percussive ratio, key ESTIMATE (with quality metadata)."""
from __future__ import annotations

import librosa
import numpy as np

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles (major / minor)
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def harmonic_channels(S: np.ndarray, sr: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Frame-level chroma_0..11, tonnetz_0..5 and harmonic_ratio. Also returns the raw chroma matrix."""
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=sr)
    tonnetz = librosa.feature.tonnetz(chroma=chroma, sr=sr)
    H, P = librosa.decompose.hpss(S)
    he, pe = (H ** 2).sum(axis=0), (P ** 2).sum(axis=0)
    out = {f"chroma_{i}": chroma[i] for i in range(12)}
    out.update({f"tonnetz_{i}": tonnetz[i] for i in range(6)})
    out["harmonic_ratio"] = he / (he + pe + 1e-12)     # in [0, 1]; 1 = purely harmonic energy
    return out, chroma


def estimate_key(chroma: np.ndarray) -> dict:
    """Krumhansl-Schmuckler key ESTIMATE. Not reliable for modulating, atonal or percussive music.

    `confidence` is the correlation gap between the best and second-best key (0..~1);
    `quality` is 'low' when the gap or the best correlation is small.
    """
    mean = chroma.mean(axis=1)
    if mean.std() < 1e-9:
        return {"key": None, "mode": None, "correlation": 0.0, "confidence": 0.0, "quality": "unavailable",
                "note": "Flat chroma; key cannot be estimated."}
    scores = []
    for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
        for k in range(12):
            scores.append((float(np.corrcoef(mean, np.roll(prof, k))[0, 1]), k, mode))
    scores.sort(reverse=True)
    (best, k, mode), second = scores[0], scores[1][0]
    gap = best - second
    return {"key": PITCH_CLASSES[k], "mode": mode, "correlation": float(best), "confidence": float(max(gap, 0.0)),
            "quality": "low" if (gap < 0.05 or best < 0.5) else "moderate",
            "note": "Estimate only; not validated against annotated keys."}


def chroma_summary(chroma: np.ndarray) -> dict:
    mean = chroma.mean(axis=1)
    dist = mean / (mean.sum() + 1e-12)
    return {"pitch_class_distribution": dist.tolist(), "chroma_mean": mean.tolist(),
            "chroma_variability": float(chroma.std(axis=1).mean())}
