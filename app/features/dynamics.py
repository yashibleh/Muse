"""Dynamics: slopes, crescendo/decrescendo regions, local peaks/valleys, volatility, stability."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.signal import find_peaks

from app.utils import moving_average


def _slope(x: np.ndarray, t: np.ndarray) -> float:
    return float(stats.linregress(t, x).slope) if len(x) > 2 else 0.0


def trend_regions(x: np.ndarray, t: np.ndarray, smooth: int = 21, min_len_s: float = 2.0,
                  rel_slope: float = 0.5) -> dict[str, list[dict]]:
    """Regions of sustained rise (crescendo-like) or fall (decrescendo-like) in a smoothed signal."""
    if len(x) < 5:
        return {"crescendo_like": [], "decrescendo_like": []}
    xs = moving_average(x, smooth)
    d = np.gradient(xs, t)
    thr = rel_slope * np.std(d)
    out = {"crescendo_like": [], "decrescendo_like": []}
    for key, mask in (("crescendo_like", d > thr), ("decrescendo_like", d < -thr)):
        start = None
        for i, m in enumerate(np.r_[mask, False]):
            if m and start is None:
                start = i
            elif not m and start is not None:
                if t[i - 1] - t[start] >= min_len_s:
                    out[key].append({"start": float(t[start]), "end": float(t[i - 1])})
                start = None
    return out


def dynamics_summary(channels: dict[str, np.ndarray], t: np.ndarray) -> dict:
    """channels needs 'rms', 'spectral_centroid', 'onset_strength' frame-level arrays aligned with t."""
    rms = channels["rms"]
    peaks, _ = find_peaks(moving_average(rms, 9), prominence=0.1 * (rms.max() - rms.min() + 1e-12))
    valleys, _ = find_peaks(-moving_average(rms, 9), prominence=0.1 * (rms.max() - rms.min() + 1e-12))
    rel = np.abs(np.diff(rms)).mean() / (rms.mean() + 1e-12) if len(rms) > 1 else 0.0
    return {
        "energy_slope_per_s": _slope(rms, t),
        "spectral_centroid_slope_per_s": _slope(channels["spectral_centroid"], t),
        "onset_slope_per_s": _slope(channels["onset_strength"], t),
        **trend_regions(rms, t),
        "local_peaks_s": t[peaks].tolist(), "local_valleys_s": t[valleys].tolist(),
        "volatility": float(rel), "stability": float(1.0 / (1.0 + rel)),
    }
