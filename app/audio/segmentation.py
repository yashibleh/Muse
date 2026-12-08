"""Temporal grid helpers."""
from __future__ import annotations

import numpy as np


def make_grid(duration_s: float, step_s: float) -> np.ndarray:
    """Analysis timestamps 0, step, 2*step, ... strictly below duration."""
    return np.arange(0.0, duration_s, step_s)


def window_frame_range(frame_times: np.ndarray, t: float, context_s: float, min_frames: int = 2) -> tuple[int, int]:
    """Frame index range [lo, hi) of the causal window (t - context, t]. Always >= min_frames frames."""
    hi = int(np.searchsorted(frame_times, t, side="right"))
    lo = int(np.searchsorted(frame_times, t - context_s, side="left"))
    hi = min(max(hi, min_frames), len(frame_times))
    lo = min(lo, max(0, hi - min_frames))
    return lo, hi
