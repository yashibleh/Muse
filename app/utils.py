"""Small shared helpers."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy/NaN/inf values into strict-JSON-compatible Python objects."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def pct_rank(x: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 1] of each element within the array (track-relative measure)."""
    x = np.asarray(x, dtype=float)
    if x.size <= 1:
        return np.full(x.shape, 0.5)
    order = x.argsort().argsort()
    return order / (x.size - 1)


def moving_average(x: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average with edge-shrinking windows (no padding artefacts)."""
    x = np.asarray(x, dtype=float)
    if width <= 1 or x.shape[0] == 0:
        return x.copy()
    half = width // 2
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = np.nanmean(x[max(0, i - half): i + half + 1], axis=0)
    return out
