"""Temporal sequence construction (20 consecutive annotation steps by default) and sequence features.

Splitting is ALWAYS done by song before sequences are built, so a sequence never straddles splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from app.config import FEATURE_VERSION

SEQ_STATS = ("current", "mean", "std", "min", "max", "range", "delta_first_last", "slope",
             "recent_vs_earlier", "volatility")


def sequence_feature_names(base_cols: list[str]) -> list[str]:
    return [f"{c}::{s}" for s in SEQ_STATS for c in base_cols]


def sequence_features(blocks: np.ndarray) -> np.ndarray:
    """(n_seq, L, D) -> (n_seq, D * len(SEQ_STATS)): current state, rolling stats, temporal change, dynamics."""
    n, L, D = blocks.shape
    x = np.arange(L, dtype=float) - (L - 1) / 2
    cur = blocks[:, -1]
    mean, std = blocks.mean(axis=1), blocks.std(axis=1)
    mn, mx = blocks.min(axis=1), blocks.max(axis=1)
    delta = blocks[:, -1] - blocks[:, 0]
    slope = np.einsum("l,nld->nd", x, blocks - mean[:, None, :]) / (x @ x if L > 1 else 1.0)
    half = max(1, L // 2)
    recent = blocks[:, -half:].mean(axis=1) - blocks[:, :-half].mean(axis=1) if L > 1 else np.zeros((n, D))
    vol = np.abs(np.diff(blocks, axis=1)).mean(axis=1) if L > 1 else np.zeros((n, D))
    return np.concatenate([cur, mean, std, mn, mx, mx - mn, delta, slope, recent, vol], axis=1)


def sliding_blocks(base: np.ndarray, length: int) -> np.ndarray:
    """(T, D) -> (T-length+1, length, D) where block j ends at row j+length-1."""
    if len(base) < length:
        return np.empty((0, length, base.shape[1]))
    return sliding_window_view(base, length, axis=0).transpose(0, 2, 1)


def build_sequences(df: pd.DataFrame, base_cols: list[str], length: int, step_s: float,
                    target_cols: tuple[str, ...] = ("arousal", "valence"), tol: float = 1e-3):
    """Build sequences per song from a window-feature table.

    Only runs of strictly consecutive annotation steps are used (gaps from missing annotations break runs).
    Returns X, targets DataFrame, meta DataFrame (song_id, timestamp, row_index of the last step).
    """
    Xs, ys, metas = [], [], []
    for song_id, g in df.groupby("song_id", sort=False):
        g = g.sort_values("timestamp")
        t = g["timestamp"].to_numpy(dtype=float)
        brk = np.r_[0, np.where(np.abs(np.diff(t) - step_s) > tol)[0] + 1, len(g)]
        for lo, hi in zip(brk[:-1], brk[1:]):
            seg = g.iloc[lo:hi]
            blocks = sliding_blocks(seg[base_cols].to_numpy(dtype=float), length)
            if len(blocks) == 0:
                continue
            last = seg.iloc[length - 1:]
            Xs.append(sequence_features(blocks))
            ys.append(last[list(target_cols)].reset_index(drop=True) if all(c in last for c in target_cols) else None)
            metas.append(pd.DataFrame({"song_id": song_id, "timestamp": last["timestamp"].to_numpy(),
                                       "row_index": last.index.to_numpy()}))
    if not Xs:
        return np.empty((0, len(base_cols) * len(SEQ_STATS))), pd.DataFrame(columns=list(target_cols)), \
            pd.DataFrame(columns=["song_id", "timestamp", "row_index"])
    y = pd.concat([v for v in ys if v is not None], ignore_index=True) if ys and ys[0] is not None else pd.DataFrame()
    return np.vstack(Xs), y, pd.concat(metas, ignore_index=True)
