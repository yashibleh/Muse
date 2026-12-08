"""Timbre features: MFCC 1-13 from the shared mel spectrogram."""
from __future__ import annotations

import librosa
import numpy as np
from scipy import stats

from app.config import FeatureConfig


def mel_db(S: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=cfg.n_mels)
    return librosa.power_to_db(mel)


def mfcc_channels(mel_db_spec: np.ndarray, cfg: FeatureConfig) -> dict[str, np.ndarray]:
    m = librosa.feature.mfcc(S=mel_db_spec, n_mfcc=cfg.n_mfcc)
    return {f"mfcc_{i + 1}": m[i] for i in range(m.shape[0])}


def mfcc_summary(channels: dict[str, np.ndarray], frame_times: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, x in channels.items():
        out[f"{name}_mean"], out[f"{name}_std"] = float(x.mean()), float(x.std())
        out[f"{name}_slope_per_s"] = float(stats.linregress(frame_times, x).slope) if len(x) > 2 else 0.0
    return out
