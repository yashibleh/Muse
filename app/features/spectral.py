"""Spectral features computed from a shared magnitude spectrogram."""
from __future__ import annotations

import librosa
import numpy as np

from app.config import FeatureConfig


def spectral_channels(y: np.ndarray, S: np.ndarray, sr: int, cfg: FeatureConfig) -> dict[str, np.ndarray]:
    """Return frame-level channels: centroid, bandwidth, rolloff, flatness, zcr, flux, contrast_0..6."""
    out: dict[str, np.ndarray] = {
        "spectral_centroid": librosa.feature.spectral_centroid(S=S, sr=sr)[0],
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=sr)[0],
        "spectral_rolloff": librosa.feature.spectral_rolloff(S=S, sr=sr)[0],
        "spectral_flatness": librosa.feature.spectral_flatness(S=S)[0],
        "zcr": librosa.feature.zero_crossing_rate(y, frame_length=cfg.n_fft, hop_length=cfg.hop_length)[0],
    }
    n = S.shape[1]
    out["zcr"] = np.resize(out["zcr"], n)      # STFT centring can differ by one frame
    flux = np.zeros(n)
    flux[1:] = np.sqrt((np.maximum(np.diff(S, axis=1), 0.0) ** 2).sum(axis=0))   # half-wave rectified
    out["spectral_flux"] = flux
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    for i in range(contrast.shape[0]):
        out[f"spectral_contrast_{i}"] = contrast[i]
    return out
