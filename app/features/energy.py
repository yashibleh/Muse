"""Energy features (frame-level RMS + global summary)."""
from __future__ import annotations

import librosa
import numpy as np
from scipy import stats

from app.config import AudioConfig, FeatureConfig


def frame_rms(S: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """RMS per STFT frame from the magnitude spectrogram (avoids a second decode/STFT)."""
    return librosa.feature.rms(S=S, frame_length=cfg.n_fft)[0]


def energy_summary(rms: np.ndarray, frame_times: np.ndarray, audio_cfg: AudioConfig) -> dict[str, float]:
    db = librosa.amplitude_to_db(rms + 1e-10, ref=1.0)
    slope = float(stats.linregress(frame_times, rms).slope) if len(rms) > 2 else 0.0
    return {
        "rms_mean": float(rms.mean()), "rms_std": float(rms.std()), "rms_max": float(rms.max()),
        "rms_min": float(rms.min()), "rms_range": float(rms.max() - rms.min()),
        "energy_variance": float(rms.var()), "energy_slope_per_s": slope,
        "local_energy_change": float(np.abs(np.diff(rms)).mean()) if len(rms) > 1 else 0.0,
        "dynamic_range_db": float(np.percentile(db, 95) - np.percentile(db, 5)),
        "silence_ratio": float(np.mean(db < audio_cfg.silence_dbfs)),
    }
