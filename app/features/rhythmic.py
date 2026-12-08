"""Rhythm features. Tempo is descriptive; it is not interpreted as an emotional cause."""
from __future__ import annotations

import librosa
import numpy as np

from app.config import FeatureConfig


def onset_channels(mel_db_spec: np.ndarray, sr: int, cfg: FeatureConfig):
    """Return (onset_strength, onset_frame_flags, beat_frame_flags, tempo_bpm, beat_times, frame_times)."""
    env = librosa.onset.onset_strength(S=mel_db_spec, sr=sr, hop_length=cfg.hop_length)
    n = len(env)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=cfg.hop_length)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=cfg.hop_length)
    tempo = float(np.atleast_1d(tempo)[0])
    onset_flag, beat_flag = np.zeros(n, bool), np.zeros(n, bool)
    onset_flag[onsets[onsets < n]] = True
    beat_flag[beats[beats < n]] = True
    frame_times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=cfg.hop_length)
    return env, onset_flag, beat_flag, tempo, frame_times[beat_flag], frame_times


def rhythm_summary(env: np.ndarray, onset_flag: np.ndarray, beat_times: np.ndarray, tempo: float,
                   rms: np.ndarray, beat_flag: np.ndarray, duration_s: float, sr: int, cfg: FeatureConfig) -> dict:
    intervals = np.diff(beat_times)
    cv = float(intervals.std() / intervals.mean()) if len(intervals) >= 2 and intervals.mean() > 0 else None
    ac = librosa.autocorrelate(env - env.mean())
    ac = ac / (ac[0] + 1e-12)
    min_lag = max(1, int(0.25 * sr / cfg.hop_length))            # ignore lags < 250 ms
    regularity = float(np.clip(ac[min_lag:min_lag + int(4 * sr / cfg.hop_length)].max(), 0, 1)) \
        if len(ac) > min_lag + 1 else 0.0
    return {
        "tempo_bpm": tempo, "n_beats": int(len(beat_times)), "beat_times": beat_times.tolist(),
        "beat_interval_mean": float(intervals.mean()) if len(intervals) else None,
        "beat_interval_std": float(intervals.std()) if len(intervals) else None,
        "tempo_stability": None if cv is None else float(np.clip(1.0 - cv, 0.0, 1.0)),
        "onset_strength_mean": float(env.mean()), "onset_density_per_s": float(onset_flag.sum() / max(duration_s, 1e-9)),
        "onset_variability": float(env.std()), "rhythmic_regularity": regularity,
        "beat_sync_energy_mean": float(rms[beat_flag].mean()) if beat_flag.any() else None,
        "beat_sync_energy_std": float(rms[beat_flag].std()) if beat_flag.sum() > 1 else None,
        "note": "Tempo/beat estimates are algorithmic and may be off by octave errors.",
    }
