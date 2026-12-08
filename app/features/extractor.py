"""Feature extraction: decode once -> frame-level channels once -> aggregate into causal windows.

Frame-level features are computed a single time per song from ONE shared STFT. Window features are
then cheap NumPy aggregations for any set of timestamps (DEAM annotation times or a regular grid).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
import pandas as pd

from app.audio.segmentation import window_frame_range
from app.config import AudioConfig, FeatureConfig
from app.features import dynamics, energy, harmonic, rhythmic, spectral, timbre

STATS = ("mean", "std", "min", "max", "slope", "recent")
EXTRA_WINDOW_COLS = ("onset_density", "beat_regularity")


@dataclass
class FrameFeatures:
    frame_times: np.ndarray
    channel_names: list[str]
    matrix: np.ndarray                 # (n_frames, n_channels) float32
    onset_flag: np.ndarray
    beat_times: np.ndarray
    duration_s: float
    global_features: dict = field(default_factory=dict)


def window_columns(channel_names: list[str]) -> list[str]:
    return [f"{c}__{s}" for c in channel_names for s in STATS] + list(EXTRA_WINDOW_COLS)


def model_feature_columns(channel_names: list[str]) -> list[str]:
    return window_columns(channel_names)


def base_columns(channel_names: list[str]) -> list[str]:
    """Per-step base representation used for temporal sequences."""
    return [f"{c}__mean" for c in channel_names] + list(EXTRA_WINDOW_COLS)


def extract_frame_features(y: np.ndarray, sr: int, fcfg: FeatureConfig, acfg: AudioConfig) -> FrameFeatures:
    S = np.abs(librosa.stft(y, n_fft=fcfg.n_fft, hop_length=fcfg.hop_length))
    n = S.shape[1]
    ch: dict[str, np.ndarray] = {"rms": energy.frame_rms(S, fcfg)}
    ch.update(spectral.spectral_channels(y, S, sr, fcfg))
    mdb = timbre.mel_db(S, sr, fcfg)
    mfcc = timbre.mfcc_channels(mdb, fcfg)
    harm, chroma = harmonic.harmonic_channels(S, sr)
    env, onset_flag, beat_flag, tempo, beat_times, ftimes = rhythmic.onset_channels(mdb, sr, fcfg)
    ch["onset_strength"] = env
    ch.update(mfcc)
    ch.update(harm)
    names = list(ch)
    M = np.stack([np.resize(ch[k], n) for k in names], axis=1).astype(np.float32)
    duration = len(y) / sr
    g = {
        "energy": energy.energy_summary(ch["rms"], ftimes, acfg),
        "timbre": timbre.mfcc_summary(mfcc, ftimes),
        "harmonic": {**harmonic.chroma_summary(chroma), "key_estimate": harmonic.estimate_key(chroma),
                     "harmonic_ratio_mean": float(harm["harmonic_ratio"].mean())},
        "rhythm": rhythmic.rhythm_summary(env, onset_flag, beat_times, tempo, ch["rms"], beat_flag, duration, sr, fcfg),
        "dynamics": dynamics.dynamics_summary({k: ch[k] for k in ("rms", "spectral_centroid", "onset_strength")}, ftimes),
        "feature_version": fcfg.version,
    }
    return FrameFeatures(ftimes, names, M, onset_flag, beat_times, duration, g)


def window_features(ff: FrameFeatures, timestamps: np.ndarray, fcfg: FeatureConfig) -> pd.DataFrame:
    """Causal window (t - context, t] aggregation for each timestamp."""
    fps = 1.0 / float(np.median(np.diff(ff.frame_times))) if len(ff.frame_times) > 1 else 1.0
    recent_n = max(1, int(round(fcfg.recent_s * fps)))
    T, C = len(timestamps), ff.matrix.shape[1]
    out = np.empty((T, C, len(STATS)), dtype=np.float64)
    extra = np.full((T, 3), np.nan)          # onset_density, beat_regularity, local_tempo
    for r, t in enumerate(timestamps):
        lo, hi = window_frame_range(ff.frame_times, float(t), fcfg.context_s)
        W, tt = ff.matrix[lo:hi].astype(np.float64), ff.frame_times[lo:hi]
        mean = W.mean(axis=0)
        x = tt - tt.mean()
        denom = float(x @ x)
        slope = (x @ (W - mean)) / denom if denom > 0 else np.zeros(C)
        out[r] = np.stack([mean, W.std(axis=0), W.min(axis=0), W.max(axis=0), slope,
                           W[-recent_n:].mean(axis=0) - mean], axis=1)
        span = max(tt[-1] - tt[0], 1.0 / fps)
        extra[r, 0] = ff.onset_flag[lo:hi].sum() / span
        b = ff.beat_times[(ff.beat_times > tt[0]) & (ff.beat_times <= tt[-1])]
        if len(b) >= 3:
            iv = np.diff(b)
            extra[r, 1] = float(np.clip(1.0 - iv.std() / iv.mean(), 0, 1))
            extra[r, 2] = 60.0 / iv.mean()
    cols = [f"{c}__{s}" for c in ff.channel_names for s in STATS]
    df = pd.DataFrame(out.reshape(T, -1), columns=cols)
    df["onset_density"], df["beat_regularity"], df["local_tempo"] = extra[:, 0], extra[:, 1], extra[:, 2]
    df.insert(0, "timestamp", np.asarray(timestamps, dtype=float))
    return df


def frontend_feature_series(win: pd.DataFrame, ff: FrameFeatures) -> dict:
    """Per-step series in the shape the frontend expects (window means)."""
    def col(c): return win[f"{c}__mean"].to_numpy()
    def grp(prefix, n): return [[float(win[f"{prefix}_{i}__mean"].iat[r]) for i in range(n)] for r in range(len(win))]
    return {
        "time": win["timestamp"].tolist(), "rms": col("rms").tolist(),
        "spectral_centroid": col("spectral_centroid").tolist(), "spectral_bandwidth": col("spectral_bandwidth").tolist(),
        "spectral_rolloff": col("spectral_rolloff").tolist(),
        "spectral_contrast": np.mean([win[f"spectral_contrast_{i}__mean"] for i in range(7)], axis=0).tolist(),
        "zcr": col("zcr").tolist(), "onset_strength": col("onset_strength").tolist(),
        "tempo": win["local_tempo"].tolist(), "tempo_global": ff.global_features["rhythm"]["tempo_bpm"],
        "mfcc": [[float(win[f"mfcc_{i + 1}__mean"].iat[r]) for i in range(13)] for r in range(len(win))],
        "chroma": grp("chroma", 12), "tonnetz": grp("tonnetz", 6),
    }
