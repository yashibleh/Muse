"""Deterministic preprocessing. Identical code is used for DEAM training audio and uploads."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from app.audio.validation import AudioValidationError
from app.config import PREPROCESSING_VERSION, AudioConfig


@dataclass
class PreprocessReport:
    version: str
    peak: float
    rms_dbfs: float
    clipping_ratio: float
    is_clipped: bool
    is_quiet: bool
    gain_db: float
    had_nan: bool

    def to_dict(self) -> dict:
        return asdict(self)


def preprocess_audio(y: np.ndarray, cfg: AudioConfig) -> tuple[np.ndarray, PreprocessReport]:
    """Remove NaNs and DC offset; peak-normalise ONLY extremely quiet audio (recorded in the report).

    Loudness is deliberately not normalised otherwise, because RMS is an informative feature.
    Raises AudioValidationError for digital silence.
    """
    y = np.asarray(y, dtype=np.float32)
    had_nan = bool(~np.isfinite(y).all())
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < cfg.silent_peak:
        raise AudioValidationError("Audio is silent (no measurable signal); nothing to analyze.")
    clip_ratio = float(np.mean(np.abs(y) >= cfg.clipping_level))
    is_quiet, gain_db = peak < cfg.quiet_peak, 0.0
    if is_quiet:
        gain = cfg.quiet_target_peak / peak
        y, gain_db = (y * gain).astype(np.float32), float(20 * np.log10(gain))
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    return y, PreprocessReport(PREPROCESSING_VERSION, peak, float(20 * np.log10(rms + 1e-12)), clip_ratio,
                               clip_ratio >= cfg.clipping_warn_ratio, is_quiet, gain_db, had_nan)
