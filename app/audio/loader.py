"""Decode once, downmix to mono, resample deterministically. The source file is never modified."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.audio.validation import AudioValidationError


def load_audio(path: Path, target_sr: int) -> tuple[np.ndarray, int, int, int]:
    """Return (mono float32 signal at target_sr, original_sr, original_channels, original_n_samples)."""
    import librosa

    try:
        y, sr = librosa.load(str(path), sr=None, mono=False)
    except Exception as exc:  # noqa: BLE001
        raise AudioValidationError("File could not be decoded (possibly corrupted).") from exc
    channels = 1 if y.ndim == 1 else int(y.shape[0])
    n_orig = int(y.shape[-1])
    mono = y if y.ndim == 1 else y.mean(axis=0)
    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr), channels, n_orig
