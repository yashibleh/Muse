"""Upload validation: extension, size, corruption, duration, sample rate, channels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from app.config import AudioConfig


class AudioValidationError(ValueError):
    """Raised when a file cannot be accepted for analysis (message is safe to show to users)."""


@dataclass(frozen=True)
class ProbeInfo:
    duration_s: float
    sample_rate: int
    channels: int


def probe_audio(path: Path) -> ProbeInfo:
    """Read container header only. Falls back to librosa for formats libsndfile cannot probe."""
    try:
        info = sf.info(str(path))
        return ProbeInfo(float(info.duration), int(info.samplerate), int(info.channels))
    except Exception:  # noqa: BLE001 - soundfile raises several types for unsupported/corrupt files
        try:
            import librosa
            y, sr = librosa.load(str(path), sr=None, mono=False, duration=30.0)
            ch = 1 if y.ndim == 1 else y.shape[0]
            return ProbeInfo(float(librosa.get_duration(path=str(path))), int(sr), int(ch))
        except Exception as exc:  # noqa: BLE001
            raise AudioValidationError("File is corrupted or is not decodable audio.") from exc


def validate_audio(path: Path, cfg: AudioConfig) -> ProbeInfo:
    path = Path(path)
    if not path.is_file():
        raise AudioValidationError("File does not exist.")
    ext = path.suffix.lower()
    if ext not in cfg.allowed_extensions:
        raise AudioValidationError(f"Unsupported extension '{ext}'. Allowed: {', '.join(cfg.allowed_extensions)}.")
    size_mb = path.stat().st_size / 1e6
    if size_mb == 0:
        raise AudioValidationError("File is empty.")
    if size_mb > cfg.max_file_mb:
        raise AudioValidationError(f"File is {size_mb:.1f} MB; limit is {cfg.max_file_mb:.0f} MB.")
    info = probe_audio(path)
    if info.duration_s < cfg.min_duration_s:
        raise AudioValidationError(f"Audio is {info.duration_s:.2f}s; minimum is {cfg.min_duration_s:.0f}s.")
    if info.duration_s > cfg.max_duration_s:
        raise AudioValidationError(f"Audio is {info.duration_s:.0f}s; maximum is {cfg.max_duration_s:.0f}s.")
    if info.sample_rate < cfg.min_source_sample_rate:
        raise AudioValidationError(f"Sample rate {info.sample_rate} Hz is below {cfg.min_source_sample_rate} Hz.")
    if not 1 <= info.channels <= cfg.max_channels:
        raise AudioValidationError(f"Unsupported channel count: {info.channels}.")
    return info
