"""Audio metadata record."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class AudioMetadata:
    filename: str
    duration_s: float
    original_sample_rate: int
    channels: int
    normalized_sample_rate: int
    n_samples: int                 # samples after normalisation
    file_size_bytes: int
    sha256: str
    title: str | None = None       # optional: tags may be missing; caller falls back to the filename stem
    artist: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def build_metadata(path: Path, y_len: int, original_sr: int, channels: int, target_sr: int,
                   title: str | None = None, artist: str | None = None) -> AudioMetadata:
    path = Path(path)
    return AudioMetadata(filename=path.name, duration_s=y_len / target_sr, original_sample_rate=original_sr,
                         channels=channels, normalized_sample_rate=target_sr, n_samples=y_len,
                         file_size_bytes=path.stat().st_size, sha256=sha256_file(path),
                         title=title or path.stem, artist=artist)
