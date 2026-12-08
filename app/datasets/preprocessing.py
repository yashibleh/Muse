"""Build the DEAM feature table using the SAME extraction pipeline as uploaded songs."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from app.audio.loader import load_audio
from app.audio.preprocessing import preprocess_audio
from app.audio.validation import AudioValidationError
from app.config import Settings
from app.features.extractor import FrameFeatures, extract_frame_features, window_features

log = logging.getLogger(__name__)


def cache_path(processed_dir: Path, song_id: int, feature_version: str) -> Path:
    return Path(processed_dir) / "cache" / feature_version / f"{song_id}.parquet"


def song_windows(audio_path: Path, timestamps: np.ndarray, cfg: Settings) -> pd.DataFrame:
    """Decode once, frame features once, then windows at the requested timestamps."""
    y, _, _, _ = load_audio(audio_path, cfg.audio.sample_rate)
    y, _ = preprocess_audio(y, cfg.audio)
    ff: FrameFeatures = extract_frame_features(y, cfg.audio.sample_rate, cfg.features, cfg.audio)
    return window_features(ff, timestamps, cfg.features)


def _one(song_id: int, audio_path: Path, ann: pd.DataFrame, cfg: Settings) -> pd.DataFrame | None:
    cp = cache_path(cfg.processed_dir, song_id, cfg.features.version)
    if cp.exists():
        return pd.read_parquet(cp)
    try:
        win = song_windows(audio_path, ann["timestamp"].to_numpy(), cfg)
    except (AudioValidationError, Exception) as exc:  # noqa: BLE001 - one bad file must not stop the batch
        log.warning("Skipping song %s: %s", song_id, exc)
        return None
    win.insert(0, "song_id", song_id)
    win["arousal"], win["valence"] = ann["arousal"].to_numpy(), ann["valence"].to_numpy()
    cp.parent.mkdir(parents=True, exist_ok=True)
    try:
        win.to_parquet(cp)
    except Exception:  # noqa: BLE001 - parquet engine optional; cache is best-effort
        pass
    return win


def build_feature_table(aligned: pd.DataFrame, audio_root: Path, cfg: Settings, n_jobs: int = 1,
                        limit: int | None = None) -> tuple[pd.DataFrame, list[int]]:
    """Returns (feature table, list of song_ids skipped because audio is missing/unreadable)."""
    from app.datasets.deam import audio_path_for
    ids = sorted(aligned["song_id"].unique())[:limit]
    jobs, skipped = [], []
    for sid in ids:
        p = audio_path_for(audio_root, int(sid))
        (jobs if p else skipped).append((int(sid), p) if p else int(sid))
    groups = {sid: g for sid, g in aligned.groupby("song_id")}
    parts = Parallel(n_jobs=n_jobs)(delayed(_one)(sid, p, groups[sid], cfg) for sid, p in jobs)
    ok = [d for d in parts if d is not None]
    skipped += [jobs[i][0] for i, d in enumerate(parts) if d is None]
    if not ok:
        raise RuntimeError("No DEAM songs could be processed. Check MUSE_DEAM_ROOT and audio availability.")
    return pd.concat(ok, ignore_index=True), sorted(skipped)
