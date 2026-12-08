"""DEAM reader: dynamic arousal/valence annotations, aligned by timestamp.

Muse uses ONLY the dynamic arousal/valence annotations (and the audio) from DEAM. DEAM's precomputed
features are NOT used. DEAM contains no labels for higher-order emotions.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Fields marked UNRESOLVED must be verified against the dataset page you downloaded from.
DEAM_PROVENANCE = {
    "source": "DEAM (MediaEval Database for Emotional Analysis of Music)",
    "source_version": "UNRESOLVED - record the release you downloaded",
    "source_url": "UNRESOLVED - verify official distribution page (believed: https://cvml.unige.ch/databases/DEAM/)",
    "publication": "Aljanaki, Yang, Soleymani (2017), 'Developing a benchmark for emotional analysis of music', PLOS ONE",
    "annotation_type": "dynamic (time-varying) arousal & valence; also song-level",
    "targets": ["arousal", "valence"],
    "license": "UNRESOLVED - read the license on the download page before use/redistribution",
}


@dataclass
class AlignmentReport:
    n_arousal: int
    n_valence: int
    n_aligned: int
    n_dropped_missing_partner: int
    n_nan_dropped: int
    n_songs: int
    scale_arousal: str
    scale_valence: str

    def to_dict(self) -> dict:
        return asdict(self)


def find_annotation_files(root: Path) -> tuple[Path, Path]:
    """Locate dynamic arousal.csv / valence.csv under the DEAM root."""
    root = Path(root)
    found = {}
    for target in ("arousal", "valence"):
        cands = [p for p in root.rglob(f"{target}.csv") if "dynamic" in str(p).lower()]
        if not cands:
            raise FileNotFoundError(f"No dynamic {target}.csv under {root}. See datasets/DATASETS.md.")
        found[target] = sorted(cands)[0]
    return found["arousal"], found["valence"]


def read_dynamic_annotations(csv_path: Path, target: str) -> pd.DataFrame:
    """Wide CSV (song_id, sample_15000ms, ...) -> long [song_id, timestamp(s), target]."""
    wide = pd.read_csv(csv_path)
    wide.columns = [str(c).strip() for c in wide.columns]
    id_col = next(c for c in wide.columns if c.lower() in ("song_id", "songid", "id"))
    time_cols = {}
    for c in wide.columns:
        if c == id_col:
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", c)
        if m:
            time_cols[c] = float(m.group(1)) / (1000.0 if "ms" in c.lower() else 1.0)
    long = wide.melt(id_vars=id_col, value_vars=list(time_cols), var_name="col", value_name=target)
    long["timestamp"] = long["col"].map(time_cols)
    long = long.rename(columns={id_col: "song_id"})[["song_id", "timestamp", target]]
    long["song_id"] = long["song_id"].astype(int)
    return long


def normalise_scale(values: pd.Series) -> tuple[pd.Series, str]:
    """Map to [-1, 1]. Values within [-1, 1] are kept; a 1-9 scale is mapped by (x-5)/4. The decision is logged."""
    v = values.dropna()
    if v.empty:
        return values, "empty"
    if v.min() >= 0.9 and v.max() > 1.5:
        log.warning("Detected 1-9 annotation scale; mapping to [-1, 1] via (x-5)/4")
        return (values - 5.0) / 4.0, "1-9 -> [-1,1]"
    if v.abs().max() <= 1.0 + 1e-6:
        return values, "[-1,1] (unchanged)"
    raise ValueError(f"Unrecognised annotation scale: min={v.min()}, max={v.max()}")


def align_annotations(arousal: pd.DataFrame, valence: pd.DataFrame) -> tuple[pd.DataFrame, AlignmentReport]:
    """Inner-join on (song_id, timestamp); rows lacking either annotation are dropped and counted."""
    a, sa = arousal.copy(), None
    a["arousal"], sa = normalise_scale(a["arousal"])
    v = valence.copy()
    v["valence"], sv = normalise_scale(v["valence"])
    n_nan = int(a["arousal"].isna().sum() + v["valence"].isna().sum())
    a, v = a.dropna(), v.dropna()
    a["t_ms"], v["t_ms"] = (a["timestamp"] * 1000).round().astype(int), (v["timestamp"] * 1000).round().astype(int)
    m = a.merge(v[["song_id", "t_ms", "valence"]], on=["song_id", "t_ms"], how="inner")
    m = m.drop(columns="t_ms").sort_values(["song_id", "timestamp"]).reset_index(drop=True)
    rep = AlignmentReport(len(a), len(v), len(m), len(a) + len(v) - 2 * len(m), n_nan, int(m["song_id"].nunique()), sa, sv)
    return m, rep


def audio_path_for(root: Path, song_id: int) -> Path | None:
    for p in Path(root).rglob(f"{song_id}.mp3"):
        return p
    return None
