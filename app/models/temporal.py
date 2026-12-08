"""Temporal (non-deep) regressors: same candidates trained on 20-step sequence features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import SequenceConfig
from app.datasets.sequences import sequence_features, sliding_blocks
from app.models.arousal import candidate_models  # noqa: F401


def temporal_matrix(base: pd.DataFrame, base_cols: list[str], seq: SequenceConfig) -> tuple[np.ndarray, np.ndarray]:
    """Sequence features for a single ordered track. Returns (X, row positions of the last step in each sequence)."""
    blocks = sliding_blocks(base[base_cols].to_numpy(dtype=float), seq.length)
    if len(blocks) == 0:
        return np.empty((0, 0)), np.array([], dtype=int)
    return sequence_features(blocks), np.arange(seq.length - 1, len(base))
