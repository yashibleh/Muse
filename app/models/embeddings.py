"""classical_audio_embedding: standardised song-level acoustic features + PCA (NOT a deep embedding)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import EMBEDDING_VERSION

EMBEDDING_KIND = "classical_audio_embedding"


def song_vector(window_df: pd.DataFrame, base_cols: list[str]) -> np.ndarray:
    """Song-level representation: mean and std across time of the per-step base features."""
    X = window_df[base_cols].to_numpy(dtype=float)
    return np.concatenate([np.nanmean(X, axis=0), np.nanstd(X, axis=0)])


def song_vector_names(base_cols: list[str]) -> list[str]:
    return [f"{c}::song_mean" for c in base_cols] + [f"{c}::song_std" for c in base_cols]


def fit_embedder(song_vectors: np.ndarray, n_components: int, seed: int) -> Pipeline:
    n_components = max(1, min(n_components, song_vectors.shape[0] - 1, song_vectors.shape[1]))
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("pca", PCA(n_components=n_components, random_state=seed))])


def embed(embedder: Pipeline, vector: np.ndarray) -> np.ndarray:
    return embedder.transform(vector.reshape(1, -1))[0]


def embedding_info() -> dict:
    return {"kind": EMBEDDING_KIND, "version": EMBEDDING_VERSION,
            "note": "Standardised acoustic features + PCA. Not a learned deep audio embedding."}
