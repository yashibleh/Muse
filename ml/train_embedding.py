"""Fit the classical_audio_embedding (standardise + PCA) on song-level DEAM features (train songs only)."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from app.config import EMBEDDING_VERSION, settings
from app.datasets.deam import DEAM_PROVENANCE
from app.models.base import ModelMetadata, next_version, now_iso, save_model
from app.models.embeddings import EMBEDDING_KIND, fit_embedder, song_vector, song_vector_names
from ml.common import base_cols_from, group_split, load_table


def main(version: str | None = None) -> None:
    cfg = settings
    df = load_table(cfg).reset_index(drop=True)
    tr, te = group_split(df, cfg.training.seed, cfg.training.test_size)
    bcols = base_cols_from(df)
    train = df.iloc[tr]
    vecs = np.array([song_vector(g, bcols) for _, g in train.groupby("song_id")])
    emb = fit_embedder(vecs, cfg.similarity.embedding_components, cfg.training.seed)
    emb.fit(vecs)
    ver = next_version(cfg.model_dir / "embeddings", version)
    var = emb.named_steps["pca"].explained_variance_ratio_
    meta = ModelMetadata(name="pca", kind="embedding", target="audio_embedding", version=ver, dataset=cfg.training.dataset_name,
                         feature_version=cfg.features.version, training_date=now_iso(),
                         metrics={"explained_variance_ratio_sum": float(var.sum())},
                         parameters={"n_components": int(len(var)), "embedding_kind": EMBEDDING_KIND, "embedding_version": EMBEDDING_VERSION},
                         n_train_songs=int(train["song_id"].nunique()), n_test_songs=int(df.iloc[te]["song_id"].nunique()),
                         feature_names=song_vector_names(bcols), seed=cfg.training.seed, provenance=DEAM_PROVENANCE,
                         notes="Classical audio embedding (standardised features + PCA); not a deep embedding.")
    save_model(emb, meta, cfg.model_dir / "embeddings" / ver / "pca")
    print(f"Saved embedder {ver}; explained variance = {var.sum():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default=None); main(ap.parse_args().version)
