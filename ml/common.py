"""Shared training utilities: group-aware splitting, metrics, table loading."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from app.config import Settings
from app.features.extractor import base_columns
from app.utils import json_safe


def load_table(cfg: Settings) -> pd.DataFrame:
    path = cfg.processed_dir / "deam_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_deam.py first (real DEAM data required).")
    return pd.read_csv(path)


def feature_cols(df: pd.DataFrame) -> list[str]:
    """Model input columns = all window features (no ids/targets/local_tempo)."""
    excl = {"song_id", "timestamp", "arousal", "valence", "local_tempo"}
    return [c for c in df.columns if c not in excl]


def channel_names_from(df: pd.DataFrame) -> list[str]:
    return sorted({c.rsplit("__", 1)[0] for c in df.columns if c.endswith("__mean")},
                  key=lambda c: list(df.columns).index(f"{c}__mean"))


def base_cols_from(df: pd.DataFrame) -> list[str]:
    return base_columns(channel_names_from(df))


def group_split(df: pd.DataFrame, seed: int, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Song-level split. Asserts no song appears on both sides."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(df, groups=df["song_id"]))
    assert_disjoint(df, tr, te)
    return tr, te


def assert_disjoint(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> None:
    overlap = set(df["song_id"].iloc[tr]) & set(df["song_id"].iloc[te])
    if overlap:
        raise AssertionError(f"Data leakage: songs in both train and test: {sorted(overlap)[:5]}")


def group_kfold(df: pd.DataFrame, n_splits: int):
    return GroupKFold(n_splits=n_splits).split(df, groups=df["song_id"])


def regression_metrics(y_true, y_pred) -> dict:
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred))}


def split_record(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray, seed: int, test_size: float) -> dict:
    return json_safe({"method": "GroupShuffleSplit(groups=song_id)", "seed": seed, "test_size": test_size,
                      "n_train_songs": int(df["song_id"].iloc[tr].nunique()), "n_test_songs": int(df["song_id"].iloc[te].nunique()),
                      "n_train_rows": len(tr), "n_test_rows": len(te),
                      "test_song_ids": sorted(int(s) for s in df["song_id"].iloc[te].unique())})
