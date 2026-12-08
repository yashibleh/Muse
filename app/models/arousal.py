"""Arousal regressor candidates (supervised on DEAM dynamic arousal annotations)."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "arousal"


def candidate_models(seed: int) -> dict:
    """Name -> unfitted estimator. Shared by arousal and valence (same candidates, separate fits)."""
    return {
        "linear_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed),
    }
