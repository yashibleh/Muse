"""Uncertainty estimation for the interpretation layer and regressors."""
from __future__ import annotations

import numpy as np

from app.config import EmotionConfig


def confidence_level(confidence: float, cfg: EmotionConfig) -> str:
    lo, hi = cfg.confidence_levels
    return "low" if confidence < lo else ("medium" if confidence < hi else "high")


def combine_uncertainty(probabilities: np.ndarray, distances: np.ndarray,
                        model_disagreement: np.ndarray, volatility: np.ndarray,
                        cfg: EmotionConfig, regressor_error: float = 0.0) -> dict[str, np.ndarray]:
    """Mix four components in [0, 1]: prototype ambiguity (normalised entropy), distance to the
    nearest prototype, disagreement between regressors, and local instability."""
    n_emotions = probabilities.shape[1]
    ent = -(probabilities * np.log(np.clip(probabilities, 1e-12, None))).sum(axis=1)
    ambiguity = ent / np.log(n_emotions) if n_emotions > 1 else np.zeros(len(ent))
    distance = np.clip(distances.min(axis=1) / 0.4, 0.0, 1.0)
    model = np.clip(np.nan_to_num(model_disagreement) / cfg.model_disagreement_scale, 0.0, 1.0)
    instab = np.clip(volatility, 0.0, 1.0)
    err = np.full(len(ent), float(np.clip(regressor_error / cfg.regressor_error_scale, 0.0, 1.0)))
    unc = (cfg.w_ambiguity * ambiguity + cfg.w_distance * distance
           + cfg.w_model * model + cfg.w_instability * instab + cfg.w_error * err)
    unc = np.clip(unc, 0.0, 1.0)
    return {"uncertainty": unc, "confidence": 1.0 - unc, "ambiguity": ambiguity,
            "prototype_distance": distance, "model_disagreement": model, "instability": instab, "regressor_error": err}
