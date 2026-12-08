"""Higher-order emotion layer registry entry.

Status is fixed: prototype interpretation. No trained classifier exists because no suitable
human-annotated dataset has been integrated. When one exists, implement `HigherEmotionModel` for it.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from app.config import TAXONOMY_VERSION
from app.emotion.taxonomy import INTERPRETATION_STATUS, Taxonomy


class HigherEmotionModel(Protocol):
    """Future multi-label classifier interface (replaces the prototype scorer)."""
    def predict_proba(self, states: np.ndarray) -> np.ndarray: ...


def layer_status(taxonomy: Taxonomy) -> dict:
    return {
        "layer": INTERPRETATION_STATUS,
        "trained_classifier": "Not trained yet",
        "reason": "No human-annotated dataset for higher-order emotions has been integrated.",
        "taxonomy_version": TAXONOMY_VERSION,
        "emotions": taxonomy.names,
        "supervised_ground_truth": False,
    }
