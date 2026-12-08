"""Emotion taxonomy: higher-order emotions as *prototype hypotheses* (not supervised labels).

None of these prototypes are learned from DEAM or validated against human annotation. Values are
explicit, editable design hypotheses. They can be extended/overridden through a JSON config file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from app.config import TAXONOMY_VERSION

# Descriptor dimensions and their natural ranges (used to normalise to [0, 1] before comparing).
DIMENSIONS: dict[str, tuple[float, float]] = {
    "valence": (-1.0, 1.0),
    "arousal": (-1.0, 1.0),
    "intensity": (0.0, 1.0),
    "volatility": (0.0, 1.0),
    "persistence": (0.0, 1.0),
    "valence_trend": (-1.0, 1.0),
    "arousal_trend": (-1.0, 1.0),
    "spectral_activity": (0.0, 1.0),   # track-relative percentile
    "rhythmic_activity": (0.0, 1.0),   # track-relative percentile
    "harmonic_stability": (0.0, 1.0),  # track-relative percentile (inverted chroma change)
    "prior_tension": (0.0, 1.0),       # recent history of high-arousal / negative-valence states
    "recurrence": (0.0, 1.0),          # similarity to earlier, temporally distant regions
}
DIM_NAMES: tuple[str, ...] = tuple(DIMENSIONS)

INTERPRETATION_STATUS = "prototype_interpretation"


@dataclass(frozen=True)
class EmotionSpec:
    name: str
    description: str
    prototype: Mapping[str, float]                 # target value per used dimension (raw units)
    weights: Mapping[str, float] = field(default_factory=dict)  # default weight 1.0
    expected_valence: tuple[float, float] = (-1.0, 1.0)
    expected_arousal: tuple[float, float] = (-1.0, 1.0)
    temporal_characteristics: str = ""
    status: str = "prototype_hypothesis"
    note: str = "Unvalidated hypothesis; requires human annotation to validate."

    @property
    def evidence_dimensions(self) -> tuple[str, ...]:
        return tuple(self.prototype)

    def validate(self) -> None:
        unknown = [d for d in list(self.prototype) + list(self.weights) if d not in DIMENSIONS]
        if unknown:
            raise ValueError(f"Emotion '{self.name}' uses unknown dimensions: {unknown}")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "description": self.description, "prototype": dict(self.prototype),
            "weights": dict(self.weights), "expected_valence": list(self.expected_valence),
            "expected_arousal": list(self.expected_arousal),
            "temporal_characteristics": self.temporal_characteristics,
            "evidence_dimensions": list(self.evidence_dimensions),
            "status": self.status, "note": self.note,
        }


DEFAULT_SPECS: tuple[EmotionSpec, ...] = (
    EmotionSpec("serenity", "Calm, stable, neutral-to-positive state.",
                {"valence": 0.4, "arousal": -0.5, "intensity": 0.25, "volatility": 0.1,
                 "persistence": 0.85, "rhythmic_activity": 0.2, "harmonic_stability": 0.75},
                expected_valence=(0.0, 1.0), expected_arousal=(-1.0, -0.1),
                temporal_characteristics="Low volatility, sustained."),
    EmotionSpec("melancholy", "Low/moderate arousal with negative valence, sustained.",
                {"valence": -0.5, "arousal": -0.3, "intensity": 0.35, "volatility": 0.15, "persistence": 0.8},
                expected_valence=(-1.0, -0.1), expected_arousal=(-0.8, 0.2),
                temporal_characteristics="Sustained stability."),
    EmotionSpec("tension", "High arousal with negative/uncertain valence and rising volatility.",
                {"valence": -0.35, "arousal": 0.6, "intensity": 0.6, "volatility": 0.7,
                 "persistence": 0.3, "rhythmic_activity": 0.7},
                expected_valence=(-1.0, 0.1), expected_arousal=(0.2, 1.0),
                temporal_characteristics="Increased volatility, low persistence."),
    EmotionSpec("triumph", "High arousal, strongly positive valence, strong/rising energy.",
                {"valence": 0.7, "arousal": 0.7, "intensity": 0.8, "arousal_trend": 0.3, "spectral_activity": 0.7},
                expected_valence=(0.3, 1.0), expected_arousal=(0.3, 1.0),
                temporal_characteristics="Rising or sustained high energy."),
    EmotionSpec("awe", "High intensity, substantial arousal, less extreme valence.",
                {"valence": 0.2, "arousal": 0.45, "intensity": 0.8, "volatility": 0.4, "spectral_activity": 0.7},
                {"valence": 0.5}, expected_valence=(-0.2, 0.6), expected_arousal=(0.2, 0.9),
                temporal_characteristics="Large, broad spectral activity."),
    EmotionSpec("reflection", "Low intensity, low volatility, sustained stability.",
                {"valence": 0.0, "arousal": -0.3, "intensity": 0.15, "volatility": 0.1, "persistence": 0.9},
                {"valence": 0.5}, expected_valence=(-0.4, 0.4), expected_arousal=(-0.8, 0.1),
                temporal_characteristics="Very stable, low intensity."),
    EmotionSpec("longing", "Negative/mixed valence with gradual movement toward a more positive state.",
                {"valence": -0.25, "arousal": 0.0, "intensity": 0.4, "valence_trend": 0.4, "persistence": 0.4},
                expected_valence=(-0.6, 0.1), expected_arousal=(-0.4, 0.4),
                temporal_characteristics="Upward valence movement."),
    EmotionSpec("loneliness", "Low/moderate arousal, negative valence, sustained emotional isolation.",
                {"valence": -0.6, "arousal": -0.35, "intensity": 0.3, "persistence": 0.9,
                 "rhythmic_activity": 0.15, "spectral_activity": 0.2},
                expected_valence=(-1.0, -0.2), expected_arousal=(-0.8, 0.0),
                temporal_characteristics="Sparse, stable, sustained."),
    EmotionSpec("catharsis", "Transition from sustained tension toward a high-intensity resolving state.",
                {"prior_tension": 0.6, "intensity": 0.85, "valence": 0.3, "valence_trend": 0.5,
                 "arousal": 0.6, "volatility": 0.6},
                expected_valence=(0.0, 0.8), expected_arousal=(0.2, 1.0),
                temporal_characteristics="Depends on preceding tension history."),
    EmotionSpec("nostalgia", "Research hypothesis: reflective state with recurrence of earlier material. "
                "NOT defined as 'sad + calm'.",
                {"valence": 0.05, "arousal": -0.25, "intensity": 0.3, "persistence": 0.7,
                 "recurrence": 0.8, "harmonic_stability": 0.7},
                {"valence": 0.5, "arousal": 0.5, "intensity": 0.5},
                expected_valence=(-0.4, 0.5), expected_arousal=(-0.7, 0.2),
                temporal_characteristics="Return to earlier acoustic/emotional regions.",
                note="Prototype hypothesis, not an established causal rule; weakest-evidenced entry."),
)


class Taxonomy:
    """Ordered collection of :class:`EmotionSpec` objects; extendable through configuration."""

    version = TAXONOMY_VERSION

    def __init__(self, specs: tuple[EmotionSpec, ...] = DEFAULT_SPECS) -> None:
        self._specs: dict[str, EmotionSpec] = {}
        for s in specs:
            self.add(s)

    def add(self, spec: EmotionSpec) -> None:
        spec.validate()
        self._specs[spec.name] = spec

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    def __getitem__(self, name: str) -> EmotionSpec:
        return self._specs[name]

    def specs(self) -> list[EmotionSpec]:
        return list(self._specs.values())

    @classmethod
    def load(cls, extra_config: Path | None = None) -> "Taxonomy":
        tax = cls()
        if extra_config and Path(extra_config).exists():
            for item in json.loads(Path(extra_config).read_text(encoding="utf-8")):
                tax.add(EmotionSpec(
                    name=item["name"], description=item.get("description", ""),
                    prototype=item["prototype"], weights=item.get("weights", {}),
                    expected_valence=tuple(item.get("expected_valence", (-1, 1))),
                    expected_arousal=tuple(item.get("expected_arousal", (-1, 1))),
                    temporal_characteristics=item.get("temporal_characteristics", ""),
                    status=item.get("status", "prototype_hypothesis"),
                    note=item.get("note", "User-configured prototype; unvalidated.")))
        return tax
