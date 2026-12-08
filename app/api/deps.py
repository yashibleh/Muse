"""Shared dependencies: model bundle, taxonomy (loaded lazily, cached)."""
from __future__ import annotations

from functools import lru_cache

from app.analysis.pipeline import ModelBundle
from app.config import settings
from app.emotion.taxonomy import Taxonomy
from app.models.registry import ModelRegistry


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    return ModelRegistry(settings.model_dir)


def get_taxonomy() -> Taxonomy:
    return _taxonomy()


@lru_cache(maxsize=1)
def _taxonomy() -> Taxonomy:
    return Taxonomy.load(settings.emotion_config_path)


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    return ModelBundle.load(get_registry(), settings.training.primary_model)


def reload_models() -> None:
    get_bundle.cache_clear()
