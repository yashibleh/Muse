"""Test fixtures. Everything here is a TEST FIXTURE (synthetic) and is never used as production data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.emotion.prototypes import PrototypeScorer
from app.emotion.taxonomy import Taxonomy
from app.emotion.trajectory import build_trajectory


@pytest.fixture(scope="session")
def scorer() -> PrototypeScorer:
    return PrototypeScorer(Taxonomy.load(), settings.emotion)


def make_traj(scorer, a, v, dis=0.02):
    n = len(a)
    return build_trajectory(np.arange(n) * 0.5, np.asarray(a, float), np.asarray(v, float), np.full(n, dis), None, scorer, settings.emotion)


@pytest.fixture()
def traj_factory(scorer):
    return lambda a, v, dis=0.02: make_traj(scorer, a, v, dis)
