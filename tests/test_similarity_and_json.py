import json

import numpy as np

from app.analysis.similarity import TrackRepresentation, compare
from app.config import settings
from app.datasets.annotations import krippendorff_alpha_nominal
from app.models.similarity import dtw_distance
from app.utils import json_safe


def test_dtw_identity_and_shift():
    x = np.c_[np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)]
    assert dtw_distance(x, x) == 0.0
    assert dtw_distance(x, x + 0.5) > 0.1


def test_compare_identical_tracks_is_one():
    t = np.random.default_rng(0).uniform(-1, 1, (40, 3))
    r = TrackRepresentation(1, np.ones(4), np.zeros(3), np.array([.5, .5]), t)
    assert compare(r, r, settings.similarity)["overall_similarity"] > 0.99


def test_json_safe_handles_nan_and_numpy():
    out = json_safe({"a": np.float32("nan"), "b": np.arange(3), "c": [np.float64(1.5)]})
    assert json.loads(json.dumps(out, allow_nan=False)) == {"a": None, "b": [0, 1, 2], "c": [1.5]}


def test_krippendorff_perfect_agreement():
    assert krippendorff_alpha_nominal([["a", "a"], ["b", "b"], ["a", "a"]]) == 1.0
