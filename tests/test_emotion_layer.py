import numpy as np
import pytest

from app.analysis.aggregation import build_regions
from app.config import settings
from app.emotion.interpretation import assert_non_causal
from app.emotion.moments import detect_moments
from app.emotion.taxonomy import DIM_NAMES, EmotionSpec, Taxonomy
from app.emotion.transitions import detect_transitions

N = 120


def test_prototype_scores_are_valid_distributions(scorer):
    states = np.random.default_rng(0).uniform(0, 1, (10, len(DIM_NAMES)))
    r = scorer.score(states)
    assert np.allclose(r.probabilities.sum(axis=1), 1.0)
    assert ((r.scores >= 0) & (r.scores <= 1)).all()
    assert np.allclose(r.contributions.sum(axis=2), 1.0)


def test_calm_negative_is_low_arousal_label(traj_factory):
    t = traj_factory(np.full(N, -0.5), np.full(N, -0.5))
    assert t.frame["emotion"].iloc[-1] in {"melancholy", "loneliness", "reflection"}


def test_high_arousal_positive_is_triumph_or_awe(traj_factory):
    t = traj_factory(np.full(N, 0.8), np.full(N, 0.8))
    assert t.frame["emotion"].iloc[-1] in {"triumph", "awe"}


def test_constant_emotion_has_no_transitions(traj_factory):
    t = traj_factory(np.full(N, 0.1), np.full(N, 0.1))
    trs, _, _ = detect_transitions(t, None, settings.transition)
    assert trs == []
    assert len(build_regions(t, settings.emotion, 0.5)) == 1


def test_abrupt_transition_detected_once(traj_factory):
    a = np.r_[np.full(60, -0.6), np.full(60, 0.8)]
    v = np.r_[np.full(60, -0.4), np.full(60, 0.6)]
    t = traj_factory(a, v)
    trs, strength, steps = detect_transitions(t, None, settings.transition)
    assert len(trs) == 1 and abs(trs[0].time - 30.0) <= 3.0 and trs[0].strength > 0.5


def test_moments_use_non_maximum_suppression(traj_factory):
    a = np.r_[np.full(60, -0.6), np.full(60, 0.8)]
    t = traj_factory(a, a * 0.5)
    trs, strength, steps = detect_transitions(t, None, settings.transition)
    ms = detect_moments(t, strength, steps, trs, settings.moment, 0.5)
    times = sorted(m.time for m in ms)
    assert all(b - a_ >= settings.moment.min_distance_s - 1e-9 for a_, b in zip(times, times[1:]))


def test_one_frame_trajectory(traj_factory):
    t = traj_factory([0.1], [0.1])
    assert len(t.frame) == 1
    assert detect_transitions(t, None, settings.transition)[0] == []
    assert detect_moments(t, np.zeros(1), None, [], settings.moment, 0.5) == []


def test_taxonomy_extensible_and_validated():
    tax = Taxonomy.load()
    tax.add(EmotionSpec("wonder", "test", {"valence": 0.5, "arousal": 0.2}))
    assert "wonder" in tax.names
    with pytest.raises(ValueError):
        tax.add(EmotionSpec("bad", "x", {"not_a_dimension": 1.0}))
    assert tax["nostalgia"].status == "prototype_hypothesis"


def test_causal_wording_guard():
    assert_non_causal("Acoustic evidence suggests an association.")
    with pytest.raises(ValueError):
        assert_non_causal("This chord causes sadness.")
