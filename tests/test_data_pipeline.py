import numpy as np
import pandas as pd
import pytest

from app.datasets.deam import align_annotations, normalise_scale, read_dynamic_annotations
from app.datasets.sequences import SEQ_STATS, build_sequences, sequence_features, sequence_feature_names
from ml.common import assert_disjoint, group_split


def _wide(path, target, rows):
    cols = ["song_id", "sample_15000ms", "sample_15500ms", "sample_16000ms"]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return read_dynamic_annotations(path, target)


def test_alignment_handles_missing_annotations(tmp_path):
    a = _wide(tmp_path / "a.csv", "arousal", [[1, .1, .2, np.nan], [2, .3, .4, .5]])
    v = _wide(tmp_path / "v.csv", "valence", [[1, .0, .1, .2], [2, .1, .2, .3]])
    m, rep = align_annotations(a, v)
    assert len(m) == 5 and rep.n_aligned == 5          # song 1 @16.0 dropped (missing arousal)
    assert set(m.columns) >= {"song_id", "timestamp", "arousal", "valence"}


def test_scale_detection():
    assert normalise_scale(pd.Series([1.0, 5.0, 9.0]))[0].tolist() == [-1.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        normalise_scale(pd.Series([-3.0, 3.0]))


def test_group_split_never_shares_songs():
    df = pd.DataFrame({"song_id": np.repeat(np.arange(30), 25), "x": np.arange(750)})
    tr, te = group_split(df, seed=1, test_size=0.2)
    assert not set(df.song_id.iloc[tr]) & set(df.song_id.iloc[te])
    with pytest.raises(AssertionError):
        assert_disjoint(df, np.arange(10), np.arange(5, 15))


def test_sequences_respect_gaps_and_song_boundaries():
    t = np.r_[np.arange(0, 12, 0.5), np.arange(0, 12, 0.5)]
    df = pd.DataFrame({"song_id": np.repeat([1, 2], 24), "timestamp": t, "f": np.arange(48.0), "arousal": 0.0, "valence": 0.0})
    X, y, meta = build_sequences(df, ["f"], 20, 0.5)
    assert X.shape == (2 * (24 - 19), len(SEQ_STATS))
    assert (meta.groupby("song_id").size() == 5).all()
    gap = df.drop(index=range(10, 14)).reset_index(drop=True)      # missing annotations break the run
    X2, _, m2 = build_sequences(gap[gap.song_id == 1], ["f"], 20, 0.5)
    assert len(X2) == 0


def test_sequence_features_values():
    block = np.arange(20.0).reshape(1, 20, 1)
    f = sequence_features(block)[0]
    names = sequence_feature_names(["f"])
    d = dict(zip(names, f))
    assert d["f::current"] == 19 and d["f::delta_first_last"] == 19 and abs(d["f::slope"] - 1.0) < 1e-9
