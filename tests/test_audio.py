"""Audio tests need librosa/soundfile. Audio here is a synthetic TEST FIXTURE only."""
import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from app.audio.preprocessing import preprocess_audio
from app.audio.validation import AudioValidationError, validate_audio
from app.config import settings
from app.features.extractor import base_columns, extract_frame_features, window_features
from app.audio.segmentation import make_grid

SR = settings.audio.sample_rate


def _tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_rejects_bad_extension_short_and_corrupt(tmp_path):
    p = tmp_path / "a.txt"; p.write_text("x")
    with pytest.raises(AudioValidationError): validate_audio(p, settings.audio)
    short = tmp_path / "s.wav"; sf.write(short, _tone(1.0), SR)
    with pytest.raises(AudioValidationError): validate_audio(short, settings.audio)
    bad = tmp_path / "c.wav"; bad.write_bytes(b"not audio at all" * 10)
    with pytest.raises(AudioValidationError): validate_audio(bad, settings.audio)


def test_silent_audio_rejected_and_quiet_gained():
    with pytest.raises(AudioValidationError): preprocess_audio(np.zeros(SR * 5, np.float32), settings.audio)
    y, rep = preprocess_audio(_tone(5, amp=0.001), settings.audio)
    assert rep.is_quiet and rep.gain_db > 0


def test_preprocessing_is_deterministic():
    y = _tone(5)
    a, _ = preprocess_audio(y, settings.audio); b, _ = preprocess_audio(y, settings.audio)
    assert np.array_equal(a, b)


def test_feature_extraction_windows_shape_and_no_nan_core():
    y, _ = preprocess_audio(_tone(8) + 0.05 * np.random.default_rng(0).standard_normal(8 * SR).astype(np.float32), settings.audio)
    ff = extract_frame_features(y, SR, settings.features, settings.audio)
    win = window_features(ff, make_grid(ff.duration_s, 0.5), settings.features)
    assert len(win) == 16 and np.isfinite(win["rms__mean"]).all()
    assert all(c in win.columns for c in base_columns(ff.channel_names))
    assert "key_estimate" in ff.global_features["harmonic"]
