import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from app.models.base import ModelMetadata, load_model, next_version, now_iso, save_model


def _meta(v):
    return ModelMetadata("lr", "pointwise", "arousal", v, "TESTFIXTURE", "fv0.1", now_iso(), {}, {}, 1, 1, ["a", "b"])


def test_save_load_and_never_overwrite(tmp_path):
    est = LinearRegression().fit(np.random.rand(10, 2), np.random.rand(10))
    v = next_version(tmp_path)
    assert v == "v0.1"
    save_model(est, _meta(v), tmp_path / v / "lr")
    with pytest.raises(FileExistsError): save_model(est, _meta(v), tmp_path / v / "lr")
    assert next_version(tmp_path) == "v0.2"
    m = load_model(tmp_path / v / "lr")
    assert m.predict(np.ones((3, 2))).shape == (3,) and m.meta.version == "v0.1"
