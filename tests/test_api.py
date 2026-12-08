import pytest

pytest.importorskip("fastapi"); pytest.importorskip("sqlalchemy"); pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint():
    with TestClient(app) as c:
        r = c.get("/api/health")
        assert r.status_code == 200 and r.json()["higher_order_emotion_layer"] == "prototype_interpretation"


def test_models_endpoint_reports_untrained_honestly():
    with TestClient(app) as c:
        j = c.get("/api/models").json()
        assert j["higher_order_emotion_model"]["trained_classifier"] == "Not trained yet"
